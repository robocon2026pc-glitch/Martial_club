import math
import rclpy
from rclpy.node import Node
from rclpy.action import ActionClient
from enum import Enum, auto
from geometry_msgs.msg import Twist, PointStamped
from std_msgs.msg import Float32MultiArray, UInt8, Bool
from qbotix_msgs.action import DriveBlind, TurnBlind
from qbotix_msgs.srv import SetVisionMode
from nav_msgs.msg import Odometry

# ── Firmware physical limits — MUST match locomotion.ino ─────────────────────
MAX_WHEEL_VEL  = 1.170   # m/s
TRACK_WIDTH    = 0.775   # m
MIN_PWM_LINEAR = 40
MAX_PWM_LINEAR = 100
MIN_PWM_TURN   = 70
MAX_PWM_TURN   = 120

# ── Derived velocity limits ───────────────────────────────────────────────────
DRIVE_MIN = (MIN_PWM_LINEAR / 255.0) * MAX_WHEEL_VEL
DRIVE_MAX = (MAX_PWM_LINEAR / 255.0) * MAX_WHEEL_VEL
TURN_MIN  = (MIN_PWM_TURN   / 255.0) * MAX_WHEEL_VEL / (TRACK_WIDTH / 2.0)
TURN_MAX  = (MAX_PWM_TURN   / 255.0) * MAX_WHEEL_VEL / (TRACK_WIDTH / 2.0)

# ── Visual-servo gains ───────────────────────────────────────────────────────
KP_ANGULAR      = 1.5
KP_LINEAR       = 5.0
MAX_ANGULAR     = 0.70
MAX_LINEAR      = 0.30

KP_YAW          = 1.6
YAW_LOCK_TOL    = 0.018   # rad — ~0.9°, suppress angular below this

# ── Angular deadband suppression threshold ────────────────────────────────────
ANGULAR_SUPPRESS_TOL = 0.03   # m — ~3 cm lateral dead zone

WORKING_DIST    = 0.3   # coarse approach distance before final approach

# ── Tolerances ────────────────────────────────────────────────────────────────
LATERAL_TOL     = 0.08   # ±5 cm  — x alignment check threshold

# ── Blind forward drive distance after facing rack ────────────────────────────
SLOT_DRIVE_DIST = 0.0   # m — same for all slots

# ── Face-rack turn angle
FACE_RACK_YAW = math.radians(90.0)

# ── Arm command modes — must match firmware defines ───────────────────────────
MODE_SERVO   = 0.0
MODE_STEPPER = 1.0
MODE_RELAY   = 2.0

# ── Arm status ACK values — must match firmware defines ───────────────────────
STATUS_SERVO_DONE   = 1
STATUS_STEPPER_DONE = 2
STATUS_RELAY_DONE   = 3

# ── Arm ACK timeout ───────────────────────────────────────────────────────────
ARM_ACK_TIMEOUT_S = 15.0

# ── VERIFY_PICK: how long to wait for a sensor reading before giving up ───────
VERIFY_TIMEOUT_S  = 3.0

# ── Max re-pick attempts before giving up and retreating anyway ───────────────
MAX_REPICK_ATTEMPTS = 2

# ── Slot definitions ──────────────────────────────────────────────────────────
SLOT_MAP = {
    'O1': {
        'distance': 0.300, 'class': 'spear', 'slot': 1,
        'depth_tol': 0.05, 'target_dist': 0.28,
        'arm_x_offset_m': -0.08, 'arm_offset_mm': 20.0,
    },
    'O2': {
        'distance': 0.475, 'class': 'fist', 'slot': 2,
        'depth_tol': 0.05, 'target_dist': 0.28,
        'arm_x_offset_m': -0.08, 'arm_offset_mm': 20.0,
    },
    'O5': {
        'distance': 0.900, 'class': 'fist', 'slot': 5,
        'depth_tol': 0.06, 'target_dist': 0.25,
        'arm_x_offset_m': +0.05, 'arm_offset_mm': 115.0,
    },
    'O6': {
        'distance': 1.050, 'class': 'spear', 'slot': 6,
        'depth_tol': 0.06, 'target_dist': 0.265,
        'arm_x_offset_m': +0.05, 'arm_offset_mm': 125.0,
    },
}

PICK_PRIORITY = ['O6']


class State(Enum):
    IDLE          = auto()
    LATERAL_DRIVE = auto()
    FACE_RACK     = auto()
    DRIVE_TO_SLOT = auto()
    VISUAL_SERVO  = auto()
    ALIGNED       = auto()
    ARM_PICK      = auto()
    ARM_HOME      = auto()
    VERIFY_PICK   = auto()   # ── NEW: sensor gate before retreat
    RETREAT       = auto()


class DockingBrain(Node):
    def __init__(self):
        super().__init__('docking_brain')

        self.cmd_vel_pub = self.create_publisher(Twist, '/cmd_vel', 10)

        self.vision_sub = self.create_subscription(
            PointStamped, '/vision/symbol_3d_pose', self._on_vision, 10)

        self.drive_client  = ActionClient(self, DriveBlind, 'drive_blind')
        self.turn_client   = ActionClient(self, TurnBlind,  'turn_blind')
        self.vision_client = self.create_client(SetVisionMode, 'set_vision_mode')
        self.odom_sub = self.create_subscription(
            Odometry, '/odometry/filtered', self._odom_callback, 10)

        self.arm_cmd_pub = self.create_publisher(
            Float32MultiArray, 'arm_command', 10)
        self.arm_status_sub = self.create_subscription(
            UInt8, 'arm_status', self._on_arm_status, 10)

        # ── NEW: proximity sensor subscriber ─────────────────────────────────
        self.proximity_sub = self.create_subscription(
            Bool, 'proximity_sensor', self._on_proximity, 10)

        self.state        = State.IDLE
        self.vision_point = None
        self.current_slot = None
        self.slot_queue   = list(PICK_PRIORITY)

        self._action_done         = False
        self._action_sent         = False
        self._current_goal_handle = None
        self._retreat_step        = 0

        self._current_yaw = 0.0
        self._locked_yaw  = None
        self._last_x_cam  = 0.0

        # Stale vision guard
        self._vision_stamp     = 0.0
        self._vision_timeout_s = 2.0

        self._vision_enabled_globally = False

        # Arm state
        self._arm_step        = 0
        self._arm_cmd_sent    = False
        self._arm_ack_recv    = False
        self._arm_last_status = 0
        self._arm_ack_time    = 0.0
        self._x_offset_mm     = 0.0

        # Per-slot servo params (set when a slot is selected)
        self._depth_tol       = 0.05
        self._target_dist     = 0.28
        self._arm_x_offset_m  = -0.08
        self._arm_offset_mm   = 20.0

        # ── NEW: verify-pick state ────────────────────────────────────────────
        self._proximity_reading    = None   # None = no reading received yet
        self._verify_enter_time    = 0.0    # when VERIFY_PICK was entered
        self._repick_attempts      = 0      # how many re-picks tried so far

        self.create_timer(0.05, self._tick)  # 20 Hz
        self.get_logger().info('Docking Brain v3 (drive_fsm_v3) Online')

    # ── Callbacks ─────────────────────────────────────────────────────────────

    def _on_vision(self, msg: PointStamped):
        self.vision_point  = msg
        self._vision_stamp = self.get_clock().now().nanoseconds / 1e9

    def _on_goal_accepted(self, future):
        goal_handle = future.result()
        if not goal_handle.accepted:
            self.get_logger().error('Goal rejected by server')
            self._action_done = True
            self._action_sent = False
            return
        self._current_goal_handle = goal_handle
        goal_handle.get_result_async().add_done_callback(self._on_action_done)

    def _on_action_done(self, _future):
        self._action_done         = True
        self._current_goal_handle = None
        self.get_logger().info('Action completed')

    def _odom_callback(self, msg: Odometry):
        q = msg.pose.pose.orientation
        siny_cosp = 2.0 * (q.w * q.z + q.x * q.y)
        cosy_cosp = 1.0 - 2.0 * (q.y * q.y + q.z * q.z)
        self._current_yaw = math.atan2(siny_cosp, cosy_cosp)

    def _on_arm_status(self, msg: UInt8):
        self._arm_last_status = msg.data
        self._arm_ack_recv    = True

    def _on_proximity(self, msg: Bool):
        # Only store; VERIFY_PICK state reads it each tick
        self._proximity_reading = msg.data

    # ── Vision service ────────────────────────────────────────────────────────

    def _set_vision(self, enable: bool, target_class: str = '',
                    target_slot: int = 0, arm_x_offset_m: float = 0.0):
        if not self.vision_client.service_is_ready():
            self.get_logger().warning('Vision service not ready')
            return
        req = SetVisionMode.Request()
        req.enable_detection = enable
        req.target_class     = target_class
        req.target_slot      = target_slot
        req.arm_x_offset_m   = arm_x_offset_m
        future = self.vision_client.call_async(req)
        future.add_done_callback(
            lambda f: self.get_logger().warning('SetVisionMode call failed')
            if f.result() is None or not f.result().success else None
        )
        if enable:
            self.get_logger().info(
                f'Vision ENABLED — class:{target_class!r}  slot:{target_slot}'
                f'  arm_x_offset:{arm_x_offset_m:+.3f}m')
        else:
            self.get_logger().info('Vision DISABLED')

    # ── Action helpers ────────────────────────────────────────────────────────

    def _send_drive(self, distance_m: float, local_frame: bool = True):
        if not self.drive_client.server_is_ready():
            self.get_logger().error('Drive action server not available')
            return
        goal = DriveBlind.Goal()
        goal.target_x    = distance_m
        goal.target_y    = 0.0
        goal.local_frame = local_frame
        self._action_done = False
        self.drive_client.send_goal_async(goal).add_done_callback(self._on_goal_accepted)
        self.get_logger().info(f'Drive: {distance_m:.2f} m (local_frame={local_frame})')

    def _send_turn(self, yaw_rad: float):
        if not self.turn_client.server_is_ready():
            self.get_logger().error('Turn action server not available')
            return
        goal = TurnBlind.Goal()
        goal.target_yaw = yaw_rad
        self._action_done = False
        self.turn_client.send_goal_async(goal).add_done_callback(self._on_goal_accepted)
        self.get_logger().info(f'Turn: {math.degrees(yaw_rad):.1f} deg')

    def _transition(self, new_state: State):
        self.get_logger().info(f'{self.state.name} -> {new_state.name}')
        self._action_sent = False
        self._action_done = False
        self.state = new_state

    # ── Arm helpers ───────────────────────────────────────────────────────────

    def _get_stepper_target_mm(self, x_cam: float) -> float:
        x_err = x_cam - self._arm_x_offset_m
        return x_err * 1000.0 + self._arm_offset_mm

    def _send_arm_cmd(self, value: float, relay: float, mode: float):
        msg = Float32MultiArray()
        msg.data = [float(value), float(relay), float(mode), 0.0]
        self.arm_cmd_pub.publish(msg)
        self._arm_cmd_sent    = True
        self._arm_ack_recv    = False
        self._arm_last_status = 0
        self._arm_ack_time    = self.get_clock().now().nanoseconds / 1e9
        self.get_logger().info(f'ARM CMD  value={value}  relay={relay}  mode={mode}')

    def _arm_timed_out(self) -> bool:
        now = self.get_clock().now().nanoseconds / 1e9
        return (now - self._arm_ack_time) > ARM_ACK_TIMEOUT_S

    def _arm_step_enter(self):
        self._arm_cmd_sent = False
        self._arm_ack_recv = False

    def _stop(self):
        self.cmd_vel_pub.publish(Twist())

    def _tick(self):
        if not self._vision_enabled_globally and self.vision_client.service_is_ready():
            slot_info = SLOT_MAP[PICK_PRIORITY[0]]
            self._set_vision(
                True,
                target_class=slot_info['class'],
                target_slot=slot_info['slot'],
                arm_x_offset_m=slot_info['arm_x_offset_m'],
            )
            self._vision_enabled_globally = True

        match self.state:
            case State.IDLE:
                self._state_idle()
            case State.LATERAL_DRIVE:
                self._state_lateral_drive()
            case State.FACE_RACK:
                self._state_face_rack()
            case State.DRIVE_TO_SLOT:
                self._state_drive_to_slot()
            case State.VISUAL_SERVO:
                self._state_visual_servo()
            case State.ALIGNED:
                self._state_aligned()
            case State.ARM_PICK:
                self._state_arm_pick()
            case State.ARM_HOME:
                self._state_arm_home()
            case State.VERIFY_PICK:
                self._state_verify_pick()
            case State.RETREAT:
                self._state_retreat()

    def _state_idle(self):
        if not self.drive_client.server_is_ready():
            self.get_logger().info('Waiting for drive action server...', throttle_duration_sec=2.0)
            return
        if not self.turn_client.server_is_ready():
            self.get_logger().info('Waiting for turn action server...', throttle_duration_sec=2.0)
            return
        if not self.vision_client.service_is_ready():
            self.get_logger().info('Waiting for vision service...', throttle_duration_sec=2.0)
            return

        if not self.slot_queue:
            self.get_logger().info('All slots done')
            return

        self.current_slot = self.slot_queue.pop(0)
        slot_info = SLOT_MAP[self.current_slot]

        self._depth_tol      = slot_info['depth_tol']
        self._target_dist    = slot_info['target_dist']
        self._arm_x_offset_m = slot_info['arm_x_offset_m']
        self._arm_offset_mm  = slot_info['arm_offset_mm']

        self.get_logger().info(
            f'Targeting slot: {self.current_slot}  '
            f'depth_tol={self._depth_tol}  target_dist={self._target_dist}  '
            f'arm_x_offset={self._arm_x_offset_m:+.3f}m')

        self._action_sent    = False
        self._repick_attempts = 0
        self.vision_point    = None
        self._transition(State.LATERAL_DRIVE)

    def _state_lateral_drive(self):
        distance = SLOT_MAP[self.current_slot]['distance']
        if distance == 0.0:
            self._transition(State.FACE_RACK)
            return
        if not self._action_sent:
            self._send_drive(distance)
            self._action_sent = True
            return
        if self._action_done:
            self._transition(State.FACE_RACK)

    def _state_face_rack(self):
        if not self._action_sent:
            self._send_turn(FACE_RACK_YAW)
            self._action_sent = True
            return
        if self._action_done:
            slot_info = SLOT_MAP[self.current_slot]
            self._set_vision(
                True,
                target_class=slot_info['class'],
                target_slot=slot_info['slot'],
                arm_x_offset_m=slot_info['arm_x_offset_m'],
            )
            self._transition(State.DRIVE_TO_SLOT)

    def _state_drive_to_slot(self):
        if not self._action_sent:
            self._send_drive(SLOT_DRIVE_DIST)
            self._action_sent = True
            return
        if self._action_done:
            self.vision_point  = None
            self._vision_stamp = 0.0
            self._locked_yaw   = None
            self._transition(State.VISUAL_SERVO)

    def _state_visual_servo(self):
        if self.vision_point is None:
            self.cmd_vel_pub.publish(Twist())
            return

        x_cam = self.vision_point.point.x
        z_cam = self.vision_point.point.z

        x_err = x_cam - self._arm_x_offset_m

        if abs(z_cam - self._target_dist) <= self._depth_tol:
            self.cmd_vel_pub.publish(Twist())
            self._set_vision(False)
            self.get_logger().info(
                f'ALIGNED — x_cam:{x_cam:+.3f}m  x_err:{x_err:+.3f}m  z:{z_cam:.3f}m')
            self._last_x_cam  = x_cam
            self.vision_point = None
            self._action_sent = False
            self._locked_yaw  = None
            self._transition(State.ALIGNED)
            return

        twist = Twist()

        if z_cam > WORKING_DIST:
            self._locked_yaw = None

            cmd_v = KP_LINEAR * (z_cam - WORKING_DIST)
            twist.linear.x = max(-MAX_LINEAR, min(MAX_LINEAR, cmd_v))

            if abs(x_err) > ANGULAR_SUPPRESS_TOL:
                cmd_w = KP_ANGULAR * (-x_err)
                twist.angular.z = max(-MAX_ANGULAR, min(MAX_ANGULAR, cmd_w))

        else:
            if self._locked_yaw is None:
                self._locked_yaw = self._current_yaw
                self.get_logger().info(
                    f'Yaw locked at {math.degrees(self._locked_yaw):.2f}°  '
                    f'x_err at lock: {x_err:+.3f}m  z:{z_cam:.3f}m')

            cmd_v = KP_LINEAR * (z_cam - self._target_dist)
            twist.linear.x = max(-MAX_LINEAR, min(MAX_LINEAR, cmd_v))

            yaw_err = self._locked_yaw - self._current_yaw
            yaw_err = (yaw_err + math.pi) % (2 * math.pi) - math.pi
            if abs(yaw_err) > YAW_LOCK_TOL:
                cmd_w = KP_YAW * yaw_err
                twist.angular.z = max(-MAX_ANGULAR, min(MAX_ANGULAR, cmd_w))

        self.get_logger().info(
            f'SERVO  x_cam:{x_cam:+.3f}  x_err:{x_err:+.3f}  z:{z_cam:.3f}  '
            f'v:{twist.linear.x:+.3f}  w:{twist.angular.z:+.3f}',
            throttle_duration_sec=0.3)
        self.cmd_vel_pub.publish(twist)

    def _state_aligned(self):
        x_cam = self._last_x_cam
        self._x_offset_mm = self._get_stepper_target_mm(x_cam)
        self.get_logger().info(
            f'ALIGNED: x_cam={x_cam:+.4f} m  x_offset={self._x_offset_mm:.1f} mm')
        self._arm_step = 0
        self._arm_step_enter()
        self._transition(State.ARM_PICK)

    # ── ARM_PICK ──────────────────────────────────────────────────────────────
    #
    #  step 0 — servo → 70°               wait SERVO_DONE
    #  step 1 — stepper → +x_offset_mm    wait STEPPER_DONE
    #  step 2 — servo → 41°               wait SERVO_DONE
    #  step 3 — relay CLOSE               wait RELAY_DONE
    #  → ARM_HOME

    def _state_arm_pick(self):
        if self._arm_step == 0:
            if not self._arm_cmd_sent:
                self._send_arm_cmd(70.0, -1.0, MODE_SERVO)
                return
            if self._arm_timed_out():
                self.get_logger().error('ARM_PICK step 0: servo ACK timeout')
                return
            if self._arm_ack_recv and self._arm_last_status == STATUS_SERVO_DONE:
                self.get_logger().info('ARM_PICK step 0: servo at 70° done')
                self._arm_step = 1
                self._arm_step_enter()

        elif self._arm_step == 1:
            if not self._arm_cmd_sent:
                self._send_arm_cmd(+self._x_offset_mm, -1.0, MODE_STEPPER)
                return
            if self._arm_timed_out():
                self.get_logger().error('ARM_PICK step 1: stepper ACK timeout')
                return
            if self._arm_ack_recv and self._arm_last_status == STATUS_STEPPER_DONE:
                self.get_logger().info(
                    f'ARM_PICK step 1: stepper at +{self._x_offset_mm:.1f} mm done')
                self._arm_step = 2
                self._arm_step_enter()

        elif self._arm_step == 2:
            if not self._arm_cmd_sent:
                self._send_arm_cmd(41.0, -1.0, MODE_SERVO)
                return
            if self._arm_timed_out():
                self.get_logger().error('ARM_PICK step 2: servo ACK timeout')
                return
            if self._arm_ack_recv and self._arm_last_status == STATUS_SERVO_DONE:
                self.get_logger().info('ARM_PICK step 2: servo at 41° done')
                self._arm_step = 3
                self._arm_step_enter()

        elif self._arm_step == 3:
            if not self._arm_cmd_sent:
                self._send_arm_cmd(0.0, 1.0, MODE_RELAY)
                return
            if self._arm_timed_out():
                self.get_logger().error('ARM_PICK step 3: relay ACK timeout')
                return
            if self._arm_ack_recv and self._arm_last_status == STATUS_RELAY_DONE:
                self.get_logger().info('ARM_PICK step 3: relay ON — gripper closed')
                self._arm_step = 0
                self._arm_step_enter()
                self._transition(State.ARM_HOME)

    # ── ARM_HOME ──────────────────────────────────────────────────────────────
    #
    #  step 0 — servo → 70°               wait SERVO_DONE
    #  step 1 — stepper → -x_offset_mm    wait STEPPER_DONE  (relative unwind)
    #  step 2 — servo → 100°              wait SERVO_DONE
    #  step 3 — relay OPEN                wait RELAY_DONE
    #  step 4 — servo → 70°               wait SERVO_DONE
    #  → VERIFY_PICK  (was RETREAT in v2)

    def _state_arm_home(self):
        if self._arm_step == 0:
            if not self._arm_cmd_sent:
                self._send_arm_cmd(70.0, -1.0, MODE_SERVO)
                return
            if self._arm_timed_out():
                self.get_logger().error('ARM_HOME step 0: servo ACK timeout')
                return
            if self._arm_ack_recv and self._arm_last_status == STATUS_SERVO_DONE:
                self.get_logger().info('ARM_HOME step 0: servo at 70° done')
                self._arm_step = 1
                self._arm_step_enter()

        elif self._arm_step == 1:
            if not self._arm_cmd_sent:
                self._send_arm_cmd(-self._x_offset_mm, -1.0, MODE_STEPPER)
                return
            if self._arm_timed_out():
                self.get_logger().error('ARM_HOME step 1: stepper ACK timeout')
                return
            if self._arm_ack_recv and self._arm_last_status == STATUS_STEPPER_DONE:
                self.get_logger().info(
                    f'ARM_HOME step 1: stepper returned -{self._x_offset_mm:.1f} mm done')
                self._arm_step = 2
                self._arm_step_enter()

        elif self._arm_step == 2:
            if not self._arm_cmd_sent:
                self._send_arm_cmd(100.0, -1.0, MODE_SERVO)
                return
            if self._arm_timed_out():
                self.get_logger().error('ARM_HOME step 2: servo ACK timeout')
                return
            if self._arm_ack_recv and self._arm_last_status == STATUS_SERVO_DONE:
                self.get_logger().info('ARM_HOME step 2: servo at 100° done')
                self._arm_step = 3
                self._arm_step_enter()

        elif self._arm_step == 3:
            if not self._arm_cmd_sent:
                self._send_arm_cmd(0.0, 0.0, MODE_RELAY)
                return
            if self._arm_timed_out():
                self.get_logger().error('ARM_HOME step 3: relay ACK timeout')
                return
            if self._arm_ack_recv and self._arm_last_status == STATUS_RELAY_DONE:
                self.get_logger().info('ARM_HOME step 3: relay OFF — gripper opened')
                self._arm_step = 4
                self._arm_step_enter()

        elif self._arm_step == 4:
            if not self._arm_cmd_sent:
                self._send_arm_cmd(70.0, -1.0, MODE_SERVO)
                return
            if self._arm_timed_out():
                self.get_logger().error('ARM_HOME step 4: servo ACK timeout')
                return
            if self._arm_ack_recv and self._arm_last_status == STATUS_SERVO_DONE:
                self.get_logger().info('ARM_HOME step 4: servo at 70° — arm at rest')
                self._arm_step = 0
                self._arm_step_enter()
                # ── Enter sensor verification before retreat ──────────────────
                self._proximity_reading = None
                self._verify_enter_time = self.get_clock().now().nanoseconds / 1e9
                self._transition(State.VERIFY_PICK)

    # ── VERIFY_PICK ───────────────────────────────────────────────────────────
    #
    #  Wait up to VERIFY_TIMEOUT_S for a proximity_sensor message.
    #
    #  • True  → object confirmed on gripper → RETREAT
    #  • False → pick failed:
    #      – attempts < MAX_REPICK_ATTEMPTS AND vision sees target aligned
    #        → re-run ARM_PICK (stepper already at home position)
    #      – attempts < MAX_REPICK_ATTEMPTS AND vision not aligned / stale
    #        → re-enable vision and go back to VISUAL_SERVO to re-align
    #      – attempts exhausted → warn and RETREAT anyway

    def _state_verify_pick(self):
        now = self.get_clock().now().nanoseconds / 1e9

        if self._proximity_reading is None:
            if (now - self._verify_enter_time) > VERIFY_TIMEOUT_S:
                self.get_logger().warning(
                    'VERIFY_PICK: sensor timeout — no reading received; retreating')
                self._transition(State.RETREAT)
            # else: still waiting — do nothing this tick
            return

        if self._proximity_reading:
            # Object is confirmed on the gripper
            self.get_logger().info('VERIFY_PICK: sensor TRUE — pick confirmed, retreating')
            self._transition(State.RETREAT)
            return

        # ── Pick failed ───────────────────────────────────────────────────────
        self.get_logger().warning(
            f'VERIFY_PICK: sensor FALSE — pick failed '
            f'(attempt {self._repick_attempts + 1}/{MAX_REPICK_ATTEMPTS})')

        if self._repick_attempts >= MAX_REPICK_ATTEMPTS:
            self.get_logger().error(
                'VERIFY_PICK: max re-pick attempts exhausted — retreating anyway')
            self._transition(State.RETREAT)
            return

        self._repick_attempts += 1

        # Check whether vision currently sees the target in the aligned window
        vision_fresh = (
            self.vision_point is not None
            and (now - self._vision_stamp) < self._vision_timeout_s
        )
        if vision_fresh:
            x_cam = self.vision_point.point.x
            z_cam = self.vision_point.point.z
            still_aligned = abs(z_cam - self._target_dist) <= self._depth_tol
        else:
            still_aligned = False

        if still_aligned:
            # Robot hasn't drifted — redo the pick sequence from step 0
            self.get_logger().info(
                f'VERIFY_PICK: still aligned (z={z_cam:.3f} m) — re-running ARM_PICK')
            self._last_x_cam  = x_cam
            self._x_offset_mm = self._get_stepper_target_mm(x_cam)
            self._arm_step    = 0
            self._arm_step_enter()
            self._transition(State.ARM_PICK)
        else:
            # Need to re-align before trying again
            slot_info = SLOT_MAP[self.current_slot]
            self.get_logger().info(
                'VERIFY_PICK: not aligned — re-enabling vision for re-alignment')
            self._set_vision(
                True,
                target_class=slot_info['class'],
                target_slot=slot_info['slot'],
                arm_x_offset_m=slot_info['arm_x_offset_m'],
            )
            self.vision_point  = None
            self._vision_stamp = 0.0
            self._locked_yaw   = None
            self._transition(State.VISUAL_SERVO)

    def _state_retreat(self):
        # Step 0: reverse 50 cm
        if self._retreat_step == 0:
            if not self._action_sent:
                self._send_drive(-0.50, local_frame=True)
                self._action_sent = True
                return
            if self._action_done:
                self._action_sent = False
                self._action_done = False
                self._retreat_step = 1

        # Step 1: 180° turn
        elif self._retreat_step == 1:
            if not self._action_sent:
                self._send_turn(math.radians(180.0))
                self._action_sent = True
                return
            if self._action_done:
                self._retreat_step = 0
                self._transition(State.IDLE)


def main(args=None):
    rclpy.init(args=args)
    node = DockingBrain()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
