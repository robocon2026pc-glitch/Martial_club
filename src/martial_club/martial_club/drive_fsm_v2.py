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
MAX_WHEEL_VEL = 1.170  # m/s
TRACK_WIDTH = 0.775    # m
MIN_PWM_LINEAR = 40
MAX_PWM_LINEAR = 100
MIN_PWM_TURN = 70
MAX_PWM_TURN = 120

# ── Derived velocity limits ───────────────────────────────────────────────────
DRIVE_MIN = (MIN_PWM_LINEAR / 255.0) * MAX_WHEEL_VEL
DRIVE_MAX = (MAX_PWM_LINEAR / 255.0) * MAX_WHEEL_VEL
TURN_MIN = (MIN_PWM_TURN / 255.0) * MAX_WHEEL_VEL / (TRACK_WIDTH / 2.0)
TURN_MAX = (MAX_PWM_TURN / 255.0) * MAX_WHEEL_VEL / (TRACK_WIDTH / 2.0)
print('turn_min: %.3f rad/s turn_max: %.3f rad/s' % (TURN_MIN, TURN_MAX))
# ── Visual-servo gains ───────────────────────────────────────────────────────
KP_ANGULAR = 1.0  # low — firmware MIN_PWM_TURN floors any cmd to ~1.05 rad/s,
                  
KP_LINEAR = 6.0
MAX_ANGULAR = 1.3  # cap angular at exactly TURN_MIN; anything smaller
                        # gets floored to TURN_MIN by firmware anyway
MAX_LINEAR = DRIVE_MAX   # cap linear at 80% of DRIVE_MAX for smoother control

KP_YAW = 1.6
YAW_LOCK_TOL = 0.018  # rad — ~1°, suppress yaw correction below this

# ── Angular deadband: below this x_err, suppress all angular output ───────────
# Firmware clamps any angular cmd up to TURN_MIN (~1.05 rad/s). Errors smaller
# than this cannot be corrected by rotation — the arm stepper handles them.
ANGULAR_SUPPRESS_TOL = 0.03  # m — 6 cm dead zone

WORKING_DIST = 0.3  # coarse approach distance before final approach

# ── Tolerances ────────────────────────────────────────────────────────────────
LATERAL_TOL = 0.09  # ±5 cm — x alignment check threshold

# ── Blind forward drive distance after facing rack ────────────────────────────
SLOT_DRIVE_DIST = 0.0  # m — same for all slots

# ── Team selection — change this one line to switch teams ─────────────────────
TEAM = 'red'  # 'red' or 'blue'

# ── Per-team configurations ───────────────────────────────────────────────────
_RED_CFG = {
    'face_rack_yaw':    math.radians(90.0),
    'forest_turn_yaw': math.radians(90.0),
    'retreat_turn_dir': -1,         # -1 = clockwise (right)
    'pick_priority':    ['O2'],
    # depth_tol — ±z alignment exit threshold (m)
    # target_dist — desired final distance to target (m)
    # arm_x_offset_m — physical offset of arm centre from camera axis (m)
    # arm_offset_mm — stepper correction offset (mm)
    'slot_map': {
        'O1': {
            'distance': 0.275, 'class': 'spear', 'slot': 1,
            'depth_tol': 0.06, 'target_dist': 0.24,
            'arm_x_offset_m': -0.08, 'arm_offset_mm': 20.0,
            'forest_drive_dist': 1.0,
        },
        'O2': {
            'distance': 0.400, 'class': 'fist', 'slot': 2,
            'depth_tol': 0.06, 'target_dist': 0.24,
            'arm_x_offset_m': -0.08, 'arm_offset_mm': 18.0,
            'forest_drive_dist': 1.0,
        },
        'O5': {
            'distance': 0.850, 'class': 'fist', 'slot': 5,
            'depth_tol': 0.07, 'target_dist': 0.20,
            'arm_x_offset_m': +0.03, 'arm_offset_mm': 135.0,
            'forest_drive_dist': 1.0,
        },
        'O6': {
            'distance': 1.050, 'class': 'spear', 'slot': 6,
            'depth_tol': 0.06, 'target_dist': 0.265,
            'arm_x_offset_m': +0.05, 'arm_offset_mm': 135.0,
            'forest_drive_dist': 1.0,
        },
    },
}

_BLUE_CFG = {
    'face_rack_yaw':    math.radians(-90.0),
    'forest_turn_yaw': math.radians(-90.0),
    'retreat_turn_dir': +1,         # +1 = counter-clockwise (left)
    'pick_priority':    ['B2'],
    'slot_map': {
        'B1': {
            'distance': 0.200, 'class': 'spear', 'slot': 1,
            'depth_tol': 0.06, 'target_dist': 0.24,
            'arm_x_offset_m': -0.08, 'arm_offset_mm': 20.0,
            'forest_drive_dist': 1.0,
        },
        'B2': {
            'distance': 0.400, 'class': 'fist', 'slot': 2,
            'depth_tol': 0.06, 'target_dist': 0.24,
            'arm_x_offset_m': -0.08, 'arm_offset_mm': 20.0,
            'forest_drive_dist': 1.0,
        },
        'B5': {
            'distance': 0.850, 'class': 'fist', 'slot': 5,
            'depth_tol': 0.06, 'target_dist': 0.25,
            'arm_x_offset_m': +0.03, 'arm_offset_mm': 135.0,
            'forest_drive_dist': 1.0,
        },
        'B6': {
            'distance': 1.050, 'class': 'spear', 'slot': 6,
            'depth_tol': 0.06, 'target_dist': 0.265,
            'arm_x_offset_m': +0.05, 'arm_offset_mm': 135.0,
            'forest_drive_dist': 1.0,
        },
    },
}

_CFG = _RED_CFG if TEAM == 'red' else _BLUE_CFG

SLOT_MAP          = _CFG['slot_map']
PICK_PRIORITY     = _CFG['pick_priority']
FACE_RACK_YAW     = _CFG['face_rack_yaw']
RETREAT_TURN_DIR  = _CFG['retreat_turn_dir']
FOREST_TURN_YAW   = _CFG['forest_turn_yaw']
RETREAT_TURN_STEP = math.radians(93.0) * RETREAT_TURN_DIR

# ── Arm command modes — must match firmware defines ───────────────────────────
MODE_SERVO = 0.0
MODE_STEPPER = 1.0
MODE_RELAY = 2.0

# ── Arm status ACK values — must match firmware defines ───────────────────────
STATUS_SERVO_DONE = 1
STATUS_STEPPER_DONE = 2
STATUS_RELAY_DONE = 3

# ── Arm ACK timeout ───────────────────────────────────────────────────────────
ARM_ACK_TIMEOUT_S = 15.0

# ── Pick verification timeout ─────────────────────────────────────────────────
VERIFY_TIMEOUT_S = 3.0


class State(Enum):
    IDLE = auto()
    LATERAL_DRIVE = auto()
    FACE_RACK = auto()
    DRIVE_TO_SLOT = auto()
    VISUAL_SERVO = auto()
    ALIGNED = auto()
    ARM_PICK = auto()
    ARM_HOME = auto()
    VERIFY_PICK = auto()
    PICK_FAILED = auto()
    RETREAT = auto()
    VERIFY_DOCK = auto()
    DRIVE_FOREST=auto()


class DockingBrain(Node):
    def __init__(self):
        super().__init__('docking_brain')

        self.cmd_vel_pub = self.create_publisher(Twist, '/cmd_vel', 10)

        self.vision_sub = self.create_subscription(
            PointStamped, '/vision/symbol_3d_pose', self._on_vision, 10)

        self.drive_client = ActionClient(self, DriveBlind, 'drive_blind')
        self.turn_client = ActionClient(self, TurnBlind, 'turn_blind')
        self.vision_client = self.create_client(SetVisionMode, 'set_vision_mode')
        self.odom_sub = self.create_subscription(
            Odometry, '/odometry/filtered', self._odom_callback, 10)

        self.arm_cmd_pub = self.create_publisher(
            Float32MultiArray, 'arm_command', 10)
        self.arm_status_sub = self.create_subscription(
            UInt8, 'arm_status', self._on_arm_status, 10)

        self.proximity_sub = self.create_subscription(
            Bool, 'proximity_sensor', self._on_proximity, 10)
        self.restart_sub = self.create_subscription(
            Bool, '/restart_fsm', self._on_restart, 10)

        self.state = State.IDLE
        self.vision_point = None
        self.current_slot = None
        self.slot_queue = list(PICK_PRIORITY)

        self._action_done = False
        self._action_sent = False
        self._current_goal_handle = None
        self._retreat_step = 0
        self._drive_forest_step=0
        self._current_yaw = 0.0
        self._locked_yaw = None
        self._last_x_cam = 0.0

        # Stale vision guard
        self._vision_stamp = 0.0
        self._vision_timeout_s = 2.0

        self._vision_enabled_globally = False

        # Arm state
        self._arm_step = 0
        self._arm_cmd_sent = False
        self._arm_ack_recv = False
        self._arm_last_status = 0
        self._arm_ack_time = 0.0
        self._x_offset_mm = 0.0
        self._state_enter_time = 0.0

        # Proximity / restart state
        self._proximity_detected = False
        self._restart_requested = False

        # Per-slot params (set when a slot is selected in IDLE)
        self._depth_tol = 0.05
        self._target_dist = 0.28
        self._arm_x_offset_m = -0.08
        self._arm_offset_mm = 20.0
        self._forest_drive_dist = 1.0

        self.create_timer(0.05, self._tick)  # 20 Hz
        self.get_logger().info('Docking Brain v2 (drive_fsm_v2) Online')

    # ── Callbacks ─────────────────────────────────────────────────────────────

    def _on_vision(self, msg: PointStamped):
        self.vision_point = msg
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
        self._action_done = True
        self._current_goal_handle = None
        self.get_logger().info('Action completed')

    def _odom_callback(self, msg: Odometry):
        q = msg.pose.pose.orientation
        siny_cosp = 2.0 * (q.w * q.z + q.x * q.y)
        cosy_cosp = 1.0 - 2.0 * (q.y * q.y + q.z * q.z)
        self._current_yaw = math.atan2(siny_cosp, cosy_cosp)

    def _on_arm_status(self, msg: UInt8):
        self._arm_last_status = msg.data
        self._arm_ack_recv = True

    def _on_proximity(self, msg: Bool):
        self._proximity_detected = msg.data

    def _on_restart(self, msg: Bool):
        if msg.data:
            self._restart_requested = True

    # ── Vision service ────────────────────────────────────────────────────────

    def _set_vision(self, enable: bool, target_class: str = '',
                    target_slot: int = 0, arm_x_offset_m: float = 0.0):
        if not self.vision_client.service_is_ready():
            self.get_logger().warning('Vision service not ready')
            return
        req = SetVisionMode.Request()
        req.enable_detection = enable
        req.target_class = target_class
        req.target_slot = target_slot
        req.arm_x_offset_m = arm_x_offset_m
        future = self.vision_client.call_async(req)
        future.add_done_callback(
            lambda f: self.get_logger().warning('SetVisionMode call failed')
            if f.result() is None or not f.result().success else None
        )
        if enable:
            self.get_logger().info(
                f'Vision ENABLED — class:{target_class!r} slot:{target_slot}'
                f' arm_x_offset:{arm_x_offset_m:+.3f}m')
        else:
            self.get_logger().info('Vision DISABLED')

    # ── Action helpers ────────────────────────────────────────────────────────

    def _send_drive(self, distance_m: float, local_frame: bool = True):
        if not self.drive_client.server_is_ready():
            self.get_logger().error('Drive action server not available')
            return
        goal = DriveBlind.Goal()
        goal.target_x = distance_m
        goal.target_y = 0.0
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
        if new_state in (State.ARM_PICK, State.ARM_HOME, State.VERIFY_PICK):
            self._state_enter_time = self.get_clock().now().nanoseconds / 1e9

    # ── Arm helpers ───────────────────────────────────────────────────────────

    def _get_stepper_target_mm(self, x_cam: float) -> float:
        x_err = x_cam - self._arm_x_offset_m  # residual lateral error after servo
        return x_err * 1000.0 + self._arm_offset_mm

    def _send_arm_cmd(self, value: float, relay: float, mode: float):
        msg = Float32MultiArray()
        msg.data = [float(value), float(relay), float(mode), 0.0]
        self.arm_cmd_pub.publish(msg)
        self._arm_cmd_sent = True
        self._arm_ack_recv = False
        self._arm_last_status = 0
        self._arm_ack_time = self.get_clock().now().nanoseconds / 1e9
        self.get_logger().info(f'ARM CMD value={value} relay={relay} mode={mode}')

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
            case State.PICK_FAILED:
                self._state_pick_failed()
            case State.RETREAT:
                self._state_retreat()
            case State.VERIFY_DOCK:
                self._state_verify_dock()
            case State.DRIVE_FOREST:
                self._state_drive_forest()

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

        # Load per-slot params
        self._depth_tol = slot_info['depth_tol']
        self._target_dist = slot_info['target_dist']
        self._arm_x_offset_m = slot_info['arm_x_offset_m']
        self._arm_offset_mm = slot_info['arm_offset_mm']
        self._forest_drive_dist = slot_info['forest_drive_dist']

        self.get_logger().info(
            f'Targeting slot: {self.current_slot} '
            f'depth_tol={self._depth_tol} target_dist={self._target_dist} '
            f'arm_x_offset={self._arm_x_offset_m:+.3f}m '
            f'forest_drive={self._forest_drive_dist:.2f}m')

        self._action_sent = False
        self.vision_point = None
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
        """Blind forward drive to bring the robot to ~20 cm from the rack slot."""
        if not self._action_sent:
            self._send_drive(SLOT_DRIVE_DIST)
            self._action_sent = True
            return
        if self._action_done:
            self.vision_point = None
            self._vision_stamp = 0.0
            self._locked_yaw = None
            self._transition(State.VISUAL_SERVO)

    def _state_visual_servo(self):
        if self.vision_point is None:
            self.cmd_vel_pub.publish(Twist())
            return

        now = self.get_clock().now().nanoseconds / 1e9
        if (now - self._vision_stamp) > self._vision_timeout_s:
            self.cmd_vel_pub.publish(Twist())
            self.get_logger().warning(
                f'Vision stale ({now - self._vision_stamp:.2f}s) — holding',
                throttle_duration_sec=1.0)
            return

        x_cam = self.vision_point.point.x
        z_cam = self.vision_point.point.z

        x_err = x_cam - self._arm_x_offset_m

        # ── Exit: depth reached ───────────────────────────────────────────────
        if abs(z_cam - self._target_dist) <= self._depth_tol and abs(x_err) <= LATERAL_TOL:
            self.cmd_vel_pub.publish(Twist())
            self._set_vision(False)
            self.get_logger().info(
                f'ALIGNED — x_cam:{x_cam:+.3f}m x_err:{x_err:+.3f}m z:{z_cam:.3f}m')
            self._last_x_cam = x_cam
            self.vision_point = None
            self._action_sent = False
            self._locked_yaw = None
            self._transition(State.ALIGNED)
            return

        twist = Twist()

        # ── Phase 1: coarse approach (z > WORKING_DIST) ───────────────────────
        if z_cam > WORKING_DIST:
            self._locked_yaw = None

            cmd_v = KP_LINEAR * (z_cam - WORKING_DIST)
            twist.linear.x = max(-MAX_LINEAR, min(MAX_LINEAR, cmd_v))

            if abs(x_err) > ANGULAR_SUPPRESS_TOL:
                cmd_w = KP_ANGULAR * (-x_err)
                twist.angular.z = max(-MAX_ANGULAR, min(MAX_ANGULAR, cmd_w))

        # ── Phase 2: final straight approach (z <= WORKING_DIST) ─────────────
        else:
            if self._locked_yaw is None:
                self._locked_yaw = self._current_yaw
                self.get_logger().info(
                    f'Yaw locked at {math.degrees(self._locked_yaw):.2f}° '
                    f'x_err at lock: {x_err:+.3f}m z:{z_cam:.3f}m')

            cmd_v = KP_LINEAR * (z_cam - self._target_dist)
            twist.linear.x = max(-MAX_LINEAR, min(MAX_LINEAR, cmd_v))

            yaw_err = self._locked_yaw - self._current_yaw
            yaw_err = (yaw_err + math.pi) % (2 * math.pi) - math.pi
            
            if abs(yaw_err) > YAW_LOCK_TOL:
                cmd_w = KP_YAW * yaw_err
                twist.angular.z = max(-MAX_ANGULAR, min(MAX_ANGULAR, cmd_w))

        self.get_logger().info(
            f'SERVO x_cam:{x_cam:+.3f} x_err:{x_err:+.3f} z:{z_cam:.3f} '
            f'v:{twist.linear.x:+.3f} w:{twist.angular.z:+.3f}',
            throttle_duration_sec=0.3)
        self.cmd_vel_pub.publish(twist)

    def _state_aligned(self):
        x_cam = self._last_x_cam
        self._x_offset_mm = self._get_stepper_target_mm(x_cam)
        self.get_logger().info(
            f'ALIGNED: x_cam={x_cam:+.4f} m x_offset={self._x_offset_mm:.1f} mm')
        self._arm_step = 0
        self._arm_step_enter()
        self._transition(State.ARM_PICK)

    # ── ARM_PICK ──────────────────────────────────────────────────────────────
    #
    # step 0 — servo → 143° wait SERVO_DONE
    # step 1 — stepper → +x_offset_mm wait STEPPER_DONE
   
    # step 3 — relay CLOSE wait RELAY_DONE
    # → ARM_HOME

    def _state_arm_pick(self):
        if self._arm_step == 0:
            if not self._arm_cmd_sent:
                self._send_arm_cmd(143.0, -1.0, MODE_SERVO)
                return
            if self._arm_timed_out():
                self.get_logger().error('ARM_PICK step 0: servo ACK timeout')
                return
            if self._arm_ack_recv and self._arm_last_status == STATUS_SERVO_DONE:
                self.get_logger().info('ARM_PICK step 0: servo at 143° done')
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
    # step 0 — servo → 110° wait SERVO_DONE
    # step 1 — stepper → -x_offset_mm wait STEPPER_DONE (relative unwind)
    # step 2 — servo → 76° wait SERVO_DONE
    # step 3 — relay OPEN wait RELAY_DONE
    # step 4 — servo → 143° wait SERVO_DONE
    # → RETREAT

    def _state_arm_home(self):
        now = self.get_clock().now().nanoseconds / 1e9
        if (now - self._state_enter_time) < 1.0:
            return

        if self._arm_step == 0:
            if not self._arm_cmd_sent:
                self._send_arm_cmd(110.0, -1.0, MODE_SERVO)
                return
            if self._arm_timed_out():
                self.get_logger().error('ARM_HOME step 0: servo ACK timeout')
                return
            if self._arm_ack_recv and self._arm_last_status == STATUS_SERVO_DONE:
                self.get_logger().info('ARM_HOME step 0: servo at 110° done')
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
                self._send_arm_cmd(76.0, -1.0, MODE_SERVO)
                return
            if self._arm_timed_out():
                self.get_logger().error('ARM_HOME step 2: servo ACK timeout')
                return
            if self._arm_ack_recv and self._arm_last_status == STATUS_SERVO_DONE:
                self.get_logger().info('ARM_HOME step 2: servo at 76° done')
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
                self._send_arm_cmd(143.0, -1.0, MODE_SERVO)
                return
            if self._arm_timed_out():
                self.get_logger().error('ARM_HOME step 4: servo ACK timeout')
                return
            if self._arm_ack_recv and self._arm_last_status == STATUS_SERVO_DONE:
                self.get_logger().info('ARM_HOME step 4: servo at 110° — arm at rest')
                self._proximity_detected = False   # flush any stale reading
                self._arm_step_enter()
                self._transition(State.VERIFY_PICK)
        # elif self._arm_step == 5:
        #     if not self._arm_cmd_sent:
        #         self._send_arm_cmd(+150, -1.0, MODE_STEPPER)
        #         return
        #     if self._arm_timed_out():
        #         self.get_logger().error('ARM_PICK step 1: stepper ACK timeout')
        #         return
        #     if self._arm_ack_recv and self._arm_last_status == STATUS_STEPPER_DONE:
        #         self.get_logger().info(
        #             f'ARM_PICK step 1: stepper at +{self._x_offset_mm:.1f} mm done')
        #         self._arm_step = 6
        #         self._arm_step_enter()
                
        # elif self._arm_step == 6:
        #     if not self._arm_cmd_sent:
        #         self._send_arm_cmd(76.0, -1.0, MODE_SERVO)
        #         return
        #     if self._arm_timed_out():
        #         self.get_logger().error('ARM_HOME step 2: servo ACK timeout')
        #         return
        #     if self._arm_ack_recv and self._arm_last_status == STATUS_SERVO_DONE:
        #         self.get_logger().info('ARM_HOME step 2: servo at 76° done')
        #         self._arm_step_enter()
        #         self._transition(State.RETREAT)


    # ── VERIFY_PICK ───────────────────────────────────────────────────────────
    # Poll proximity_sensor for up to VERIFY_TIMEOUT_S seconds.
    # True  → pick confirmed → RETREAT
    # Timeout → pick failed  → PICK_FAILED (awaits /restart_fsm True)

    def _state_verify_pick(self):
        now = self.get_clock().now().nanoseconds / 1e9
        elapsed = now - self._state_enter_time

        if self._proximity_detected:
            self.get_logger().info(
                f'VERIFY_PICK: pick confirmed by proximity sensor ({elapsed:.2f}s)')
            self._transition(State.RETREAT)
            return

        if elapsed >= VERIFY_TIMEOUT_S:
            self.get_logger().warning(
                f'VERIFY_PICK: no detection after {VERIFY_TIMEOUT_S:.1f}s — pick FAILED')
            self._stop()
            self._transition(State.PICK_FAILED)
            return

        self.get_logger().info(
            f'VERIFY_PICK: waiting for proximity ({elapsed:.1f}/{VERIFY_TIMEOUT_S:.1f}s)',
            throttle_duration_sec=0.5)

    # ── PICK_FAILED ───────────────────────────────────────────────────────────
    # Robot is stopped. Operator must publish True on /restart_fsm to retry.
    # The failed slot is pushed back to the front of the queue.

    def _state_pick_failed(self):
        if not self._restart_requested:
            self.get_logger().info(
                'PICK_FAILED: publish True on /restart_fsm to restart',
                throttle_duration_sec=2.0)
            return

        self._restart_requested = False
        self.get_logger().info(
            f'PICK_FAILED: restart received — re-queuing slot {self.current_slot}')
        self.slot_queue.insert(0, self.current_slot)
        self._retreat_step = 0
        self._arm_step = 0
        self._arm_step_enter()
        self._transition(State.IDLE)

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

        # Step 1: first 90° turn
        elif self._retreat_step == 1:
            if not self._action_sent:
                self._send_turn(RETREAT_TURN_STEP)
                self._action_sent = True
                return
            if self._action_done:
                self._action_sent = False
                self._action_done = False
                self._retreat_step = 2

        # Step 2: second 90° turn (completes 180°)
        elif self._retreat_step == 2:
            if not self._action_sent:
                self._send_turn(RETREAT_TURN_STEP)
                self._action_sent = True
                return
            if self._action_done:
                self._retreat_step = 0
                self._transition(State.VERIFY_DOCK)


    # ── VERIFY_DOCK ───────────────────────────────────────────────────────────
    # After the 180° retreat turn, hold position and wait for the other bot to
    # dock and take the object.  Sensor goes False when the object is no longer
    # present → docking confirmed → IDLE for the next slot.

    def _state_verify_dock(self):
        if not self._proximity_detected:
            self.get_logger().info(
                'VERIFY_DOCK: object taken — dock confirmed, proceeding to IDLE')
            self._transition(State.DRIVE_FOREST)
            return

        self.get_logger().info(
            'VERIFY_DOCK: waiting for other bot to dock and take object...',
            throttle_duration_sec=1.0)

    def _state_drive_forest(self):
        if self._drive_forest_step == 0:
            if not self._action_sent:
                self._send_drive(2.2, local_frame=True)
                self._action_sent = True
                return
            if self._action_done:
                self._action_sent = False
                self._action_done = False
                self._drive_forest_step = 1

        elif self._drive_forest_step == 1:
            if not self._action_sent:
                self._send_turn(FOREST_TURN_YAW)
                self._action_sent = True
                return
            if self._action_done:
                self._action_sent = False
                self._action_done = False
                self._drive_forest_step = 2

        elif self._drive_forest_step == 2:
            if not self._action_sent:
                self._send_drive(self._forest_drive_dist, local_frame=True)
                self._action_sent = True
                return
            if self._action_done:
                self._drive_forest_step = 0
                self._transition(State.IDLE)



def main(args=None):
    rclpy.init(args=args)
    node = DockingBrain()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
