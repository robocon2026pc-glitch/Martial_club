import math
import rclpy
from rclpy.node import Node
from rclpy.action import ActionClient
from enum import Enum, auto
from geometry_msgs.msg import Twist, PointStamped
from qbotix_msgs.action import DriveBlind, TurnBlind
from qbotix_msgs.srv import SetVisionMode
from nav_msgs.msg import Odometry

# ── Visual-servo gains ───────────────────────────────────────────────────────
KP_ANGULAR      = 1.5
KP_LINEAR       = 5.0
MAX_ANGULAR     = 0.70
MAX_LINEAR      = 0.30

# ── Firmware physical limits — MUST match locomotion.ino ─────────────────────
MAX_WHEEL_VEL  = 1.170   # m/s
TRACK_WIDTH    = 0.775   # m
MIN_PWM_LINEAR = 60
MAX_PWM_LINEAR = 80
MIN_PWM_TURN   = 75
MAX_PWM_TURN   = 90

# ── Derived velocity limits — automatically in sync with firmware ─────────────
DRIVE_MIN = (MIN_PWM_LINEAR / 255.0) * MAX_WHEEL_VEL                         # ~0.183 m/s
DRIVE_MAX = (MAX_PWM_LINEAR / 255.0) * MAX_WHEEL_VEL                         # ~0.321 m/s
TURN_MIN  = (MIN_PWM_TURN   / 255.0) * MAX_WHEEL_VEL / (TRACK_WIDTH / 2.0)  # ~0.592 rad/s
TURN_MAX  = (MAX_PWM_TURN   / 255.0) * MAX_WHEEL_VEL / (TRACK_WIDTH / 2.0)  # ~0.820 rad/s

# ── Angular deadband suppression threshold ────────────────────────────────────
# Below this x_cam error the firmware would snap the angular command up to
# MIN_PWM_TURN, causing oscillation. Suppress angular output instead.
ANGULAR_SUPPRESS_TOL = 0.03   # m — ~3 cm lateral dead zone

# ── Arm-offset alignment ──────────────────────────────────────────────────────
# Physical offset of the arm centre from the camera optical axis (metres).
# Negative = arm is to the LEFT of camera centre. Corrected in Phase 1 only.
ARM_X_OFFSET_M = 0.0   # tune to match your robot geometry

KP_YAW       = 1.6    # tune — start low, increase if drift is visible
YAW_LOCK_TOL = 0.018  # radians — ~0.9°, below this don't correct

# ── Tolerances ────────────────────────────────────────────────────────────────
LATERAL_TOL     = 0.09   # ±5 cm — x alignment threshold (reserved for future use)
DEPTH_TOL       = 0.04   # ±3 cm — depth alignment done
TARGET_DISTANCE = 0.24  # desired final distance to target (m)
WORKING_DIST    = 0.30   # coarse approach distance before final approach

# ── Face-rack turn angle ──────────────────────────────────────────────────────
# 90° + 5° to get a slightly better camera angle toward the rack.
FACE_RACK_YAW = math.radians(95.0)

# ── Slot definitions ───────────────────────────────────────────
# Rack layout (facing the rack): {1:SPEAR, 2:FIST, 3:PALM, 4:PALM, 5:FIST, 6:SPEAR}
# 'distance'  — lateral drive from robot start position (m)
# 'class'     — YOLO class name the detector must filter for at this slot
# 'slot'      — rack slot number (1–6) passed to detector for left/right disambiguation
SLOT_MAP = {
    'O1': {'distance': 0.000, 'class': 'spear', 'slot': 1},
    'O2': {'distance': 0.350, 'class': 'fist',  'slot': 2},
    'O3': {'distance': 0.440, 'class': 'palm',  'slot': 3},
    'O4': {'distance': 0.640, 'class': 'palm',  'slot': 4},
    'O5': {'distance': 0.840, 'class': 'fist',  'slot': 5},
    'O6': {'distance': 1.040, 'class': 'spear', 'slot': 6},
}

PICK_PRIORITY = ['O2']


class State(Enum):
    IDLE          = auto()
    LATERAL_DRIVE = auto()
    FACE_RACK     = auto()
    VISUAL_SERVO  = auto()
    ALIGNED       = auto()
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
            Odometry, '/odometryfiltered', self._odom_callback, 10)

        self.state        = State.IDLE
        self.vision_point = None
        self.current_slot = None
        self.slot_queue   = list(PICK_PRIORITY)  # ordered list of slots to visit

        self._action_done         = False
        self._action_sent         = False
        self._current_goal_handle = None
        self._retreat_step        = 0

        # Yaw state
        self._locked_yaw  = None
        self._current_yaw = 0.0

        self.create_timer(0.05, self._tick)  # 20 Hz
        self.get_logger().info('Docking Brain Online')

    # ── Callbacks ─────────────────────────────────────────────────────────────

    def _on_vision(self, msg: PointStamped):
        self.vision_point = msg

    def _on_goal_accepted(self, future):
        goal_handle = future.result()
        if not goal_handle.accepted:
            self.get_logger().error('Goal rejected by server')
            self._action_done = True
            self._action_sent = False  # allow the state to retry or bail out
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

    # ── Vision service ────────────────────────────────────────────────────────

    def _set_vision(self, enable: bool, target_class: str = '', target_slot: int = 0):
        """
        enable       — True to start detection, False to stop.
        target_class — YOLO class name to filter ('spear', 'fist', 'palm').
                       Empty string means accept any class (used on disable calls).
        target_slot  — Rack slot number (1–6) for left/right disambiguation.
                       0 means no preference (used on disable calls).
        """
        if not self.vision_client.service_is_ready():
            self.get_logger().warning('Vision service not ready')
            return
        req = SetVisionMode.Request()
        req.enable_detection = enable
        req.target_class     = target_class
        req.target_slot      = target_slot
        future = self.vision_client.call_async(req)
        future.add_done_callback(
            lambda f: self.get_logger().warning('SetVisionMode call failed')
            if f.result() is None or not f.result().success else None
        )
        if enable:
            self.get_logger().info(
                f'Vision ENABLED — class:{target_class!r}  slot:{target_slot}')
        else:
            self.get_logger().info('Vision DISABLED')

    # ── Action helpers 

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

    # ── Main tick ─────────────────────────────────────────────────────────────

    def _tick(self):
        match self.state:
            case State.IDLE:
                self._state_idle()
            case State.LATERAL_DRIVE:
                self._state_lateral_drive()
            case State.FACE_RACK:
                self._state_face_rack()
            case State.VISUAL_SERVO:
                self._state_visual_servo()
            case State.ALIGNED:
                pass  # done — wait here
            case State.RETREAT:
                self._state_retreat()

    # ── States ────────────────────────────────────────────────────────────────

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
        self.get_logger().info(f'Targeting slot: {self.current_slot}')
        self._action_sent = False
        self.vision_point = None
        slot_info = SLOT_MAP[self.current_slot]
        self._set_vision(
                True,
                target_class=slot_info['class'],
                target_slot=slot_info['slot'],
            )
        self._transition(State.LATERAL_DRIVE)

    def _state_lateral_drive(self):
        distance = SLOT_MAP[self.current_slot]['distance']
        if distance == 0.0:
            self._action_sent = False
            self._transition(State.FACE_RACK)
            return
        if not self._action_sent:
            self._send_drive(distance)
            self._action_sent = True
            return
        if self._action_done:
            self._action_sent = False
            self._transition(State.FACE_RACK)

    def _state_face_rack(self):
        if not self._action_sent:
            self._send_turn(FACE_RACK_YAW)
            self._action_sent = True
            return
        if self._action_done:
            self._action_sent = False
            self.vision_point = None
            # Enable vision with class + slot filters so detector only tracks
            # the correct object and disambiguates left/right duplicates.
            slot_info = SLOT_MAP[self.current_slot]
            self._set_vision(
                True,
                target_class=slot_info['class'],
                target_slot=slot_info['slot'],
            )
            self._transition(State.VISUAL_SERVO)

    def _state_visual_servo(self):
        if self.vision_point is None:
            self.cmd_vel_pub.publish(Twist())
            return
        
        x_cam = self.vision_point.point.x
        z_cam = self.vision_point.point.z

        # x_err: lateral gap between target and arm centre.
        # Corrected in Phase 1 only; Phase 2 drives straight in.
        x_err = x_cam - ARM_X_OFFSET_M

        # ── Exit: depth reached ───────────────────────────────────────────────
        if abs(z_cam - TARGET_DISTANCE) <= DEPTH_TOL:
            self.cmd_vel_pub.publish(Twist())
            self._set_vision(False)
            self.get_logger().info(
                f'ALIGNED — x_cam:{x_cam:+.3f}m  x_err:{x_err:+.3f}m  z:{z_cam:.3f}m')
            self.vision_point = None
            self._action_sent = False
            self._locked_yaw  = None
            self._transition(State.ALIGNED)
            return

        twist = Twist()
    
        # ── Phase 1: coarse approach (z > WORKING_DIST) ───────────────────────
        if z_cam > WORKING_DIST:
            self._locked_yaw = None   # keep clearing until Phase 2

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
                    f'Yaw locked at {math.degrees(self._locked_yaw):.2f}°  '
                    f'x_err at lock: {x_err:+.3f}m  z:{z_cam:.3f}m')

            cmd_v = KP_LINEAR * (z_cam - TARGET_DISTANCE)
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
    # def _state_visual_servo(self):
    #     if self.vision_point is None:
    #         self.cmd_vel_pub.publish(Twist())
    #         return

    #     x_cam = self.vision_point.point.x
    #     z_cam = self.vision_point.point.z

    #     # Exit: aligned on both axes
    #     if abs(x_cam) < LATERAL_TOL and abs(z_cam - TARGET_DISTANCE) < DEPTH_TOL:
    #         self.cmd_vel_pub.publish(Twist())
    #         self._set_vision(False)
    #         self.get_logger().info(f'Aligned — x:{x_cam:.3f}m  z:{z_cam:.3f}m')
    #         self._transition(State.IDLE)
    #         return

    #     twist = Twist()

    #     # Phase 1: coarse approach to working distance
    #     if z_cam > WORKING_DIST:
    #         cmd_v = KP_LINEAR * (z_cam - WORKING_DIST)
    #         twist.linear.x = max(-MAX_LINEAR, min(MAX_LINEAR, cmd_v))
        
    #     # Phase 2: rotate to center x
    #     elif abs(x_cam) > LATERAL_TOL:
    #         cmd_w = KP_ANGULAR * (-x_cam)
    #         twist.angular.z = max(-MAX_ANGULAR, min(MAX_ANGULAR, cmd_w))

    #     # Phase 3: final straight approach
    #     else:
    #         cmd_v = KP_LINEAR * (z_cam - TARGET_DISTANCE)
    #         twist.linear.x = max(-MAX_LINEAR, min(MAX_LINEAR, cmd_v))

    #     self.cmd_vel_pub.publish(twist)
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
