import math
import threading
import rclpy
from rclpy.node import Node
from rclpy.action import ActionServer
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from qbotix_msgs.action import DriveBlind, TurnBlind
from rclpy.executors import MultiThreadedExecutor
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup


def euler_from_quaternion(x, y, z, w):
    t3 = +2.0 * (w * z + x * y)
    t4 = +1.0 - 2.0 * (y * y + z * z)
    return math.atan2(t3, t4)


# ── Firmware physical limits — MUST match locomotion.ino ─────────────────────
MAX_WHEEL_VEL  = 1.170
TRACK_WIDTH    = 0.775
MIN_PWM_LINEAR = 40
MAX_PWM_LINEAR = 100
MIN_PWM_TURN   = 70
MAX_PWM_TURN   = 120

# ── Derived velocity limits ───────────────────────────────────────────────────
DRIVE_MIN = (MIN_PWM_LINEAR / 255.0) * MAX_WHEEL_VEL
DRIVE_MAX = (MAX_PWM_LINEAR / 255.0) * MAX_WHEEL_VEL
TURN_MIN  = (MIN_PWM_TURN  / 255.0) * MAX_WHEEL_VEL / (TRACK_WIDTH / 2.0)
TURN_MAX  = (MAX_PWM_TURN  / 255.0) * MAX_WHEEL_VEL / (TRACK_WIDTH / 2.0)

# ── Drive tuning ──────────────────────────────────────────────────────────────
DRIVE_KP                = 3.5
DRIVE_STOP_DIST         = 0.05
DRIVE_HEADING_KP        = 3.0
DRIVE_HEADING_MAX       = 0.45
DRIVE_HEADING_THRESHOLD = math.radians(6.0)

# ── Turn tuning ───────────────────────────────────────────────────────────────
TURN_KP       = 3.5
TURN_STOP_RAD = 0.12


class OdomNavigatorNode(Node):
    def __init__(self):
        super().__init__('odom_navigator')

        self._odom_lock     = threading.Lock()
        self._current_x     = 0.0
        self._current_y     = 0.0
        self._current_yaw   = 0.0
        self._odom_received = False

        self.odom_cb_group   = MutuallyExclusiveCallbackGroup()
        self.action_cb_group = MutuallyExclusiveCallbackGroup()

        self.cmd_vel_pub = self.create_publisher(Twist, '/cmd_vel', 10)

        self.odom_sub = self.create_subscription(
            Odometry, '/odometry/filtered', self.odom_callback, 10,
            callback_group=self.odom_cb_group)

        self._drive_server = ActionServer(
            self, DriveBlind, 'drive_blind',
            self.execute_drive, callback_group=self.action_cb_group)

        self._turn_server = ActionServer(
            self, TurnBlind, 'turn_blind',
            self.execute_turn, callback_group=self.action_cb_group)

        self.get_logger().info('Odom Navigator Action Servers (Drive & Turn) are ready!')

    # ── Odom callback ─────────────────────────────────────────────────────────

    def odom_callback(self, msg):
        q = msg.pose.pose.orientation
        yaw = euler_from_quaternion(q.x, q.y, q.z, q.w)
        with self._odom_lock:
            self._current_x     = msg.pose.pose.position.x
            self._current_y     = msg.pose.pose.position.y
            self._current_yaw   = yaw
            self._odom_received = True

    def _snapshot(self):
        """Atomically read odom state. Returns (x, y, yaw, received)."""
        with self._odom_lock:
            return self._current_x, self._current_y, self._current_yaw, self._odom_received

    # ── Drive action ──────────────────────────────────────────────────────────

    def execute_drive(self, goal_handle):
        req = goal_handle.request
        self.get_logger().info(
            f'Drive goal: target_x={req.target_x:.3f}  target_y={req.target_y:.3f}'
            f'  local_frame={req.local_frame}')

        # Wait until at least one odom message has been received
        rate = self.create_rate(30)
        while rclpy.ok():
            _, _, _, received = self._snapshot()
            if received:
                break
            self.get_logger().warning('Waiting for first odometry message...', throttle_duration_sec=1.0)
            rate.sleep()

        feedback_msg = DriveBlind.Feedback()
        vel_msg      = Twist()

        if req.local_frame:
            # ── Straight body-axis drive ──────────────────────────────────────
            start_x, start_y, locked_heading, _ = self._snapshot()
            self.get_logger().info(
                f'LOCAL FRAME confirmed — heading_lock={math.degrees(locked_heading):.1f}°')
            target_dist = abs(req.target_x)
            is_reverse  = req.target_x < 0
            self.get_logger().info(
                f'LOCAL drive: {req.target_x:+.3f} m  heading_lock={math.degrees(locked_heading):.1f}°'
                f'  start=({start_x:.3f}, {start_y:.3f})')

            while rclpy.ok():
                if goal_handle.is_cancel_requested:
                    vel_msg.linear.x  = 0.0
                    vel_msg.angular.z = 0.0
                    self.cmd_vel_pub.publish(vel_msg)
                    goal_handle.canceled()
                    return DriveBlind.Result()

                cx, cy, cyaw, _ = self._snapshot()
                travelled = math.sqrt((cx - start_x) ** 2 + (cy - start_y) ** 2)
                remaining = target_dist - travelled

                feedback_msg.distance_remaining = remaining
                goal_handle.publish_feedback(feedback_msg)

                if remaining < DRIVE_STOP_DIST:
                    vel_msg.linear.x  = 0.0
                    vel_msg.angular.z = 0.0
                    self.cmd_vel_pub.publish(vel_msg)
                    break

                if is_reverse:
                    raw_linear  = -max(DRIVE_MIN, min(DRIVE_MAX, DRIVE_KP * remaining))
                    raw_angular = 0.0
                else:
                    heading_error = math.atan2(
                        math.sin(locked_heading - cyaw),
                        math.cos(locked_heading - cyaw))
                    raw_linear = max(DRIVE_MIN, min(DRIVE_MAX, DRIVE_KP * remaining))
                    if abs(heading_error) > DRIVE_HEADING_THRESHOLD:
                        raw_angular = max(-DRIVE_HEADING_MAX,
                                         min(DRIVE_HEADING_MAX, DRIVE_HEADING_KP * heading_error))
                    else:
                        raw_angular = 0.0

                vel_msg.linear.x  = raw_linear
                vel_msg.angular.z = raw_angular
                self.cmd_vel_pub.publish(vel_msg)
                rate.sleep()

        else:
            # ── World-frame drive ─────────────────────────────────────────────
            cx0, cy0, _, _ = self._snapshot()
            target_x   = cx0 + req.target_x
            target_y   = cy0 + req.target_y
            is_reverse = req.target_x < 0
            self.get_logger().info(
                f'WORLD drive: target=({target_x:.3f}, {target_y:.3f})')

            while rclpy.ok():
                if goal_handle.is_cancel_requested:
                    vel_msg.linear.x  = 0.0
                    vel_msg.angular.z = 0.0
                    self.cmd_vel_pub.publish(vel_msg)
                    goal_handle.canceled()
                    return DriveBlind.Result()

                cx, cy, cyaw, _ = self._snapshot()
                dist_x   = target_x - cx
                dist_y   = target_y - cy
                distance = math.sqrt(dist_x ** 2 + dist_y ** 2)

                feedback_msg.distance_remaining = distance
                goal_handle.publish_feedback(feedback_msg)

                if distance < DRIVE_STOP_DIST:
                    vel_msg.linear.x  = 0.0
                    vel_msg.angular.z = 0.0
                    self.cmd_vel_pub.publish(vel_msg)
                    break

                if is_reverse:
                    raw_linear  = -max(DRIVE_MIN, min(DRIVE_MAX, DRIVE_KP * distance))
                    raw_angular = 0.0
                else:
                    desired_heading = math.atan2(dist_y, dist_x)
                    heading_error   = math.atan2(
                        math.sin(desired_heading - cyaw),
                        math.cos(desired_heading - cyaw))
                    direction = 1.0 if abs(heading_error) < math.pi / 2 else -1.0

                    raw_linear = math.copysign(
                        max(DRIVE_MIN, min(DRIVE_MAX, DRIVE_KP * distance)),
                        direction)

                    if abs(heading_error) > DRIVE_HEADING_THRESHOLD:
                        raw_angular = max(-DRIVE_HEADING_MAX,
                                         min(DRIVE_HEADING_MAX, DRIVE_HEADING_KP * heading_error))
                    else:
                        raw_angular = 0.0

                vel_msg.linear.x  = raw_linear
                vel_msg.angular.z = raw_angular
                self.cmd_vel_pub.publish(vel_msg)
                rate.sleep()

        goal_handle.succeed()
        result = DriveBlind.Result()
        result.success = True
        return result

    # ── Turn action ───────────────────────────────────────────────────────────

    def execute_turn(self, goal_handle):
        # Snapshot yaw atomically at goal entry
        _, _, start_yaw, _ = self._snapshot()
        target_yaw = start_yaw + goal_handle.request.target_yaw
        self.get_logger().info(
            f'Turn {math.degrees(goal_handle.request.target_yaw):.1f}°'
            f'  (target yaw: {math.degrees(target_yaw):.1f}°)')

        feedback_msg = TurnBlind.Feedback()
        vel_msg      = Twist()
        rate         = self.create_rate(30)

        while rclpy.ok():
            if goal_handle.is_cancel_requested:
                vel_msg.angular.z = 0.0
                self.cmd_vel_pub.publish(vel_msg)
                goal_handle.canceled()
                return TurnBlind.Result()

            _, _, cyaw, _ = self._snapshot()
            error     = target_yaw - cyaw
            yaw_error = math.atan2(math.sin(error), math.cos(error))

            feedback_msg.angular_distance_remaining = abs(yaw_error)
            goal_handle.publish_feedback(feedback_msg)

            if abs(yaw_error) < TURN_STOP_RAD:
                vel_msg.angular.z = 0.0
                self.cmd_vel_pub.publish(vel_msg)
                break

            vel_msg.angular.z = math.copysign(
                max(TURN_MIN, min(TURN_MAX, TURN_KP * abs(yaw_error))),
                yaw_error)
            self.cmd_vel_pub.publish(vel_msg)
            rate.sleep()

        goal_handle.succeed()
        result = TurnBlind.Result()
        result.success = True
        self.get_logger().info('Turn completed successfully.')
        return result


def main(args=None):
    rclpy.init(args=args)
    node = OdomNavigatorNode()
    executor = MultiThreadedExecutor()
    rclpy.spin(node, executor=executor)
    rclpy.shutdown()


if __name__ == '__main__':
    main()
