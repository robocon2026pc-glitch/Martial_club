import os
import threading
import cv2
import rclpy
from rclpy.node import Node
from ament_index_python.packages import get_package_share_directory
from rclpy.executors import MultiThreadedExecutor
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup
from sensor_msgs.msg import Image, CameraInfo
from geometry_msgs.msg import PointStamped
from qbotix_msgs.srv import SetVisionMode
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy, DurabilityPolicy
from cv_bridge import CvBridge
import numpy as np
from ultralytics import YOLO

# ── Changes vs symbol_detector.py ────────────────────────────────────────────
# 1. Default model: updated.engine (TensorRT FP16) instead of updated.pt
#    → inference 15-20 ms vs 100-150 ms on Jetson Orin
# 2. ZED QoS queue depth: 1 instead of 5
#    → always processes the newest frame; stale frames are dropped not queued
# 3. vision_callback: staleness guard — if the depth frame timestamp differs
#    from the RGB frame by > MAX_DEPTH_AGE_SEC the detection is skipped
#    (was already present) — no change needed here since YOLO is now fast
#    enough that stale depth is the only remaining concern
# ─────────────────────────────────────────────────────────────────────────────

CONFIDENCE_THRESHOLD = 0.50
DEPTH_PATCH_HALF     = 3       # median over (2*3+1)² = 7×7 pixels
MAX_DEPTH_AGE_SEC    = 0.50    # reject depth frame older than this
DEBUG_DISPLAY        = False     # show OpenCV window with YOLO detections (for debugging)


class SymbolDetector(Node):
    def __init__(self):
        super().__init__('symbol_detector')
        self.bridge = CvBridge()

        self._detection_enabled = threading.Event()

        self._target_lock    = threading.Lock()
        self._target_class   = ''
        self._target_slot    = 0
        self._arm_x_offset_m = -0.1

        self._depth_lock        = threading.Lock()
        self.last_depth_frame   = None
        self.last_depth_recv_ns = 0

        self.intrinsics = None

        self._display_lock  = threading.Lock()
        self._display_frame = None

        # ── Model: TensorRT engine (FP16) ─────────────────────────────────────
        # updated.engine is produced from updated.pt via:
        #   yolo export model=updated.pt format=engine device=0 half=True workspace=4
        # Inference time on Orin: ~15-20 ms vs ~100-150 ms for the .pt model.
        # The engine is device-specific — regenerate if moving to a different GPU.
        _pkg_share = get_package_share_directory('qbotix_vision')
        self.declare_parameter('model_path',
            os.path.join(_pkg_share, 'Models', 'updated.engine'))
        model_path = self.get_parameter('model_path').get_parameter_value().string_value
        self.model = YOLO(model_path)
        self.get_logger().info(f'YOLO model loaded: {model_path}')

        # Warm up: Ultralytics lazy-loads the TRT CUDA engine on the first
        # inference call. Without this, the first vision_callback blocks for
        # ~1-2s while the engine loads, stalling the visual servo loop.
        # Running it here in __init__ (before any ROS callbacks start) means
        # the engine is fully compiled into CUDA context by the time the FSM
        # enables detection.
        _warmup = np.zeros((640, 640, 3), dtype=np.uint8)
        self.model(_warmup, verbose=False)
        self.get_logger().info('TRT engine warmed up — first inference done')

        self.srv = self.create_service(
            SetVisionMode, 'set_vision_mode', self.toggle_callback)

        self._depth_group  = MutuallyExclusiveCallbackGroup()
        self._vision_group = MutuallyExclusiveCallbackGroup()

        # ── QoS: depth=1 instead of 5 ─────────────────────────────────────────
        # With YOLO at 15-20 ms, the subscriber can keep up with ZED's 30 Hz.
        # depth=1 ensures vision_callback always gets the latest frame — if
        # inference falls behind, frames are dropped (not queued), so the servo
        # never reacts to a position the robot has already passed.
        zed_qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.VOLATILE
        )

        self.image_sub = self.create_subscription(
            Image, '/zed/zed_node/rgb/color/rect/image',
            self.vision_callback, zed_qos,
            callback_group=self._vision_group)

        self.depth_sub = self.create_subscription(
            Image, '/zed/zed_node/depth/depth_registered',
            self.depth_callback, zed_qos,
            callback_group=self._depth_group)

        self.info_sub = self.create_subscription(
            CameraInfo, '/zed/zed_node/rgb/color/rect/image/camera_info',
            self.info_callback, zed_qos,
            callback_group=self._depth_group)

        self.target_pub = self.create_publisher(
            PointStamped, '/vision/symbol_3d_pose', 10)

        self.get_logger().info(
            'Symbol Detector TRT Online — detection DISABLED until FSM enables it')

    # ── Service ───────────────────────────────────────────────────────────────

    def toggle_callback(self, request, response):
        with self._target_lock:
            self._target_class   = request.target_class
            self._target_slot    = request.target_slot
            self._arm_x_offset_m = request.arm_x_offset_m
        if request.enable_detection:
            self._detection_enabled.set()
        else:
            self._detection_enabled.clear()
        status = 'ENABLED' if request.enable_detection else 'DISABLED'
        self.get_logger().info(
            f'Vision {status}  class:{request.target_class!r}  slot:{request.target_slot}'
            f'  arm_x_offset:{request.arm_x_offset_m:+.3f}m')
        response.success = True
        return response

    # ── Subscribers ───────────────────────────────────────────────────────────

    def info_callback(self, msg):
        if self.intrinsics is None:
            self.intrinsics = {
                'fx': msg.k[0], 'cx': msg.k[2],
                'fy': msg.k[4], 'cy': msg.k[5]
            }
            self.get_logger().info(
                f'Camera intrinsics locked: fx={msg.k[0]:.1f} fy={msg.k[4]:.1f} '
                f'cx={msg.k[2]:.1f} cy={msg.k[5]:.1f}')

    def depth_callback(self, msg):
        with self._depth_lock:
            self.last_depth_frame   = msg
            self.last_depth_recv_ns = self.get_clock().now().nanoseconds

    def vision_callback(self, msg):
        if msg.width == 0 or msg.height == 0:
            return
        if not self._detection_enabled.is_set() or self.intrinsics is None:
            return

        with self._depth_lock:
            depth_frame   = self.last_depth_frame
            depth_recv_ns = self.last_depth_recv_ns

        if depth_frame is None or depth_recv_ns == 0:
            self.get_logger().warning(
                'Waiting for first depth frame...', throttle_duration_sec=2.0)
            return

        age_sec = (self.get_clock().now().nanoseconds - depth_recv_ns) * 1e-9
        if age_sec > MAX_DEPTH_AGE_SEC:
            self.get_logger().warning(
                f'Depth frame stale ({age_sec:.2f}s > {MAX_DEPTH_AGE_SEC}s) — skipping',
                throttle_duration_sec=1.0)
            return

        try:
            cv_image = self.bridge.imgmsg_to_cv2(msg, desired_encoding='passthrough')
            if len(cv_image.shape) == 3 and cv_image.shape[2] == 4:
                cv_image = cv_image[:, :, :3]
        except Exception as e:
            self.get_logger().error(f'CvBridge RGB failed: {e}')
            return

        try:
            depth_image = self.bridge.imgmsg_to_cv2(
                depth_frame, desired_encoding='passthrough')
        except Exception as e:
            self.get_logger().error(f'CvBridge depth failed: {e}')
            return

        results = self.model(cv_image, verbose=False)

        if DEBUG_DISPLAY:
            with self._display_lock:
                self._display_frame = results[0].plot()

        boxes = results[0].boxes
        if len(boxes) == 0:
            return

        h, w   = depth_image.shape[:2]
        fx, fy = self.intrinsics['fx'], self.intrinsics['fy']
        cx, cy = self.intrinsics['cx'], self.intrinsics['cy']

        with self._target_lock:
            target_class   = self._target_class
            target_slot    = self._target_slot
            arm_x_offset_m = self._arm_x_offset_m

        class_names = self.model.names

        sorted_boxes = [
            b for b in sorted(boxes, key=lambda b: float(b.conf[0]), reverse=True)
            if float(b.conf[0]) >= CONFIDENCE_THRESHOLD
        ]

        if target_class:
            sorted_boxes = [
                b for b in sorted_boxes
                if class_names[int(b.cls[0])].lower() == target_class.lower()
            ]

        if not sorted_boxes:
            self.get_logger().info(
                f'No detections for class:{target_class!r}', throttle_duration_sec=1.0)
            return

        # ── Filter 3: pick the detection closest to image centre ─────────────
        sorted_boxes = [min(
            sorted_boxes,
            key=lambda b: abs((float(b.xyxy[0][0]) + float(b.xyxy[0][2])) / 2.0 - cx)
        )]

        self.get_logger().info(
            f'Post-filter: class:{target_class!r}  slot:{target_slot}  '
            f'candidates selected: 1  cx:{cx:.1f}px',
            throttle_duration_sec=1.0)

        for box in sorted_boxes:
            conf = float(box.conf[0])
            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
            u = int((x1 + x2) / 2)
            v = int((y1 + y2) / 2)

            u0 = max(0, u - DEPTH_PATCH_HALF)
            u1 = min(w, u + DEPTH_PATCH_HALF + 1)
            v0 = max(0, v - DEPTH_PATCH_HALF)
            v1 = min(h, v + DEPTH_PATCH_HALF + 1)
            patch = depth_image[v0:v1, u0:u1].flatten()
            valid = patch[np.isfinite(patch) & (patch > 0)]

            if len(valid) == 0:
                self.get_logger().warning(
                    f'No valid depth at ({u},{v}) conf:{conf:.2f} — trying next box',
                    throttle_duration_sec=1.0)
                continue

            z = float(np.median(valid))
            x = (u - cx) * z / fx
            y = (v - cy) * z / fy

            point_msg = PointStamped()
            point_msg.header.stamp    = self.get_clock().now().to_msg()
            point_msg.header.frame_id = 'zed_left_camera_frame'
            point_msg.point.x = x
            point_msg.point.y = y
            point_msg.point.z = z

            self.target_pub.publish(point_msg)
            self.get_logger().info(
                f'Target @ X:{x:.3f}m  Y:{y:.3f}m  Z:{z:.3f}m  conf:{conf:.2f}',
                throttle_duration_sec=0.5)
            return

        self.get_logger().warning(
            f'Selected detection for class:{target_class!r} had invalid depth — skipping frame',
            throttle_duration_sec=1.0)

    def _display_loop(self, stop_event: threading.Event):
        cv2.namedWindow('YOLO Detections', cv2.WINDOW_NORMAL)
        while not stop_event.is_set():
            with self._display_lock:
                frame = self._display_frame
            if frame is not None:
                cv2.imshow('YOLO Detections', frame)
            cv2.waitKey(30)
        cv2.destroyAllWindows()


def main(args=None):
    rclpy.init(args=args)
    node = SymbolDetector()
    executor = MultiThreadedExecutor()
    executor.add_node(node)

    stop_event = threading.Event()

    spin_thread = threading.Thread(target=executor.spin, daemon=True)
    spin_thread.start()

    try:
        if DEBUG_DISPLAY:
            node._display_loop(stop_event)
        else:
            spin_thread.join()
    except KeyboardInterrupt:
        pass
    finally:
        stop_event.set()
        executor.shutdown()
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
