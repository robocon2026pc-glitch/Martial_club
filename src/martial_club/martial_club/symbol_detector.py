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

CONFIDENCE_THRESHOLD = 0.50   # detections below this are ignored
DEPTH_PATCH_HALF     = 3      # median patch over (2*3+1)² = 7×7 pixels
MAX_DEPTH_AGE_SEC    = 0.50   # reject depth frame older than this (seconds)
DEBUG_DISPLAY        = False   # publishes annotated image on /vision/debug_image


class SymbolDetector(Node):
    def __init__(self):
        super().__init__('symbol_detector')
        self.bridge = CvBridge()

        # Vision starts DISABLED — FSM enables it explicitly before approach
        self._detection_enabled = threading.Event()

        # Target filters set by FSM via SetVisionMode service.
        # Protected by _target_lock — written from the service thread,
        # read from the vision callback thread.
        self._target_lock    = threading.Lock()
        self._target_class   = ''     # '' = accept any class
        self._target_slot    = 0      # 0 = no slot preference (unused in filter logic)
        self._arm_x_offset_m = -0.1  # updated per-slot by FSM via SetVisionMode

        # Depth state protected by lock — depth and vision callbacks run on
        # separate threads under MultiThreadedExecutor
        self._depth_lock        = threading.Lock()
        self.last_depth_frame   = None
        self.last_depth_recv_ns = 0   # 0 = never received
        self.intrinsics         = None

        # Display frame buffer — vision_callback writes here; main thread reads
        self._display_lock  = threading.Lock()
        self._display_frame = None   # None = nothing to show yet

        # Model path — override at launch: --ros-args -p model_path:=<path>
        _pkg_share = get_package_share_directory('qbotix_vision')
        self.declare_parameter('model_path',
            os.path.join(_pkg_share, 'Models', 'updated.pt'))
        model_path = self.get_parameter('model_path').get_parameter_value().string_value
        self.model = YOLO(model_path)
        self.get_logger().info(f'YOLO model loaded: {model_path}')

        # Service — FSM calls this to enable/disable processing
        self.srv = self.create_service(
            SetVisionMode, 'set_vision_mode', self.toggle_callback)

        # depth_group: always responsive, never blocked by YOLO inference
        # vision_group: may block 100–200 ms during YOLO
        self._depth_group  = MutuallyExclusiveCallbackGroup()
        self._vision_group = MutuallyExclusiveCallbackGroup()

        # ── QoS ──────────────────────────────────────────────────────────────
        # ZED ROS2 wrapper publishes all image/depth topics as BEST_EFFORT.
        # Subscribing as RELIABLE causes a QoS mismatch → zero messages received.
        # Must use BEST_EFFORT to match the publisher.
        zed_qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=5,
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

        # DEBUG_DISPLAY: vision_callback stores the annotated frame in
        # _display_frame; the main thread (see main()) reads and shows it via
        # cv2.imshow. imshow must be called from the main thread — doing it
        # from a callback thread causes X11 errors or silent failure.

        self.get_logger().info(
            'Symbol Detector Online — detection DISABLED until FSM enables it')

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

        # Snapshot depth state under lock
        with self._depth_lock:
            depth_frame   = self.last_depth_frame
            depth_recv_ns = self.last_depth_recv_ns

        # depth never arrived yet
        if depth_frame is None or depth_recv_ns == 0:
            self.get_logger().warning(
                'Waiting for first depth frame...', throttle_duration_sec=2.0)
            return

        # depth frame too stale (ZED pipeline stall or topic not publishing)
        age_sec = (self.get_clock().now().nanoseconds - depth_recv_ns) * 1e-9
        if age_sec > MAX_DEPTH_AGE_SEC:
            self.get_logger().warning(
                f'Depth frame stale ({age_sec:.2f}s > {MAX_DEPTH_AGE_SEC}s) — skipping',
                throttle_duration_sec=1.0)
            return

        # Convert RGB
        try:
            cv_image = self.bridge.imgmsg_to_cv2(msg, desired_encoding='passthrough')
            if len(cv_image.shape) == 3 and cv_image.shape[2] == 4:
                cv_image = cv_image[:, :, :3]
        except Exception as e:
            self.get_logger().error(f'CvBridge RGB failed: {e}')
            return

        # Convert depth once
        try:
            depth_image = self.bridge.imgmsg_to_cv2(
                depth_frame, desired_encoding='passthrough')
        except Exception as e:
            self.get_logger().error(f'CvBridge depth failed: {e}')
            return

        results = self.model(cv_image, verbose=False)

        # Store annotated frame for the main-thread display loop
        # if DEBUG_DISPLAY:
        #     with self._display_lock:
        #         self._display_frame = results[0].plot()
            

        boxes = results[0].boxes
        if len(boxes) == 0:
            return

        h, w  = depth_image.shape[:2]
        fx, fy = self.intrinsics['fx'], self.intrinsics['fy']
        cx, cy = self.intrinsics['cx'], self.intrinsics['cy']

        # Snapshot target filters — written by service thread, read here
        with self._target_lock:
            target_class   = self._target_class
            target_slot    = self._target_slot    # stored for logging only
            arm_x_offset_m = self._arm_x_offset_m

        class_names = self.model.names  # {int_id: 'spear'/'fist'/'palm', ...}

        # ── Filter 1: confidence ─────────────────────────────────────────────
        sorted_boxes = [
            b for b in sorted(boxes, key=lambda b: float(b.conf[0]), reverse=True)
            if float(b.conf[0]) >= CONFIDENCE_THRESHOLD
        ]

        # ── Filter 2: class ──────────────────────────────────────────────────
        # Only keep boxes whose YOLO class matches the FSM-requested target.
        # When target_class is '' (detection disabled path) accept everything.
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
        if DEBUG_DISPLAY:
            with self._display_lock:
                self._display_frame=results[0].plot()
        self.get_logger().info(
            f'Post-filter: class:{target_class!r}  slot:{target_slot}  '
            f'candidates selected: 1  cx:{cx:.1f}px',
            throttle_duration_sec=1.0)

        for box in sorted_boxes:
            conf = float(box.conf[0])
            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
            u = int((x1 + x2) / 2)
            v = int((y1 + y2) / 2)

            # Median over 7×7 patch — robust against single bad pixels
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
            return  # best valid detection published

        self.get_logger().warning(
            f'Selected detection for class:{target_class!r} had invalid depth — skipping frame',
            throttle_duration_sec=1.0)

    def _display_loop(self, stop_event: threading.Event):
        """Runs on the main thread — the only thread allowed to call cv2.imshow."""
        cv2.namedWindow('YOLO Detections', cv2.WINDOW_NORMAL)
        while not stop_event.is_set():
            with self._display_lock:
                frame = self._display_frame
            if frame is not None:
                cv2.imshow('YOLO Detections', frame)
            cv2.waitKey(30)   # 30 ms → ~33 Hz refresh, keeps window responsive
        cv2.destroyAllWindows()


def main(args=None):
    rclpy.init(args=args)
    node = SymbolDetector()
    executor = MultiThreadedExecutor()
    executor.add_node(node)

    stop_event = threading.Event()

    # Spin ROS callbacks on a background thread so the main thread is free for
    # cv2.imshow (X11/OpenCV requires all GUI calls from the main thread)
    spin_thread = threading.Thread(target=executor.spin, daemon=True)
    spin_thread.start()

    try:
        if DEBUG_DISPLAY:
            node._display_loop(stop_event)  # blocks main thread; handles imshow
        else:
            spin_thread.join()              # headless — just wait
    except KeyboardInterrupt:
        pass
    finally:
        stop_event.set()
        executor.shutdown()
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
