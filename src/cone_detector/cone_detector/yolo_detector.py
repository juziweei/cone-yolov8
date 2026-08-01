#!/usr/bin/env python3
from collections import deque
import rclpy
from rclpy.node import Node
from rclpy.executors import ExternalShutdownException
from rclpy.qos import (
    QoSDurabilityPolicy,
    QoSHistoryPolicy,
    QoSProfile,
    QoSReliabilityPolicy,
)
from sensor_msgs.msg import CompressedImage, Image
from cv_bridge import CvBridge
import cv2
import numpy as np
from ultralytics import YOLO
from cone_interfaces.msg import Cone, ConeArray
from pathlib import Path
import time


class YOLOConeDetector(Node):
    def __init__(self):
        super().__init__('yolo_cone_detector')
        
        # ========== 可配置参数 ==========
        self.declare_parameter('model_path', 'models/best.pt')
        self.declare_parameter('inference_imgsz', 640)
        self.declare_parameter('conf_threshold', 0.5)
        self.declare_parameter('low_conf_gate_enabled', True)
        self.declare_parameter('low_conf_candidate_min_conf', 0.35)
        self.declare_parameter('low_conf_min_area_px', 120.0)
        self.declare_parameter('low_conf_stable_frames', 2)
        self.declare_parameter('low_conf_match_dist_px', 28.0)
        self.declare_parameter('low_conf_rescue_class_names', [''])
        self.declare_parameter('low_conf_log_interval', 0)
        self.declare_parameter('freeze_on_first_detection', False)
        self.declare_parameter('image_topic', '/camera/image_raw')
        self.declare_parameter('image_queue_depth', 1)
        self.declare_parameter('use_compressed', False)
        self.declare_parameter('roi_crop_enabled', False)
        self.declare_parameter('roi_x_min_ratio', 0.0)
        self.declare_parameter('roi_x_max_ratio', 1.0)
        self.declare_parameter('roi_y_min_ratio', 0.0)
        self.declare_parameter('roi_y_max_ratio', 1.0)
        self.declare_parameter('max_fps', 10.0)
        self.declare_parameter('publish_debug_image', True)
        self.declare_parameter('debug_image_every_n', 1)
        self.declare_parameter('enable_hsv_check', True)
        self.declare_parameter('hsv_override_label', True)
        self.declare_parameter('hsv_override_cone_color', True)
        self.declare_parameter('hsv_log_interval', 50)
        self.declare_parameter('hsv_draw_mismatch', True)
        self.declare_parameter('hsv_check_every_n', 1)
        self.declare_parameter('detect_log_interval', 0)
        self.declare_parameter('latency_log_interval', 30)
        self.declare_parameter('latency_warn_ms', 0.0)
        self.declare_parameter('hsv_s_min', 60)
        self.declare_parameter('hsv_v_min', 50)
        self.declare_parameter('hsv_red_h1_low', 0)
        self.declare_parameter('hsv_red_h1_high', 10)
        self.declare_parameter('hsv_red_h2_low', 160)
        self.declare_parameter('hsv_red_h2_high', 179)
        self.declare_parameter('hsv_yellow_low', 18)
        self.declare_parameter('hsv_yellow_high', 38)
        self.declare_parameter('hsv_blue_low', 100)
        self.declare_parameter('hsv_blue_high', 130)
        
        # 获取参数
        model_path = self.get_parameter('model_path').value
        self.inference_imgsz = max(32, int(self.get_parameter('inference_imgsz').value))
        self.conf_thresh = float(self.get_parameter('conf_threshold').value)
        self.low_conf_gate_enabled = bool(self.get_parameter('low_conf_gate_enabled').value)
        self.low_conf_candidate_min_conf = float(self.get_parameter('low_conf_candidate_min_conf').value)
        self.low_conf_min_area_px = float(self.get_parameter('low_conf_min_area_px').value)
        self.low_conf_stable_frames = max(1, int(self.get_parameter('low_conf_stable_frames').value))
        self.low_conf_match_dist_px = float(self.get_parameter('low_conf_match_dist_px').value)
        raw_low_conf_rescue_class_names = self.get_parameter('low_conf_rescue_class_names').value
        if isinstance(raw_low_conf_rescue_class_names, str):
            raw_low_conf_rescue_class_names = [raw_low_conf_rescue_class_names]
        self.low_conf_rescue_class_names = [
            str(name).strip()
            for name in list(raw_low_conf_rescue_class_names)
            if str(name).strip()
        ]
        self.low_conf_log_interval = int(self.get_parameter('low_conf_log_interval').value)
        self.freeze_on_first_detection = bool(self.get_parameter('freeze_on_first_detection').value)
        self.image_queue_depth = max(1, int(self.get_parameter('image_queue_depth').value))
        self.use_compressed = bool(self.get_parameter('use_compressed').value)
        self.roi_crop_enabled = bool(self.get_parameter('roi_crop_enabled').value)
        self.roi_x_min_ratio = float(self.get_parameter('roi_x_min_ratio').value)
        self.roi_x_max_ratio = float(self.get_parameter('roi_x_max_ratio').value)
        self.roi_y_min_ratio = float(self.get_parameter('roi_y_min_ratio').value)
        self.roi_y_max_ratio = float(self.get_parameter('roi_y_max_ratio').value)
        self.max_fps = self.get_parameter('max_fps').value
        self.publish_debug_image = bool(self.get_parameter('publish_debug_image').value)
        self.debug_image_every_n = int(self.get_parameter('debug_image_every_n').value)
        self.enable_hsv_check = self.get_parameter('enable_hsv_check').value
        self.hsv_override_label = bool(self.get_parameter('hsv_override_label').value)
        self.hsv_override_cone_color = bool(self.get_parameter('hsv_override_cone_color').value)
        self.hsv_log_interval = self.get_parameter('hsv_log_interval').value
        self.hsv_draw_mismatch = self.get_parameter('hsv_draw_mismatch').value
        self.hsv_check_every_n = int(self.get_parameter('hsv_check_every_n').value)
        self.detect_log_interval = int(self.get_parameter('detect_log_interval').value)
        self.latency_log_interval = int(self.get_parameter('latency_log_interval').value)
        self.latency_warn_ms = float(self.get_parameter('latency_warn_ms').value)
        self.hsv_s_min = int(self.get_parameter('hsv_s_min').value)
        self.hsv_v_min = int(self.get_parameter('hsv_v_min').value)
        self.hsv_red_h1_low = int(self.get_parameter('hsv_red_h1_low').value)
        self.hsv_red_h1_high = int(self.get_parameter('hsv_red_h1_high').value)
        self.hsv_red_h2_low = int(self.get_parameter('hsv_red_h2_low').value)
        self.hsv_red_h2_high = int(self.get_parameter('hsv_red_h2_high').value)
        self.hsv_yellow_low = int(self.get_parameter('hsv_yellow_low').value)
        self.hsv_yellow_high = int(self.get_parameter('hsv_yellow_high').value)
        self.hsv_blue_low = int(self.get_parameter('hsv_blue_low').value)
        self.hsv_blue_high = int(self.get_parameter('hsv_blue_high').value)
        self.low_conf_candidate_min_conf = max(0.0, self.low_conf_candidate_min_conf)
        self.low_conf_min_area_px = max(0.0, self.low_conf_min_area_px)
        self.low_conf_match_dist_px = max(1.0, self.low_conf_match_dist_px)
        self.roi_x_min_ratio = min(max(0.0, self.roi_x_min_ratio), 1.0)
        self.roi_x_max_ratio = min(max(0.0, self.roi_x_max_ratio), 1.0)
        self.roi_y_min_ratio = min(max(0.0, self.roi_y_min_ratio), 1.0)
        self.roi_y_max_ratio = min(max(0.0, self.roi_y_max_ratio), 1.0)
        if self.roi_crop_enabled and (
            self.roi_x_max_ratio <= self.roi_x_min_ratio
            or self.roi_y_max_ratio <= self.roi_y_min_ratio
        ):
            self.get_logger().warn(
                'ROI crop disabled because ratios are invalid: '
                f'x=({self.roi_x_min_ratio:.3f}, {self.roi_x_max_ratio:.3f}), '
                f'y=({self.roi_y_min_ratio:.3f}, {self.roi_y_max_ratio:.3f})'
            )
            self.roi_crop_enabled = False
        if self.low_conf_candidate_min_conf > self.conf_thresh:
            self.low_conf_candidate_min_conf = self.conf_thresh
        self.infer_conf_thresh = self.conf_thresh
        if self.low_conf_gate_enabled and self.low_conf_candidate_min_conf < self.conf_thresh:
            self.infer_conf_thresh = self.low_conf_candidate_min_conf
        self.low_conf_required_history_hits = max(0, self.low_conf_stable_frames - 1)
        self.recent_detection_history = deque(maxlen=max(1, self.low_conf_required_history_hits))
        
        # ========== 初始化 ==========
        self.bridge = CvBridge()
        
        # 加载 YOLO 模型
        model_path = Path(str(model_path))
        if not model_path.exists():
            raise FileNotFoundError(f"Model path not found: {model_path}")
        self.get_logger().info(f'Loading YOLO model from: {model_path}')
        self.model = YOLO(str(model_path))
        self.low_conf_rescue_class_ids = self._resolve_low_conf_rescue_class_ids(
            self.low_conf_rescue_class_names
        )
        self.hsv_total = 0
        self.hsv_match = 0
        self.hsv_by_class = {}
        self.frame_count = 0
        self.detect_log_count = 0
        self.pipeline_latency_count = 0
        self.pipeline_latency_total_ms = 0.0
        self.pipeline_latency_min_ms = float('inf')
        self.pipeline_latency_max_ms = 0.0
        self.preview_frozen = False
        
        # ========== 订阅话题 ==========
        image_topic = self.get_parameter('image_topic').value
        image_qos = QoSProfile(
            history=QoSHistoryPolicy.KEEP_LAST,
            depth=self.image_queue_depth,
            reliability=QoSReliabilityPolicy.BEST_EFFORT,
            durability=QoSDurabilityPolicy.VOLATILE,
        )
        if self.use_compressed:
            self.create_subscription(
                CompressedImage,
                image_topic,
                self.compressed_image_callback,
                image_qos,
            )
        else:
            self.create_subscription(
                Image,
                image_topic,
                self.image_only_callback,
                image_qos,
            )
        
        # ========== 发布话题 ==========
        self.debug_image_pub = self.create_publisher(Image, '/yolo/debug_image', 1)
        self.cone_pub = self.create_publisher(ConeArray, '/yolo/cones', 10)
        self.last_process_wall_time = 0.0
        self.class_color_map = {
            'BLUE': Cone.BLUE,
            'RED': Cone.RED,
            'YELLOW_BIG': Cone.YELLOW_BIG,
            'YELLOW_SMALL': Cone.YELLOW_SMALL,
            'UNKNOWN': Cone.UNKNOWN,
            'blue_cone': Cone.BLUE,
            'red_cone': Cone.RED,
            'big_yellow_cone': Cone.YELLOW_BIG,
            'small_yellow_cone': Cone.YELLOW_SMALL,
            'orange_big': Cone.YELLOW_BIG,
            'orange_small': Cone.YELLOW_SMALL,
            'ORANGE_BIG': Cone.YELLOW_BIG,
            'ORANGE_SMALL': Cone.YELLOW_SMALL,
            'RED_BIG': Cone.RED,
            'red_big_cone': Cone.RED,
            'big_red_cone': Cone.RED,
        }
        
        self.get_logger().info('✓ YOLO Cone Detector initialized')
        self.get_logger().info(f'Inference image size: {self.inference_imgsz}')
        self.get_logger().info(
            'Low-conf gate: '
            f'enabled={self.low_conf_gate_enabled}, infer_conf={self.infer_conf_thresh:.2f}, '
            f'publish_conf={self.conf_thresh:.2f}, min_area={self.low_conf_min_area_px:.1f}, '
            f'stable_frames={self.low_conf_stable_frames}, match_dist_px={self.low_conf_match_dist_px:.1f}'
        )
        self.get_logger().info(f'Preview freeze on first detection: {self.freeze_on_first_detection}')
        if self.low_conf_rescue_class_ids is None:
            self.get_logger().info('Low-conf rescue classes: all classes')
        else:
            names = [self._get_class_name(cls_id) for cls_id in sorted(self.low_conf_rescue_class_ids)]
            self.get_logger().info(
                f"Low-conf rescue classes: {', '.join(names) if names else 'none'}"
            )
        if self.roi_crop_enabled:
            self.get_logger().info(
                'ROI crop: '
                f'x=({self.roi_x_min_ratio:.3f}, {self.roi_x_max_ratio:.3f}), '
                f'y=({self.roi_y_min_ratio:.3f}, {self.roi_y_max_ratio:.3f})'
            )
        else:
            self.get_logger().info('ROI crop: disabled')
        self.get_logger().info(f'Image subscription queue depth: {self.image_queue_depth}')


    def _should_process(self) -> bool:
        if self.max_fps <= 0:
            return True
        now = time.monotonic()
        min_interval = 1.0 / float(self.max_fps)
        if (now - self.last_process_wall_time) < min_interval:
            return False
        self.last_process_wall_time = now
        return True

    def _wants_debug_image(self) -> bool:
        if not self.publish_debug_image:
            return False
        if self.debug_image_every_n > 1 and self.frame_count % self.debug_image_every_n != 0:
            return False
        try:
            if self.debug_image_pub.get_subscription_count() == 0:
                return False
        except Exception:
            pass
        return True

    def _record_pipeline_latency(self, elapsed_ms: float, mode: str) -> None:
        self.pipeline_latency_count += 1
        self.pipeline_latency_total_ms += elapsed_ms
        if elapsed_ms < self.pipeline_latency_min_ms:
            self.pipeline_latency_min_ms = elapsed_ms
        if elapsed_ms > self.pipeline_latency_max_ms:
            self.pipeline_latency_max_ms = elapsed_ms

        if self.latency_warn_ms > 0.0 and elapsed_ms >= self.latency_warn_ms:
            self.get_logger().warn(
                f'Pipeline latency high ({mode}): {elapsed_ms:.2f} ms'
            )

        if self.latency_log_interval > 0 and self.pipeline_latency_count % self.latency_log_interval == 0:
            avg_ms = self.pipeline_latency_total_ms / self.pipeline_latency_count
            self.get_logger().info(
                'Pipeline latency '
                f'({mode}): last={elapsed_ms:.2f} ms, avg={avg_ms:.2f} ms, '
                f'min={self.pipeline_latency_min_ms:.2f} ms, '
                f'max={self.pipeline_latency_max_ms:.2f} ms, '
                f'n={self.pipeline_latency_count}'
            )

    def _maybe_log_detected(self, detected_count: int) -> None:
        if detected_count <= 0:
            return
        self.detect_log_count += 1
        if self.detect_log_interval <= 0 or self.detect_log_count % self.detect_log_interval == 0:
            self.get_logger().info(f'Detected {detected_count} cones (image-only)')

    def _extract_boxes(self, results):
        if not results or results[0] is None or results[0].boxes is None:
            return None
        boxes = results[0].boxes
        if len(boxes) == 0:
            return None
        xyxy = boxes.xyxy
        conf = boxes.conf
        cls = boxes.cls
        return (
            xyxy.cpu().numpy(),
            conf.cpu().numpy(),
            cls.cpu().numpy().astype(int),
        )

    def _decode_compressed(self, msg: CompressedImage):
        buf = np.frombuffer(msg.data, dtype=np.uint8)
        image = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError("cv2.imdecode returned None for CompressedImage")
        return image

    def _bbox_center_area(self, bbox):
        x1, y1, x2, y2 = bbox.astype(float)
        if x2 < x1:
            x1, x2 = x2, x1
        if y2 < y1:
            y1, y2 = y2, y1
        width = max(0.0, x2 - x1)
        height = max(0.0, y2 - y1)
        center_x = x1 + width / 2.0
        center_y = y1 + height / 2.0
        return center_x, center_y, width * height

    def _push_detection_history(self, frame_detections):
        if self.low_conf_required_history_hits <= 0:
            return
        self.recent_detection_history.append(frame_detections)

    def _is_temporally_stable(self, cls_id: int, center_x: float, center_y: float) -> bool:
        if self.low_conf_required_history_hits <= 0:
            return True
        if len(self.recent_detection_history) < self.low_conf_required_history_hits:
            return False
        max_dist_sq = self.low_conf_match_dist_px * self.low_conf_match_dist_px
        for prev_frame in self.recent_detection_history:
            found_match = False
            for prev_cls_id, prev_x, prev_y, _ in prev_frame:
                if prev_cls_id != cls_id:
                    continue
                dx = prev_x - center_x
                dy = prev_y - center_y
                if (dx * dx + dy * dy) <= max_dist_sq:
                    found_match = True
                    break
            if not found_match:
                return False
        return True

    def _apply_low_conf_gate(self, extracted):
        if extracted is None:
            self._push_detection_history([])
            return None

        xyxy, confs, clses = extracted
        if xyxy.shape[0] == 0:
            self._push_detection_history([])
            return None

        frame_detections = []
        keep_indices = []
        rescued_low_conf = 0
        for idx, (bbox, conf, cls_id) in enumerate(zip(xyxy, confs, clses, strict=False)):
            cls_int = int(cls_id)
            conf_f = float(conf)
            center_x, center_y, area = self._bbox_center_area(bbox)
            frame_detections.append((cls_int, center_x, center_y, area))

            if conf_f >= self.conf_thresh:
                keep_indices.append(idx)
                continue
            if not self.low_conf_gate_enabled:
                continue
            if not self._allows_low_conf_rescue_class(cls_int):
                continue
            if conf_f < self.low_conf_candidate_min_conf:
                continue
            if area < self.low_conf_min_area_px:
                continue
            if not self._is_temporally_stable(cls_int, center_x, center_y):
                continue
            keep_indices.append(idx)
            rescued_low_conf += 1

        self._push_detection_history(frame_detections)
        if (
            self.low_conf_log_interval > 0
            and self.frame_count % self.low_conf_log_interval == 0
            and rescued_low_conf > 0
        ):
            self.get_logger().info(
                f'Low-conf gate rescued {rescued_low_conf} detections in frame {self.frame_count}'
            )

        if not keep_indices:
            return None
        keep_arr = np.asarray(keep_indices, dtype=np.int64)
        return (xyxy[keep_arr], confs[keep_arr], clses[keep_arr])

    def _should_use_hsv(self) -> bool:
        if not self.enable_hsv_check:
            return False
        if self.hsv_override_label or self.hsv_override_cone_color:
            return True
        return self.hsv_check_every_n <= 1 or self.frame_count % self.hsv_check_every_n == 0

    def _clip_bbox(self, bbox, width: int, height: int):
        x1, y1, x2, y2 = bbox.astype(int)
        if x2 < x1:
            x1, x2 = x2, x1
        if y2 < y1:
            y1, y2 = y2, y1
        x1 = max(0, min(int(x1), width - 1))
        x2 = max(0, min(int(x2), width - 1))
        y1 = max(0, min(int(y1), height - 1))
        y2 = max(0, min(int(y2), height - 1))
        return x1, y1, x2, y2

    def _get_roi_bounds(self, width: int, height: int):
        if not self.roi_crop_enabled or width <= 0 or height <= 0:
            return 0, 0, width, height

        x1 = int(round(self.roi_x_min_ratio * width))
        x2 = int(round(self.roi_x_max_ratio * width))
        y1 = int(round(self.roi_y_min_ratio * height))
        y2 = int(round(self.roi_y_max_ratio * height))

        x1 = max(0, min(x1, width - 1))
        y1 = max(0, min(y1, height - 1))
        x2 = max(x1 + 1, min(x2, width))
        y2 = max(y1 + 1, min(y2, height))
        return x1, y1, x2, y2

    def _crop_inference_roi(self, image):
        height, width = image.shape[:2]
        x1, y1, x2, y2 = self._get_roi_bounds(width, height)
        if x1 == 0 and y1 == 0 and x2 == width and y2 == height:
            return image, (x1, y1, x2, y2)
        roi_image = image[y1:y2, x1:x2]
        if roi_image.size == 0:
            return image, (0, 0, width, height)
        return roi_image, (x1, y1, x2, y2)

    def _remap_extracted_to_full_image(self, extracted, roi_bounds):
        if extracted is None:
            return None
        roi_x1, roi_y1, _, _ = roi_bounds
        if roi_x1 == 0 and roi_y1 == 0:
            return extracted
        xyxy, confs, clses = extracted
        remapped_xyxy = xyxy.copy()
        remapped_xyxy[:, [0, 2]] += roi_x1
        remapped_xyxy[:, [1, 3]] += roi_y1
        return (remapped_xyxy, confs, clses)

    def _draw_roi_overlay(self, image):
        if not self.roi_crop_enabled:
            return image
        height, width = image.shape[:2]
        x1, y1, x2, y2 = self._get_roi_bounds(width, height)
        if x1 == 0 and y1 == 0 and x2 == width and y2 == height:
            return image
        cv2.rectangle(image, (x1, y1), (x2 - 1, y2 - 1), (255, 255, 0), 2)
        cv2.putText(
            image,
            'ROI',
            (x1 + 4, max(20, y1 + 20)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 0),
            2,
        )
        return image


    def image_only_callback(self, image_msg):
        """仅图像模式的检测"""
        callback_start = time.time()
        try:
            if not self._should_process():
                return
            if self.freeze_on_first_detection and self.preview_frozen:
                return
            cv_image = self.bridge.imgmsg_to_cv2(image_msg, 'bgr8')
            self.frame_count += 1
            infer_image, roi_bounds = self._crop_inference_roi(cv_image)
            results = self.model(
                infer_image,
                conf=self.infer_conf_thresh,
                imgsz=self.inference_imgsz,
                verbose=False,
            )
            extracted = self._extract_boxes(results)
            extracted = self._remap_extracted_to_full_image(extracted, roi_bounds)
            extracted = self._apply_low_conf_gate(extracted)
            detected_count = 0 if extracted is None else int(extracted[0].shape[0])
            self._maybe_log_detected(detected_count)
            do_hsv = self._should_use_hsv()
            cone_array = self._build_cone_array(image_msg.header, cv_image, extracted, do_hsv)
            debug_msg = None
            
            if self._wants_debug_image():
                debug_image = self.draw_detections(cv_image, extracted, do_hsv)
                debug_image = self._draw_roi_overlay(debug_image)
                debug_msg = self.bridge.cv2_to_imgmsg(debug_image, 'bgr8')
                debug_msg.header = image_msg.header
                self.debug_image_pub.publish(debug_msg)
            self.cone_pub.publish(cone_array)
            if self.freeze_on_first_detection and detected_count > 0:
                self.preview_frozen = True
                self.get_logger().info(
                    f'Preview frozen after frame {self.frame_count} with {detected_count} detections'
                )
            elapsed_ms = (time.time() - callback_start) * 1000.0
            self._record_pipeline_latency(elapsed_ms, mode='raw')
        except Exception as e:
            self.get_logger().error(f'Error in image-only callback: {e}')

    def compressed_image_callback(self, image_msg: CompressedImage):
        """压缩图像模式的检测（用于 /image_raw/compressed）"""
        callback_start = time.time()
        try:
            if not self._should_process():
                return
            if self.freeze_on_first_detection and self.preview_frozen:
                return
            cv_image = self._decode_compressed(image_msg)
            self.frame_count += 1
            infer_image, roi_bounds = self._crop_inference_roi(cv_image)
            results = self.model(
                infer_image,
                conf=self.infer_conf_thresh,
                imgsz=self.inference_imgsz,
                verbose=False,
            )
            extracted = self._extract_boxes(results)
            extracted = self._remap_extracted_to_full_image(extracted, roi_bounds)
            extracted = self._apply_low_conf_gate(extracted)
            detected_count = 0 if extracted is None else int(extracted[0].shape[0])
            self._maybe_log_detected(detected_count)
            do_hsv = self._should_use_hsv()
            cone_array = self._build_cone_array(image_msg.header, cv_image, extracted, do_hsv)
            debug_msg = None

            if self._wants_debug_image():
                debug_image = self.draw_detections(cv_image, extracted, do_hsv)
                debug_image = self._draw_roi_overlay(debug_image)
                debug_msg = self.bridge.cv2_to_imgmsg(debug_image, 'bgr8')
                debug_msg.header = image_msg.header
                self.debug_image_pub.publish(debug_msg)
            self.cone_pub.publish(cone_array)
            if self.freeze_on_first_detection and detected_count > 0:
                self.preview_frozen = True
                self.get_logger().info(
                    f'Preview frozen after frame {self.frame_count} with {detected_count} detections'
                )
            elapsed_ms = (time.time() - callback_start) * 1000.0
            self._record_pipeline_latency(elapsed_ms, mode='compressed')
        except Exception as e:
            self.get_logger().error(f'Error in compressed-image callback: {e}')


    def draw_detections(self, image, extracted, do_hsv):
        """绘制2D检测结果"""
        if extracted is None:
            return image
        xyxy, confs, clses = extracted
        if xyxy.shape[0] == 0:
            return image

        h_img, w_img = image.shape[:2]
        for bbox, conf, cls_id in zip(xyxy, confs, clses, strict=False):
            cls_name = self._get_class_name(int(cls_id))
            x1, y1, x2, y2 = self._clip_bbox(bbox, w_img, h_img)
            if x2 <= x1 or y2 <= y1:
                continue
            details = self._resolve_detection_details(
                image, bbox, cls_name, do_hsv, w_img, h_img, update_hsv_stats=False
            )
            hsv_color = details['hsv_color']
            hsv_match = details['hsv_match']
            display_name = details['display_name']
            publish_name = details['publish_name']

            box_color = (0, 255, 0)
            if self.enable_hsv_check and self.hsv_draw_mismatch and hsv_match is False:
                box_color = (0, 0, 255)

            label = f'show:{display_name} pub:{publish_name} {float(conf):.2f}'
            if hsv_color is not None:
                label += f' hsv:{hsv_color}'

            cv2.rectangle(image, (x1, y1), (x2, y2), box_color, 2)
            cv2.putText(image, label,
                        (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, box_color, 2)

        return image

    def _expected_color(self, cls_name):
        if not cls_name:
            return None
        name = cls_name.lower()
        if 'yellow' in name:
            return 'yellow'
        if 'red' in name or 'orange' in name:
            return 'red'
        if 'blue' in name:
            return 'blue'
        return None

    def _classify_hsv_color(self, image, x1: int, y1: int, x2: int, y2: int):
        x2_excl = min(x2 + 1, image.shape[1])
        y2_excl = min(y2 + 1, image.shape[0])
        roi = image[y1:y2_excl, x1:x2_excl]
        if roi.size == 0:
            return None

        roi_h, roi_w = roi.shape[:2]
        crop_x1 = max(0, int(roi_w * 0.2))
        crop_x2 = min(roi_w, max(crop_x1 + 1, int(roi_w * 0.8)))
        crop_y1 = max(0, int(roi_h * 0.15))
        crop_y2 = min(roi_h, max(crop_y1 + 1, int(roi_h * 0.95)))
        focus_roi = roi[crop_y1:crop_y2, crop_x1:crop_x2]
        if focus_roi.size == 0:
            focus_roi = roi

        hsv = cv2.cvtColor(focus_roi, cv2.COLOR_BGR2HSV)
        h = hsv[:, :, 0]
        s = hsv[:, :, 1]
        v = hsv[:, :, 2]

        mask = (s >= self.hsv_s_min) & (v >= self.hsv_v_min)
        valid_pixels = int(np.count_nonzero(mask))
        if valid_pixels == 0:
            return None

        red_count = int(np.count_nonzero(mask & self._is_red_h(h)))
        yellow_count = int(np.count_nonzero(mask & self._is_yellow_h(h)))
        blue_count = int(np.count_nonzero(mask & self._is_blue_h(h)))
        counts = {'red': red_count, 'yellow': yellow_count, 'blue': blue_count}
        best_color = max(counts, key=counts.get)
        best_count = counts[best_color]
        if best_count < 5:
            return None
        if best_count / max(valid_pixels, 1) < 0.2:
            return None
        return best_color

    def _resolve_class_name(self, cls_name, hsv_color):
        if hsv_color is None:
            return cls_name
        if hsv_color == 'red':
            return 'RED'
        if hsv_color == 'blue':
            return 'BLUE'
        if hsv_color == 'yellow':
            name = '' if cls_name is None else str(cls_name).lower()
            if 'small' in name:
                return 'YELLOW_SMALL'
            return 'YELLOW_BIG'
        return cls_name

    def _is_red_h(self, h):
        return ((self.hsv_red_h1_low <= h) & (h <= self.hsv_red_h1_high)) | ((self.hsv_red_h2_low <= h) & (h <= self.hsv_red_h2_high))

    def _is_yellow_h(self, h):
        return (self.hsv_yellow_low <= h) & (h <= self.hsv_yellow_high)

    def _is_blue_h(self, h):
        return (self.hsv_blue_low <= h) & (h <= self.hsv_blue_high)

    def _update_hsv_stats(self, cls_name, match):
        self.hsv_total += 1
        if match:
            self.hsv_match += 1

        if cls_name not in self.hsv_by_class:
            self.hsv_by_class[cls_name] = {'total': 0, 'match': 0}
        self.hsv_by_class[cls_name]['total'] += 1
        if match:
            self.hsv_by_class[cls_name]['match'] += 1

        if self.hsv_log_interval > 0 and self.hsv_total % self.hsv_log_interval == 0:
            overall_acc = 100.0 * self.hsv_match / self.hsv_total
            detail = []
            for name, stat in self.hsv_by_class.items():
                if stat['total'] == 0:
                    continue
                acc = 100.0 * stat['match'] / stat['total']
                detail.append(f'{name}:{acc:.1f}%')
            detail_str = ', '.join(detail)
            self.get_logger().info(
                f'HSV color check acc: {overall_acc:.1f}% ({detail_str})'
            )

    def _map_color(self, cls_name):
        if not cls_name:
            return Cone.UNKNOWN
        if cls_name in self.class_color_map:
            return self.class_color_map[cls_name]
        upper_name = cls_name.upper()
        if upper_name in self.class_color_map:
            return self.class_color_map[upper_name]
        lower_name = cls_name.lower()
        if lower_name in self.class_color_map:
            return self.class_color_map[lower_name]
        return Cone.UNKNOWN

    def _get_class_name(self, cls_id):
        if isinstance(self.model.names, dict):
            return self.model.names.get(cls_id, str(cls_id))
        if isinstance(self.model.names, list) and 0 <= cls_id < len(self.model.names):
            return self.model.names[cls_id]
        return str(cls_id)

    def _normalize_low_conf_class_name(self, name):
        normalized = str(name).strip().upper()
        if not normalized:
            return None
        alias_map = {
            'BLUE_CONE': 'BLUE',
            'RED_CONE': 'RED',
            'BIG_RED_CONE': 'RED',
            'RED_BIG_CONE': 'RED',
            'BIG_YELLOW_CONE': 'YELLOW_BIG',
            'YELLOW_BIG_CONE': 'YELLOW_BIG',
            'YELLOW_BIG': 'YELLOW_BIG',
            'ORANGE_BIG': 'YELLOW_BIG',
            'SMALL_YELLOW_CONE': 'YELLOW_SMALL',
            'YELLOW_SMALL_CONE': 'YELLOW_SMALL',
            'YELLOW_SMALL': 'YELLOW_SMALL',
            'ORANGE_SMALL': 'YELLOW_SMALL',
        }
        return alias_map.get(normalized, normalized)

    def _resolve_low_conf_rescue_class_ids(self, raw_names):
        if not raw_names:
            return None
        available = {}
        if isinstance(self.model.names, dict):
            model_items = self.model.names.items()
        else:
            model_items = enumerate(self.model.names)
        for cls_id, cls_name in model_items:
            normalized = self._normalize_low_conf_class_name(cls_name)
            if normalized:
                available[normalized] = int(cls_id)

        resolved = set()
        unresolved = []
        for raw_name in raw_names:
            normalized = self._normalize_low_conf_class_name(raw_name)
            if normalized in available:
                resolved.add(available[normalized])
            else:
                unresolved.append(raw_name)
        if unresolved:
            self.get_logger().warn(
                "Ignoring unknown low-conf rescue classes: " + ", ".join(unresolved)
            )
        return resolved

    def _allows_low_conf_rescue_class(self, cls_id: int) -> bool:
        if self.low_conf_rescue_class_ids is None:
            return True
        return int(cls_id) in self.low_conf_rescue_class_ids

    def _resolve_detection_details(self, image, bbox, cls_name, do_hsv, img_w: int, img_h: int, update_hsv_stats: bool):
        hsv_color = None
        hsv_match = None
        resolved_name = cls_name
        if do_hsv:
            bx1, by1, bx2, by2 = self._clip_bbox(bbox, img_w, img_h)
            hsv_color = self._classify_hsv_color(image, bx1, by1, bx2, by2)
            expected_color = self._expected_color(cls_name)
            if expected_color is not None and hsv_color is not None:
                hsv_match = (hsv_color == expected_color)
                if update_hsv_stats:
                    self._update_hsv_stats(cls_name, hsv_match)
            resolved_name = self._resolve_class_name(cls_name, hsv_color)

        display_name = resolved_name if self.hsv_override_label else cls_name
        publish_name = resolved_name if self.hsv_override_cone_color else cls_name
        return {
            'hsv_color': hsv_color,
            'hsv_match': hsv_match,
            'display_name': display_name,
            'publish_name': publish_name,
        }

    def _build_cone_array(self, header, image, extracted, do_hsv):
        cone_array = ConeArray()
        cone_array.header = header
        if extracted is None:
            return cone_array

        xyxy, confs, clses = extracted
        if xyxy.shape[0] == 0:
            return cone_array

        img_h, img_w = image.shape[:2]
        for bbox, conf, cls_id in zip(xyxy, confs, clses, strict=False):
            x1, y1, x2, y2 = bbox.astype(float)
            width = max(0.0, x2 - x1)
            height = max(0.0, y2 - y1)
            center_x = x1 + width / 2.0
            center_y = y1 + height / 2.0
            cls_name = self._get_class_name(int(cls_id))
            details = self._resolve_detection_details(
                image, bbox, cls_name, do_hsv, img_w, img_h, update_hsv_stats=True
            )
            publish_name = details['publish_name']

            cone = Cone()
            cone.center.x = float(center_x)
            cone.center.y = float(center_y)
            cone.center.z = 0.0
            cone.size.x = float(width)
            cone.size.y = float(height)
            cone.size.z = 0.0
            cone.confidence = float(conf)
            cone.color = self._map_color(publish_name)
            cone_array.cones.append(cone)

        return cone_array


def main(args=None):
    rclpy.init(args=args)
    node = None
    try:
        node = YOLOConeDetector()
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
