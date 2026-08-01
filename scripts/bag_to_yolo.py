#!/usr/bin/env python3
import argparse
import hashlib
import random
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import cv2
try:
    from cv_bridge import CvBridge
except Exception:  # pragma: no cover
    CvBridge = None
from ultralytics import YOLO

from dataset_utils import class_name_to_id

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"

# ROS imports are optional for offline mode
try:
    import rclpy
    from rclpy.node import Node
    from sensor_msgs.msg import CompressedImage, Image
    from rclpy.serialization import deserialize_message
    from rosidl_runtime_py.utilities import get_message
    import rosbag2_py
except Exception:  # pragma: no cover
    rclpy = None
    Node = object
    Image = None
    CompressedImage = None
    rosbag2_py = None
    deserialize_message = None
    get_message = None


CLASS_IDS = {
    "BLUE": 0,
    "RED": 1,
    "YELLOW_BIG": 2,
    "YELLOW_SMALL": 3,
    # common aliases
    "BLUE_CONE": 0,
    "RED_CONE": 1,
    "BIG_YELLOW_CONE": 2,
    "SMALL_YELLOW_CONE": 3,
    "ORANGE_BIG": 2,
    "ORANGE_SMALL": 3,
    "BIG_RED_CONE": 1,
    "RED_BIG_CONE": 1,
}


def _apply_hsv(image, h_gain, s_gain, v_gain):
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV).astype("float32")
    h, s, v = cv2.split(hsv)
    h = (h + h_gain) % 180.0
    s = s * s_gain
    v = v * v_gain
    s = cv2.min(s, 255.0)
    v = cv2.min(v, 255.0)
    hsv = cv2.merge([h, s, v]).astype("uint8")
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)


def _timestamped_dataset_name(prefix: str) -> str:
    cleaned = "_".join(str(prefix).strip().split()) or "cone_data"
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return f"{cleaned}_{stamp}"


class BagToYoloCore:
    def __init__(self, args):
        self.args = args
        if CvBridge is None:
            raise RuntimeError("cv_bridge not available. Run inside a sourced ROS2 environment.")
        self.bridge = CvBridge()
        self.model = None if args.extract_only else YOLO(args.model_path)
        self.rng = random.Random(args.seed)

        self.out_root = Path(args.out_root)
        if self.args.extract_only:
            self.raw_image_dir = self.out_root / "images"
            self.raw_image_dir.mkdir(parents=True, exist_ok=True)
            self.img_train_dir = None
            self.img_val_dir = None
            self.lbl_train_dir = None
            self.lbl_val_dir = None
        else:
            self.img_train_dir = self.out_root / "images/train"
            self.img_val_dir = self.out_root / "images/val"
            self.lbl_train_dir = self.out_root / "labels/train"
            self.lbl_val_dir = self.out_root / "labels/val"
            for p in (self.img_train_dir, self.img_val_dir, self.lbl_train_dir, self.lbl_val_dir):
                p.mkdir(parents=True, exist_ok=True)
            self.raw_image_dir = None

        self.frame_index = 0
        self.saved_count = 0
        self.skipped_count = 0
        self.last_stamp_sec = None
        self.last_log_time = time.time()

    def _should_process(self, stamp_sec: float) -> bool:
        if self.args.every_n > 1:
            self.frame_index += 1
            if self.frame_index % self.args.every_n != 0:
                self.skipped_count += 1
                return False
        if self.args.min_interval > 0:
            if self.last_stamp_sec is not None:
                delta = stamp_sec - self.last_stamp_sec
                if delta < self.args.min_interval:
                    self.skipped_count += 1
                    return False
            self.last_stamp_sec = stamp_sec
        return True

    def _map_class_id(self, name):
        mapped = class_name_to_id(name)
        if mapped is not None:
            return mapped
        key = str(name).upper()
        return CLASS_IDS.get(key)

    def _write_label(self, label_path, w, h, boxes):
        lines = []
        for cls_id, x1, y1, x2, y2 in boxes:
            x1 = max(0.0, min(float(x1), w - 1))
            y1 = max(0.0, min(float(y1), h - 1))
            x2 = max(0.0, min(float(x2), w - 1))
            y2 = max(0.0, min(float(y2), h - 1))
            bw = max(0.0, x2 - x1)
            bh = max(0.0, y2 - y1)
            if bw <= 1 or bh <= 1:
                continue
            cx = (x1 + x2) / 2.0 / w
            cy = (y1 + y2) / 2.0 / h
            bw_n = bw / w
            bh_n = bh / h
            lines.append(f"{cls_id} {cx:.6f} {cy:.6f} {bw_n:.6f} {bh_n:.6f}")

        if lines or self.args.save_empty:
            label_path.write_text("\n".join(lines) + ("\n" if lines else ""))
            return True
        return False

    def _assign_split(self, stem: str) -> str:
        if self.args.split_mode == "random":
            return "val" if self.rng.random() < self.args.val_ratio else "train"
        key = f"{stem}_{self.args.seed}".encode("utf-8")
        h = hashlib.md5(key).hexdigest()
        value = int(h[:8], 16) / 0xFFFFFFFF
        return "val" if value < self.args.val_ratio else "train"

    def process_cv_image(self, cv_image, stamp_sec: float, stem_prefix: str = "frame"):
        if self.args.max_frames > 0 and self.saved_count >= self.args.max_frames:
            return False
        if not self._should_process(stamp_sec):
            return True

        h, w = cv_image.shape[:2]
        stem = f"{stem_prefix}_{self.saved_count:06d}"
        if self.args.extract_only:
            img_path = self.raw_image_dir / f"{stem}.{self.args.image_ext}"
            cv2.imwrite(str(img_path), cv_image)
            self.saved_count += 1
            if self.args.log_every > 0 and self.saved_count % self.args.log_every == 0:
                now = time.time()
                dt = max(1e-6, now - self.last_log_time)
                rate = self.args.log_every / dt
                self.last_log_time = now
                print(f"[bag_to_yolo] extracted={self.saved_count} (+{self.args.log_every}), {rate:.2f} fps")
            return True

        results = self.model(cv_image, conf=self.args.conf, verbose=False)

        boxes_out = []
        for box in results[0].boxes:
            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().tolist()
            cls_id_raw = int(box.cls[0])
            name = self._get_class_name(cls_id_raw)
            mapped = self._map_class_id(name)
            if mapped is None:
                continue
            boxes_out.append((mapped, x1, y1, x2, y2))

        split = self._assign_split(f"{stem_prefix}_{self.saved_count:06d}")
        img_dir = self.img_val_dir if split == "val" else self.img_train_dir
        lbl_dir = self.lbl_val_dir if split == "val" else self.lbl_train_dir

        img_path = img_dir / f"{stem}.{self.args.image_ext}"
        lbl_path = lbl_dir / f"{stem}.txt"

        if not self._write_label(lbl_path, w, h, boxes_out):
            return True

        cv2.imwrite(str(img_path), cv_image)
        if self.args.hsv_aug > 0:
            for i in range(self.args.hsv_aug):
                h_gain = self.rng.uniform(-self.args.h_gain, self.args.h_gain)
                s_gain = self.rng.uniform(1 - self.args.s_gain, 1 + self.args.s_gain)
                v_gain = self.rng.uniform(1 - self.args.v_gain, 1 + self.args.v_gain)
                aug = _apply_hsv(cv_image, h_gain, s_gain, v_gain)
                aug_stem = f"{stem}_hsv{i}"
                aug_img_path = img_dir / f"{aug_stem}.{self.args.image_ext}"
                aug_lbl_path = lbl_dir / f"{aug_stem}.txt"
                cv2.imwrite(str(aug_img_path), aug)
                self._write_label(aug_lbl_path, w, h, boxes_out)

        self.saved_count += 1
        if self.args.log_every > 0 and self.saved_count % self.args.log_every == 0:
            now = time.time()
            dt = max(1e-6, now - self.last_log_time)
            rate = self.args.log_every / dt
            self.last_log_time = now
            print(f"[bag_to_yolo] saved={self.saved_count} (+{self.args.log_every}), {rate:.2f} fps")
        return True

    def _get_class_name(self, cls_id):
        if isinstance(self.model.names, dict):
            return self.model.names.get(cls_id, str(cls_id))
        if isinstance(self.model.names, list) and 0 <= cls_id < len(self.model.names):
            return self.model.names[cls_id]
        return str(cls_id)


def _decode_ros_image_msg(msg, bridge: CvBridge):
    if CompressedImage is not None and isinstance(msg, CompressedImage):
        buf = np.frombuffer(msg.data, dtype=np.uint8)
        image = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError("cv2.imdecode returned None for CompressedImage")
        return image
    return bridge.imgmsg_to_cv2(msg, "bgr8")


class BagToYoloNode(Node):
    def __init__(self, args):
        super().__init__("bag_to_yolo")
        self.args = args
        self.core = BagToYoloCore(args)
        if CvBridge is None:
            raise RuntimeError("cv_bridge not available. Run inside a sourced ROS2 environment.")
        self.bridge = CvBridge()
        self.last_msg_wall = time.time()

        msg_cls = CompressedImage if args.use_compressed else Image
        self.create_subscription(msg_cls, args.image_topic, self._on_image, 10)
        if self.args.idle_timeout > 0:
            self.create_timer(1.0, self._check_idle)

        self.get_logger().info(f"Listening on {args.image_topic}")
        self.get_logger().info(f"Saving dataset to {self.core.out_root}")

    def _check_idle(self):
        if self.args.idle_timeout <= 0:
            return
        if time.time() - self.last_msg_wall >= self.args.idle_timeout:
            self.get_logger().info("No messages received, exiting.")
            rclpy.shutdown()

    def _on_image(self, msg):
        self.last_msg_wall = time.time()
        stamp = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        cv_image = _decode_ros_image_msg(msg, self.bridge)
        self.core.process_cv_image(cv_image, stamp, stem_prefix="frame")


def _iter_bags(bag_dir: Path):
    for p in sorted(bag_dir.iterdir()):
        if p.is_dir() and (p / "metadata.yaml").exists():
            yield p


def process_bags_offline(args):
    if rosbag2_py is None:
        raise RuntimeError("rosbag2_py not available. Run with ROS2 Python 3.10.")
    if CvBridge is None:
        raise RuntimeError("cv_bridge not available. Run inside a sourced ROS2 environment.")

    core = BagToYoloCore(args)
    bridge = CvBridge()

    if args.bag_path:
        bag_paths = [Path(args.bag_path)]
    else:
        bag_paths = list(_iter_bags(Path(args.bag_dir)))

    for bag_path in bag_paths:
        try:
            reader = rosbag2_py.SequentialReader()
            storage_options = rosbag2_py.StorageOptions(uri=str(bag_path), storage_id="sqlite3")
            converter_options = rosbag2_py.ConverterOptions(input_serialization_format="cdr", output_serialization_format="cdr")
            reader.open(storage_options, converter_options)
            topic_types = {t.name: t.type for t in reader.get_all_topics_and_types()}
            if args.image_topic not in topic_types:
                continue
            msg_type = get_message(topic_types[args.image_topic])
            stem_prefix = bag_path.name.replace(" ", "_")

            while reader.has_next():
                topic, data, t = reader.read_next()
                if topic != args.image_topic:
                    continue
                msg = deserialize_message(data, msg_type)
                cv_image = _decode_ros_image_msg(msg, bridge)
                stamp_sec = t * 1e-9
                if not core.process_cv_image(cv_image, stamp_sec, stem_prefix=stem_prefix):
                    return
        except Exception as e:
            print(f"[bag_to_yolo] skip bad bag: {bag_path} ({e})")
            continue


def parse_args():
    parser = argparse.ArgumentParser(description="Save YOLO dataset from rosbag or a live topic.")
    parser.add_argument("--image-topic", default="/camera1/image_raw", help="Image topic name")
    parser.add_argument("--use-compressed", action="store_true", help="Live mode: subscribe as sensor_msgs/CompressedImage")
    parser.add_argument("--model-path", default="", help="Path to YOLO .pt model")
    parser.add_argument("--out-root", default="", help="Exact output dataset root; overrides auto date naming")
    parser.add_argument(
        "--dataset-name",
        default="cone_data",
        help="Dataset folder prefix under data/; actual folder becomes <prefix>_YYYYMMDD_HHMMSS",
    )
    parser.add_argument("--extract-only", action="store_true", help="Only extract raw images, do not run YOLO or write labels")
    parser.add_argument("--bag-dir", default="", help="Process all bags under this directory (offline mode)")
    parser.add_argument("--bag-path", default="", help="Process one specific rosbag directory (offline mode)")
    parser.add_argument("--conf", type=float, default=0.5, help="YOLO confidence threshold")
    parser.add_argument("--val-ratio", type=float, default=0.2, help="Validation split ratio")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for split")
    parser.add_argument("--split-mode", choices=["hash", "random"], default="hash")
    parser.add_argument("--every-n", type=int, default=1, help="Process every Nth frame")
    parser.add_argument("--min-interval", type=float, default=0.0, help="Min seconds between frames")
    parser.add_argument("--max-frames", type=int, default=0, help="Stop after N saved frames (0 = unlimited)")
    parser.add_argument("--image-ext", default="jpg", choices=["jpg", "png"], help="Image file extension")
    parser.add_argument("--save-empty", action="store_true", default=True, help="Save images with empty labels")
    parser.add_argument("--no-save-empty", dest="save_empty", action="store_false")
    parser.add_argument("--hsv-aug", type=int, default=0)
    parser.add_argument("--h-gain", type=float, default=5.0)
    parser.add_argument("--s-gain", type=float, default=0.3)
    parser.add_argument("--v-gain", type=float, default=0.2)
    parser.add_argument("--idle-timeout", type=float, default=6.0)
    parser.add_argument("--log-every", type=int, default=100, help="Print progress every N saved frames (0=off)")
    return parser.parse_args()


def main():
    if any(arg in ("-h", "--help") for arg in sys.argv[1:]):
        parse_args()
        return

    args = parse_args()
    if not args.out_root:
        args.out_root = str(DATA_DIR / _timestamped_dataset_name(args.dataset_name))
    if not args.extract_only and not args.model_path:
        raise SystemExit("--model-path is required unless --extract-only is used")

    if args.bag_dir or args.bag_path:
        process_bags_offline(args)
        return

    if rclpy is None:
        raise RuntimeError("rclpy not available. Use ROS2 Python 3.10.")
    rclpy.init()
    node = BagToYoloNode(args)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
