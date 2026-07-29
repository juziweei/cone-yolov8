#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
import yaml

try:
    from cv_bridge import CvBridge
    from rclpy.serialization import deserialize_message
    from rosidl_runtime_py.utilities import get_message
    import rosbag2_py
except Exception as exc:  # pragma: no cover
    raise SystemExit(
        "ROS2 Python dependencies are required. Run after sourcing ROS, e.g. "
        "`source /opt/ros/humble/setup.bash` and workspace setup."
    ) from exc


ROOT = Path(__file__).resolve().parents[1]
IMAGE_TYPES = {"sensor_msgs/msg/Image", "sensor_msgs/msg/CompressedImage"}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Inspect rosbag image topics and verify whether frames preserve color information."
    )
    p.add_argument("--bag-dir", default=str(ROOT / "rosbag"), help="Directory containing rosbag folders")
    p.add_argument("--bag-path", default="", help="Inspect one specific bag directory")
    p.add_argument("--samples-per-topic", type=int, default=3)
    return p.parse_args()


def bag_paths(args: argparse.Namespace) -> list[Path]:
    if args.bag_path:
        return [Path(args.bag_path)]
    root = Path(args.bag_dir)
    return sorted(path.parent for path in root.glob("*/metadata.yaml"))


def metadata_image_topics(bag_path: Path) -> list[tuple[str, str, int]]:
    meta_path = bag_path / "metadata.yaml"
    data = yaml.safe_load(meta_path.read_text(encoding="utf-8")) or {}
    info = data.get("rosbag2_bagfile_information") or {}
    rows = info.get("topics_with_message_count") or []
    out: list[tuple[str, str, int]] = []
    for row in rows:
        meta = row.get("topic_metadata") or {}
        name = meta.get("name") or ""
        typ = meta.get("type") or ""
        count = int(row.get("message_count") or 0)
        if typ in IMAGE_TYPES:
            out.append((name, typ, count))
    return sorted(out)


def bgr_stats(image_bgr: np.ndarray) -> tuple[bool, float, float, float]:
    b, g, r = cv2.split(image_bgr)
    mean_abs_bg = float(np.abs(b.astype(np.int16) - g.astype(np.int16)).mean())
    mean_abs_gr = float(np.abs(g.astype(np.int16) - r.astype(np.int16)).mean())
    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
    sat_mean = float(hsv[:, :, 1].mean())
    gray_like = bool(np.array_equal(b, g) and np.array_equal(g, r))
    if mean_abs_bg < 0.6 and mean_abs_gr < 0.6:
        gray_like = True
    return gray_like, mean_abs_bg, mean_abs_gr, sat_mean


def decode_message(msg, typ: str, bridge: CvBridge) -> tuple[np.ndarray, str]:
    if typ == "sensor_msgs/msg/CompressedImage":
        buf = np.frombuffer(msg.data, dtype=np.uint8)
        image = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError("cv2.imdecode returned None")
        descriptor = getattr(msg, "format", "")
        return image, descriptor

    encoding = str(getattr(msg, "encoding", "") or "")
    passthrough = bridge.imgmsg_to_cv2(msg, "passthrough")
    descriptor = encoding
    if isinstance(passthrough, np.ndarray) and passthrough.ndim == 2:
        image = cv2.cvtColor(passthrough, cv2.COLOR_GRAY2BGR)
        return image, descriptor
    if isinstance(passthrough, np.ndarray) and passthrough.ndim == 3 and passthrough.shape[2] == 3:
        if encoding.lower() == "rgb8":
            return cv2.cvtColor(passthrough, cv2.COLOR_RGB2BGR), descriptor
        return passthrough, descriptor
    if encoding.lower() in {"yuv422_yuy2", "yuyv", "yuyv422", "yuv422"}:
        image = cv2.cvtColor(passthrough, cv2.COLOR_YUV2BGR_YUY2)
        return image, descriptor
    image = bridge.imgmsg_to_cv2(msg, "bgr8")
    return image, descriptor


def inspect_bag(bag_path: Path, topics: list[tuple[str, str, int]], samples_per_topic: int) -> list[dict[str, str]]:
    bridge = CvBridge()
    reader = rosbag2_py.SequentialReader()
    reader.open(
        rosbag2_py.StorageOptions(uri=str(bag_path), storage_id="sqlite3"),
        rosbag2_py.ConverterOptions(input_serialization_format="cdr", output_serialization_format="cdr"),
    )
    topic_types = {t.name: t.type for t in reader.get_all_topics_and_types()}
    targets = {name: {"type": typ, "count": count, "seen": 0} for name, typ, count in topics if count > 0}
    rows: list[dict[str, str]] = []

    while reader.has_next() and any(info["seen"] < samples_per_topic for info in targets.values()):
        topic, data, _ = reader.read_next()
        target = targets.get(topic)
        if target is None or target["seen"] >= samples_per_topic:
            continue
        typ = str(topic_types[topic])
        msg_type = get_message(typ)
        msg = deserialize_message(data, msg_type)
        image, descriptor = decode_message(msg, typ, bridge)
        gray_like, mean_abs_bg, mean_abs_gr, sat_mean = bgr_stats(image)
        target["seen"] += 1
        rows.append(
            {
                "bag": bag_path.name,
                "topic": topic,
                "type": typ,
                "message_count": str(target["count"]),
                "sample_index": str(target["seen"]),
                "encoding_or_format": descriptor,
                "width": str(image.shape[1]),
                "height": str(image.shape[0]),
                "grayscale_like": "yes" if gray_like else "no",
                "mean_abs_bg": f"{mean_abs_bg:.3f}",
                "mean_abs_gr": f"{mean_abs_gr:.3f}",
                "saturation_mean": f"{sat_mean:.3f}",
            }
        )
    return rows


def main() -> None:
    args = parse_args()
    rows: list[dict[str, str]] = []
    for bag_path in bag_paths(args):
        topics = metadata_image_topics(bag_path)
        if not topics:
            continue
        rows.extend(inspect_bag(bag_path, topics, max(1, args.samples_per_topic)))

    print("# Rosbag Image Topic Color Check")
    print("")
    print("| bag | topic | type | messages | sample | encoding/format | grayscale_like | mean_abs_bg | mean_abs_gr | saturation_mean |")
    print("| --- | --- | --- | ---: | ---: | --- | --- | ---: | ---: | ---: |")
    for row in rows:
        print(
            f"| {row['bag']} | {row['topic']} | {row['type']} | {row['message_count']} | "
            f"{row['sample_index']} | {row['encoding_or_format']} | {row['grayscale_like']} | "
            f"{row['mean_abs_bg']} | {row['mean_abs_gr']} | {row['saturation_mean']} |"
        )

    print("")
    print("Interpretation:")
    print("- Use a topic with `grayscale_like=no` for BLUE/RED/YELLOW manual annotation.")
    print("- Do not use grayscale-like compressed frames as the main source for color-class training.")


if __name__ == "__main__":
    main()
