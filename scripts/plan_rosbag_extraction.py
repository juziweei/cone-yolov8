#!/usr/bin/env python3
from __future__ import annotations

import argparse
import re
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Summarize rosbag image topics and print extract-only commands for Roboflow labeling candidates."
    )
    p.add_argument("--bag-dir", default=str(ROOT / "rosbag"), help="Directory containing rosbag folders")
    p.add_argument("--every-n", type=int, default=6)
    p.add_argument("--max-frames", type=int, default=1500)
    p.add_argument("--dataset-name", default="cone_raw_manual_candidate")
    p.add_argument(
        "--prefer-compressed",
        action="store_true",
        help="Prefer compressed image topics. Default prefers raw Image topics because cone color is part of the label.",
    )
    return p.parse_args()


def _duration_sec(info: dict) -> float:
    ns = (((info or {}).get("duration") or {}).get("nanoseconds")) or 0
    return float(ns) / 1e9


def _topic_rows(info: dict) -> list[dict]:
    return ((info or {}).get("topics_with_message_count") or [])


def _topic_name(row: dict) -> str:
    return (((row or {}).get("topic_metadata") or {}).get("name")) or ""


def _topic_type(row: dict) -> str:
    return (((row or {}).get("topic_metadata") or {}).get("type")) or ""


def _topic_count(row: dict) -> int:
    return int((row or {}).get("message_count") or 0)


def image_topics(info: dict) -> list[tuple[str, str, int]]:
    out: list[tuple[str, str, int]] = []
    for row in _topic_rows(info):
        name = _topic_name(row)
        typ = _topic_type(row)
        count = _topic_count(row)
        if typ in {"sensor_msgs/msg/Image", "sensor_msgs/msg/CompressedImage"}:
            out.append((name, typ, count))
    out.sort(key=lambda item: (0 if "compressed" in item[0] else 1, -item[2], item[0]))
    return out


def choose_topic(topics: list[tuple[str, str, int]], *, prefer_compressed: bool = False) -> tuple[str, str, int] | None:
    if not topics:
        return None
    if prefer_compressed:
        for item in topics:
            name, typ, count = item
            if name.endswith("/image_compressed") and typ == "sensor_msgs/msg/CompressedImage" and count > 0:
                return item
    for item in topics:
        name, typ, count = item
        if name.endswith("/image_raw") and typ == "sensor_msgs/msg/Image" and count > 0:
            return item
    for item in topics:
        name, typ, count = item
        if name.endswith("/image_compressed") and typ == "sensor_msgs/msg/CompressedImage" and count > 0:
            return item
    return topics[0]


def command_for_bag(bag_path: Path, topic: str, args: argparse.Namespace) -> str:
    return (
        "python3 scripts/bag_to_yolo.py "
        f"--bag-path {bag_path} "
        f"--dataset-name {args.dataset_name} "
        f"--image-topic {topic} "
        "--extract-only "
        f"--every-n {args.every_n} "
        f"--max-frames {args.max_frames} "
        "--log-every 100"
    )


def main() -> None:
    args = parse_args()
    bag_dir = Path(args.bag_dir)
    metadata_paths = sorted(bag_dir.glob("*/metadata.yaml"))
    if not metadata_paths:
        raise SystemExit(f"No rosbag metadata found under: {bag_dir}")

    rows = []
    for meta_path in metadata_paths:
        data = yaml.safe_load(meta_path.read_text(encoding="utf-8")) or {}
        info = data.get("rosbag2_bagfile_information") or {}
        topics = image_topics(info)
        chosen = choose_topic(topics, prefer_compressed=args.prefer_compressed)
        duration = _duration_sec(info)
        rows.append((meta_path.parent, duration, topics, chosen))

    print("# Rosbag Extraction Plan")
    print("")
    print(
        "Note: default topic choice prefers raw image topics because BLUE/RED/YELLOW labels need color. "
        "Compressed topics must be checked before use; in the current bags `/camera1/image_compressed` can be `mono8`."
    )
    print("")
    print("| bag | duration_s | recommended_topic | topic_type | messages | approx_saved_every_n |")
    print("| --- | ---: | --- | --- | ---: | ---: |")
    for bag_path, duration, _, chosen in rows:
        if chosen is None:
            print(f"| {bag_path.name} | {duration:.1f} | N/A | N/A | 0 | 0 |")
            continue
        topic, typ, count = chosen
        approx_saved = max(0, count // max(1, args.every_n))
        approx_saved = min(approx_saved, args.max_frames) if args.max_frames > 0 else approx_saved
        print(f"| {bag_path.name} | {duration:.1f} | {topic} | {typ} | {count} | {approx_saved} |")

    print("")
    print("## Recommended Extract Commands")
    print("")
    for bag_path, _, _, chosen in rows:
        if chosen is None:
            continue
        topic, _, _ = chosen
        print("```bash")
        print(command_for_bag(bag_path, topic, args))
        print("```")
        print("")

    print("## All Image Topics")
    print("")
    for bag_path, _, topics, _ in rows:
        print(f"### {bag_path.name}")
        if not topics:
            print("- no Image/CompressedImage topics found")
            continue
        for topic, typ, count in topics:
            print(f"- {topic} ({typ}), messages={count}")
        print("")


if __name__ == "__main__":
    main()
