#!/usr/bin/env python3
import argparse
import csv
import os
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import rclpy
from cv_bridge import CvBridge
from rclpy.node import Node
from sensor_msgs.msg import Image

from cone_interfaces.msg import ConeArray


COLOR_NAME = {
    0: "BLUE",
    1: "RED",
    2: "YELLOW_BIG",
    3: "YELLOW_SMALL",
}

TAG_WEIGHT = {
    "red_small_far_maybe_yellow_small": 5.0,
    "yellow_small_low_conf": 4.0,
    "low_sat_or_dark": 2.0,
    "red_low_conf": 3.0,
}


def clamp(v: int, lo: int, hi: int) -> int:
    return max(lo, min(hi, v))


class HardcaseExtractor(Node):
    def __init__(self, out_dir: Path, source: str, duration_s: int):
        super().__init__("red_yellow_hardcase_extractor")
        self.out_dir = out_dir
        self.source = source
        self.duration_s = duration_s
        self.bridge = CvBridge()
        self.latest_img: np.ndarray | None = None
        self.latest_stamp: tuple[int, int] | None = None
        self.saved_frames: set[str] = set()
        self.rows: list[dict[str, Any]] = []
        self.image_dir = self.out_dir / "images"
        self.image_dir.mkdir(parents=True, exist_ok=True)

        self.create_subscription(Image, "/yolo/debug_image", self.on_image, 10)
        self.create_subscription(ConeArray, "/yolo/cones", self.on_cones, 10)
        self.get_logger().info(
            f"Extractor started: source={source}, duration={duration_s}s, out={out_dir}"
        )

    def on_image(self, msg: Image):
        try:
            img = self.bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
        except Exception:
            return
        self.latest_img = img
        self.latest_stamp = (int(msg.header.stamp.sec), int(msg.header.stamp.nanosec))

    def _risk_tags(
        self,
        color: int,
        conf: float,
        area: float,
        cx: float,
        cy: float,
        s_mean: float,
        v_mean: float,
    ) -> list[str]:
        tags: list[str] = []
        if color == 1 and area < 450.0 and cy < 430.0:
            tags.append("red_small_far_maybe_yellow_small")
        if color == 3 and conf < 0.72:
            tags.append("yellow_small_low_conf")
        if color == 1 and conf < 0.62:
            tags.append("red_low_conf")
        if s_mean < 55.0 or v_mean < 70.0:
            tags.append("low_sat_or_dark")
        return tags

    def on_cones(self, msg: ConeArray):
        if self.latest_img is None or self.latest_stamp is None:
            return
        h, w = self.latest_img.shape[:2]
        sec = int(msg.header.stamp.sec)
        nsec = int(msg.header.stamp.nanosec)
        frame_id = f"{self.source}_{sec}_{nsec}"
        frame_rows: list[dict[str, Any]] = []
        frame_has_risk = False

        for cone in msg.cones:
            cx = float(cone.center.x)
            cy = float(cone.center.y)
            bw = float(cone.size.x)
            bh = float(cone.size.y)
            conf = float(cone.confidence)
            color = int(cone.color)
            area = max(0.0, bw * bh)

            x1 = clamp(int(round(cx - bw / 2.0)), 0, w - 1)
            y1 = clamp(int(round(cy - bh / 2.0)), 0, h - 1)
            x2 = clamp(int(round(cx + bw / 2.0)), 0, w - 1)
            y2 = clamp(int(round(cy + bh / 2.0)), 0, h - 1)
            if x2 <= x1 or y2 <= y1:
                continue

            roi = self.latest_img[y1 : y2 + 1, x1 : x2 + 1]
            if roi.size == 0:
                continue
            hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
            s_mean = float(hsv[:, :, 1].mean())
            v_mean = float(hsv[:, :, 2].mean())

            tags = self._risk_tags(color, conf, area, cx, cy, s_mean, v_mean)
            if not tags:
                continue
            frame_has_risk = True

            base = float(sum(TAG_WEIGHT.get(t, 1.0) for t in tags))
            score = base + max(0.0, 0.80 - conf) * 2.0
            frame_rows.append(
                {
                    "source": self.source,
                    "timestamp_sec": sec,
                    "timestamp_nsec": nsec,
                    "image_relpath": f"images/{frame_id}.jpg",
                    "predicted_class": COLOR_NAME.get(color, str(color)),
                    "risk_tag": "|".join(tags),
                    "confidence": f"{conf:.6f}",
                    "area": f"{area:.3f}",
                    "cx": f"{cx:.2f}",
                    "cy": f"{cy:.2f}",
                    "w": f"{bw:.2f}",
                    "h": f"{bh:.2f}",
                    "s_mean": f"{s_mean:.2f}",
                    "v_mean": f"{v_mean:.2f}",
                    "score": f"{score:.4f}",
                }
            )

        if not frame_has_risk:
            return

        # Save image once per frame (with quick overlay for risky cones)
        if frame_id not in self.saved_frames:
            canvas = self.latest_img.copy()
            for r in frame_rows:
                cx = float(r["cx"])
                cy = float(r["cy"])
                bw = float(r["w"])
                bh = float(r["h"])
                x1 = clamp(int(round(cx - bw / 2.0)), 0, w - 1)
                y1 = clamp(int(round(cy - bh / 2.0)), 0, h - 1)
                x2 = clamp(int(round(cx + bw / 2.0)), 0, w - 1)
                y2 = clamp(int(round(cy + bh / 2.0)), 0, h - 1)
                cv2.rectangle(canvas, (x1, y1), (x2, y2), (0, 0, 255), 2)
                text = f"{r['predicted_class']} {float(r['confidence']):.2f} {r['risk_tag']}"
                cv2.putText(
                    canvas,
                    text,
                    (x1, max(0, y1 - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.45,
                    (0, 0, 255),
                    1,
                )
            cv2.imwrite(str(self.image_dir / f"{frame_id}.jpg"), canvas)
            self.saved_frames.add(frame_id)

        self.rows.extend(frame_rows)

    def write_outputs(self):
        index_path = self.out_dir / f"index_{self.source}.csv"
        fields = [
            "source",
            "timestamp_sec",
            "timestamp_nsec",
            "image_relpath",
            "predicted_class",
            "risk_tag",
            "confidence",
            "area",
            "cx",
            "cy",
            "w",
            "h",
            "s_mean",
            "v_mean",
            "score",
        ]
        with index_path.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            for row in self.rows:
                w.writerow(row)
        self.get_logger().info(f"wrote {index_path} rows={len(self.rows)}")


def parse_args():
    p = argparse.ArgumentParser(description="Extract red/yellow hard cases from /yolo streams")
    p.add_argument("--out-dir", required=True, help="Output root directory")
    p.add_argument("--source", required=True, help="Source tag, e.g. forensics/current")
    p.add_argument("--duration", type=int, default=60, help="Capture duration in seconds")
    return p.parse_args()


def main():
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    rclpy.init()
    node = HardcaseExtractor(out_dir=out_dir, source=args.source, duration_s=args.duration)
    t0 = time.monotonic()
    try:
        while rclpy.ok():
            if (time.monotonic() - t0) >= float(args.duration):
                node.get_logger().info("Duration reached, stopping extractor loop.")
                break
            rclpy.spin_once(node, timeout_sec=0.2)
    finally:
        node.write_outputs()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
