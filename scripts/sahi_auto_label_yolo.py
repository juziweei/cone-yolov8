#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO
from sahi.predict import get_sliced_prediction
from sahi import AutoDetectionModel

from dataset_utils import CANONICAL_CLASS_NAMES

ROOT = Path(__file__).resolve().parents[1]
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def assign_split(stem: str, val_ratio: float, seed: int) -> str:
    key = f"{stem}_{seed}".encode("utf-8")
    value = int(hashlib.md5(key).hexdigest()[:8], 16) / 0xFFFFFFFF
    return "val" if value < val_ratio else "train"


def bbox_to_yolo_line(cls_id: int, x1: float, y1: float, x2: float, y2: float, w: int, h: int) -> str | None:
    x1 = max(0.0, min(float(x1), w - 1))
    y1 = max(0.0, min(float(y1), h - 1))
    x2 = max(0.0, min(float(x2), w - 1))
    y2 = max(0.0, min(float(y2), h - 1))
    bw = max(0.0, x2 - x1)
    bh = max(0.0, y2 - y1)
    if bw <= 1.0 or bh <= 1.0:
        return None
    cx = (x1 + x2) / 2.0 / w
    cy = (y1 + y2) / 2.0 / h
    bw_n = bw / w
    bh_n = bh / h
    return f"{cls_id} {cx:.6f} {cy:.6f} {bw_n:.6f} {bh_n:.6f}"


def draw_boxes(image_bgr: np.ndarray, boxes: list[tuple[np.ndarray, int, float]]) -> np.ndarray:
    out = image_bgr.copy()
    for box, cls_id, score in boxes:
        x1, y1, x2, y2 = box.astype(int).tolist()
        label = f"{CANONICAL_CLASS_NAMES[cls_id]} {score:.2f}"
        cv2.rectangle(out, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(out, label, (x1, max(0, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Auto-label images to YOLO format with SAHI sliced inference on an Ultralytics YOLO model.")
    parser.add_argument("--images", required=True, help="Image file or directory")
    parser.add_argument("--out-root", required=True, help="Output dataset root")
    parser.add_argument("--model-path", required=True, help="Ultralytics YOLO .pt path")
    parser.add_argument("--conf", type=float, default=0.15)
    parser.add_argument("--val-ratio", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--slice-height", type=int, default=640)
    parser.add_argument("--slice-width", type=int, default=640)
    parser.add_argument("--overlap-height-ratio", type=float, default=0.2)
    parser.add_argument("--overlap-width-ratio", type=float, default=0.2)
    parser.add_argument("--postprocess-match-threshold", type=float, default=0.5)
    parser.add_argument("--min-box-area", type=float, default=9.0)
    parser.add_argument("--save-vis", action="store_true")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    image_root = Path(args.images)
    out_root = Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)

    if image_root.is_file():
        image_paths = [image_root]
    else:
        image_paths = sorted([p for p in image_root.rglob("*") if p.suffix.lower() in IMG_EXTS])
    if not image_paths:
        raise SystemExit(f"No images found under {image_root}")

    for split in ("train", "val"):
        (out_root / "images" / split).mkdir(parents=True, exist_ok=True)
        (out_root / "labels" / split).mkdir(parents=True, exist_ok=True)
    if args.save_vis:
        (out_root / "vis").mkdir(parents=True, exist_ok=True)

    _ = YOLO(args.model_path)
    detection_model = AutoDetectionModel.from_pretrained(
        model_type="ultralytics",
        model_path=args.model_path,
        confidence_threshold=args.conf,
        device=args.device,
    )

    saved = 0
    total_boxes = 0
    for idx, image_path in enumerate(image_paths, start=1):
        image_bgr = cv2.imread(str(image_path))
        if image_bgr is None:
            continue
        h, w = image_bgr.shape[:2]
        result = get_sliced_prediction(
            str(image_path),
            detection_model,
            slice_height=args.slice_height,
            slice_width=args.slice_width,
            overlap_height_ratio=args.overlap_height_ratio,
            overlap_width_ratio=args.overlap_width_ratio,
            postprocess_match_threshold=args.postprocess_match_threshold,
            verbose=0,
        )

        lines: list[str] = []
        vis_boxes: list[tuple[np.ndarray, int, float]] = []
        for obj in result.object_prediction_list:
            bbox = obj.bbox
            score = float(obj.score.value)
            cls_id = int(obj.category.id)
            if not (0 <= cls_id < len(CANONICAL_CLASS_NAMES)):
                continue
            x1, y1, x2, y2 = bbox.minx, bbox.miny, bbox.maxx, bbox.maxy
            area = max(0.0, x2 - x1) * max(0.0, y2 - y1)
            if area < args.min_box_area:
                continue
            line = bbox_to_yolo_line(cls_id, x1, y1, x2, y2, w, h)
            if line is None:
                continue
            lines.append(line)
            total_boxes += 1
            vis_boxes.append((np.asarray([x1, y1, x2, y2], dtype=np.float32), cls_id, score))

        split = assign_split(image_path.stem, args.val_ratio, args.seed)
        img_dst = out_root / "images" / split / image_path.name
        lbl_dst = out_root / "labels" / split / f"{image_path.stem}.txt"
        cv2.imwrite(str(img_dst), image_bgr)
        lbl_dst.write_text("\n".join(lines) + ("\n" if lines else ""))
        if args.save_vis and vis_boxes:
            vis = draw_boxes(image_bgr, vis_boxes)
            cv2.imwrite(str(out_root / "vis" / image_path.name), vis)
        saved += 1
        if idx % 20 == 0:
            print(f"[sahi_auto_label] processed={idx} saved={saved} boxes={total_boxes}")

    cone_yaml = out_root / "cone.yaml"
    cone_yaml.write_text(
        "\n".join([
            f"path: {out_root}",
            "train: images/train",
            "val: images/val",
            "",
            f"nc: {len(CANONICAL_CLASS_NAMES)}",
            "names:",
            *[f"  {i}: {name}" for i, name in enumerate(CANONICAL_CLASS_NAMES)],
            "",
        ])
    )
    print(f"[sahi_auto_label] done saved={saved} total_boxes={total_boxes}")
    print(f"[sahi_auto_label] dataset={out_root}")
    print(f"[sahi_auto_label] yaml={cone_yaml}")


if __name__ == "__main__":
    main()
