#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import math
import os
import shutil
from pathlib import Path

import cv2
from ultralytics import YOLO

from dataset_utils import CANONICAL_CLASS_NAMES, normalize_class_name


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL = ROOT / "models" / "best.pt"
DEFAULT_INPUT_DIR = ROOT / "data" / "review_input" / "images"
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def parse_args():
    parser = argparse.ArgumentParser(
        description="Rank raw review images by annotation value using the current cone detector."
    )
    parser.add_argument("--input-dir", default=str(DEFAULT_INPUT_DIR), help="Directory containing raw images to rank")
    parser.add_argument("--model-path", default=str(DEFAULT_MODEL), help="YOLO .pt model used for scoring")
    parser.add_argument("--output-csv", default="", help="Optional explicit output CSV path")
    parser.add_argument(
        "--copy-top-dir",
        default="",
        help="Optional directory to copy the top ranked images into for manual review",
    )
    parser.add_argument(
        "--copy-mode",
        choices=["copy", "symlink"],
        default="copy",
        help="How to materialize images in --copy-top-dir",
    )
    parser.add_argument("--top-k", type=int, default=500, help="How many top images to copy")
    parser.add_argument("--conf", type=float, default=0.20, help="Detection confidence threshold for scoring")
    parser.add_argument("--imgsz", type=int, default=960, help="Inference image size")
    parser.add_argument("--max-images", type=int, default=0, help="Process at most N images (0 = all)")
    parser.add_argument("--log-every", type=int, default=200, help="Print progress every N images (0 = off)")
    return parser.parse_args()


def iter_images(input_dir: Path):
    for path in sorted(input_dir.iterdir()):
        if path.is_file() and path.suffix.lower() in IMG_EXTS:
            yield path


def class_name(cls_id: int, names) -> str:
    if isinstance(names, dict):
        raw = names.get(cls_id, str(cls_id))
    elif isinstance(names, list) and 0 <= cls_id < len(names):
        raw = names[cls_id]
    else:
        raw = str(cls_id)
    normalized = normalize_class_name(raw)
    return normalized if normalized is not None else str(raw).upper()


def clamp01(value: float) -> float:
    return max(0.0, min(1.0, value))


def score_detection(det: dict[str, float | str]) -> tuple[float, list[str]]:
    cls_name = str(det["class_name"])
    conf = float(det["confidence"])
    width_n = float(det["width_n"])
    height_n = float(det["height_n"])
    center_y_n = float(det["center_y_n"])
    area_n = width_n * height_n

    score = 0.0
    reasons: list[str] = []

    # Mid/near distance: reward boxes that are large enough to matter for planning.
    if center_y_n >= 0.42:
        score += 1.6
        reasons.append("mid_near")
    elif center_y_n >= 0.32:
        score += 0.9
        reasons.append("mid_distance")

    if 0.0012 <= area_n <= 0.04:
        score += 1.2
        reasons.append("planning_scale")
    elif area_n < 0.0012:
        score -= 0.8
        reasons.append("too_far")

    if cls_name == "BLUE":
        score += 2.4
        reasons.append("blue")
    elif cls_name in {"RED", "YELLOW_BIG"}:
        score += 0.8
        reasons.append("mix_prone")

    # Borderline confidence frames are usually better review targets than trivially easy ones.
    if conf < 0.45:
        score += 1.2
        reasons.append("low_conf")
    elif conf < 0.65:
        score += 0.6
        reasons.append("mid_conf")
    elif conf > 0.92:
        score -= 0.15

    return score, reasons


def summarize_frame(detections: list[dict[str, float | str]]) -> tuple[float, list[str]]:
    if not detections:
        return 0.2, ["empty"]

    total = 0.0
    reasons: list[str] = []
    class_names = set()
    low_conf_count = 0
    planning_count = 0

    for det in detections:
        det_score, det_reasons = score_detection(det)
        total += det_score
        reasons.extend(det_reasons)
        class_names.add(str(det["class_name"]))
        if float(det["confidence"]) < 0.45:
            low_conf_count += 1
        if float(det["center_y_n"]) >= 0.42 and float(det["width_n"]) * float(det["height_n"]) >= 0.0012:
            planning_count += 1

    if "BLUE" in class_names and len(class_names) >= 2:
        total += 1.4
        reasons.append("blue_with_other_classes")
    if {"RED", "YELLOW_BIG"} <= class_names:
        total += 1.1
        reasons.append("red_yellow_big_mix")
    if low_conf_count >= 2:
        total += 0.8
        reasons.append("multiple_low_conf")
    if planning_count >= 4:
        total += 0.7
        reasons.append("dense_planning_scene")

    return total, reasons


def ensure_parent(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)


def materialize_top_images(rows: list[dict[str, str]], output_dir: Path, mode: str, top_k: int):
    output_dir.mkdir(parents=True, exist_ok=True)
    for idx, row in enumerate(rows[:top_k], start=1):
        src = Path(row["image_path"])
        dst = output_dir / f"{idx:04d}__{src.name}"
        if dst.exists():
            continue
        if mode == "symlink":
            os.symlink(src, dst)
        else:
            shutil.copy2(src, dst)


def main():
    args = parse_args()
    input_dir = Path(args.input_dir)
    model_path = Path(args.model_path)
    if not input_dir.exists():
        raise SystemExit(f"Input directory not found: {input_dir}")
    if not model_path.exists():
        raise SystemExit(f"Model path not found: {model_path}")

    output_csv = Path(args.output_csv) if args.output_csv else input_dir.parent / "review_priority.csv"
    ensure_parent(output_csv)

    model = YOLO(str(model_path))
    rows: list[dict[str, str]] = []

    image_paths = list(iter_images(input_dir))
    if args.max_images > 0:
        image_paths = image_paths[: args.max_images]

    for idx, image_path in enumerate(image_paths, start=1):
        image = cv2.imread(str(image_path))
        if image is None:
            continue
        h, w = image.shape[:2]
        result = model(image, conf=args.conf, imgsz=args.imgsz, verbose=False)[0]
        detections: list[dict[str, float | str]] = []

        if result.boxes is not None:
            xyxy = result.boxes.xyxy.cpu().numpy()
            confs = result.boxes.conf.cpu().numpy()
            clses = result.boxes.cls.cpu().numpy().astype(int)
            for bbox, conf, cls_id in zip(xyxy, confs, clses, strict=False):
                x1, y1, x2, y2 = [float(v) for v in bbox.tolist()]
                width = max(0.0, x2 - x1)
                height = max(0.0, y2 - y1)
                if width <= 1.0 or height <= 1.0:
                    continue
                detections.append(
                    {
                        "class_name": class_name(int(cls_id), model.names),
                        "confidence": float(conf),
                        "center_x_n": clamp01((x1 + x2) / 2.0 / max(w, 1)),
                        "center_y_n": clamp01((y1 + y2) / 2.0 / max(h, 1)),
                        "width_n": clamp01(width / max(w, 1)),
                        "height_n": clamp01(height / max(h, 1)),
                    }
                )

        score, reasons = summarize_frame(detections)
        counts = {name: 0 for name in CANONICAL_CLASS_NAMES}
        for det in detections:
            cls_name = str(det["class_name"])
            if cls_name in counts:
                counts[cls_name] += 1

        rows.append(
            {
                "rank_score": f"{score:.6f}",
                "image_path": str(image_path),
                "num_detections": str(len(detections)),
                "num_blue": str(counts["BLUE"]),
                "num_red": str(counts["RED"]),
                "num_yellow_big": str(counts["YELLOW_BIG"]),
                "num_yellow_small": str(counts["YELLOW_SMALL"]),
                "max_conf": f"{max((float(d['confidence']) for d in detections), default=0.0):.6f}",
                "min_conf": f"{min((float(d['confidence']) for d in detections), default=0.0):.6f}",
                "reasons": "|".join(sorted(set(reasons))),
            }
        )

        if args.log_every > 0 and idx % args.log_every == 0:
            print(f"[rank_frames_for_review] processed={idx}/{len(image_paths)}")

    rows.sort(
        key=lambda row: (
            -float(row["rank_score"]),
            -int(row["num_blue"]),
            -int(row["num_detections"]),
            row["image_path"],
        )
    )

    with output_csv.open("w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "rank_score",
                "image_path",
                "num_detections",
                "num_blue",
                "num_red",
                "num_yellow_big",
                "num_yellow_small",
                "max_conf",
                "min_conf",
                "reasons",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)

    print(f"[rank_frames_for_review] wrote ranking CSV: {output_csv}")
    if rows:
        print(f"[rank_frames_for_review] top frame: {rows[0]['image_path']} score={rows[0]['rank_score']}")

    if args.copy_top_dir:
        copy_top_dir = Path(args.copy_top_dir)
        materialize_top_images(rows, copy_top_dir, args.copy_mode, args.top_k)
        print(
            f"[rank_frames_for_review] materialized top {min(args.top_k, len(rows))} images to: {copy_top_dir}"
        )


if __name__ == "__main__":
    main()
