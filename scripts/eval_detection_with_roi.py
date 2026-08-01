#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

from dataset_utils import CANONICAL_CLASS_NAMES, detect_dataset_splits
from eval_detection_by_class import (
    Counter,
    SIZE_BUCKETS,
    apply_overcast_sim,
    evaluate_image,
    find_image_for_stem,
    load_gt_boxes,
)


@dataclass
class RoiConfig:
    enabled: bool
    x_min_ratio: float
    x_max_ratio: float
    y_min_ratio: float
    y_max_ratio: float


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate YOLO with inference-time ROI crop using the same TP/FP/FN logic as baseline.")
    p.add_argument("--model", required=True)
    p.add_argument("--dataset-root", required=True)
    p.add_argument("--split", choices=["train", "val", "test"], default="val")
    p.add_argument("--conf", type=float, default=0.25)
    p.add_argument("--iou", type=float, default=0.5)
    p.add_argument("--imgsz", type=int, default=960)
    p.add_argument("--max-images", type=int, default=0)
    p.add_argument("--mode", choices=["raw", "overcast_sim"], default="raw")
    p.add_argument("--sat-scale", type=float, default=0.55)
    p.add_argument("--val-scale", type=float, default=0.90)
    p.add_argument("--gamma", type=float, default=1.15)
    p.add_argument("--roi-crop-enabled", action="store_true")
    p.add_argument("--roi-x-min-ratio", type=float, default=0.0)
    p.add_argument("--roi-x-max-ratio", type=float, default=1.0)
    p.add_argument("--roi-y-min-ratio", type=float, default=0.0)
    p.add_argument("--roi-y-max-ratio", type=float, default=1.0)
    p.add_argument("--out-json", default="")
    return p.parse_args()


def clip01(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


def get_roi_bounds(width: int, height: int, roi: RoiConfig) -> tuple[int, int, int, int]:
    if not roi.enabled or width <= 0 or height <= 0:
        return 0, 0, width, height
    x1 = int(round(clip01(roi.x_min_ratio) * width))
    x2 = int(round(clip01(roi.x_max_ratio) * width))
    y1 = int(round(clip01(roi.y_min_ratio) * height))
    y2 = int(round(clip01(roi.y_max_ratio) * height))
    x1 = max(0, min(x1, width - 1))
    y1 = max(0, min(y1, height - 1))
    x2 = max(x1 + 1, min(x2, width))
    y2 = max(y1 + 1, min(y2, height))
    return x1, y1, x2, y2


def crop_roi(image: np.ndarray, roi: RoiConfig) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    h, w = image.shape[:2]
    bounds = get_roi_bounds(w, h, roi)
    x1, y1, x2, y2 = bounds
    if not roi.enabled or (x1 == 0 and y1 == 0 and x2 == w and y2 == h):
        return image, bounds
    roi_img = image[y1:y2, x1:x2]
    if roi_img.size == 0:
        return image, (0, 0, w, h)
    return roi_img, bounds


def remap_boxes(pred_by_cls: dict[int, list[tuple[np.ndarray, float]]], bounds: tuple[int, int, int, int]) -> dict[int, list[tuple[np.ndarray, float]]]:
    x1, y1, _, _ = bounds
    if x1 == 0 and y1 == 0:
        return pred_by_cls
    remapped: dict[int, list[tuple[np.ndarray, float]]] = {}
    for cls_id, items in pred_by_cls.items():
        remapped[cls_id] = []
        for box, conf in items:
            box_full = box.copy()
            box_full[[0, 2]] += x1
            box_full[[1, 3]] += y1
            remapped[cls_id].append((box_full, conf))
    return remapped


def load_pred_boxes(result, conf_thresh: float) -> dict[int, list[tuple[np.ndarray, float]]]:
    pred_by_cls: dict[int, list[tuple[np.ndarray, float]]] = {}
    if result is None or result.boxes is None or len(result.boxes) == 0:
        return pred_by_cls
    xyxy = result.boxes.xyxy.cpu().numpy()
    conf = result.boxes.conf.cpu().numpy()
    cls = result.boxes.cls.cpu().numpy().astype(int)
    for b, c, k in zip(xyxy, conf, cls, strict=False):
        if float(c) < conf_thresh:
            continue
        pred_by_cls.setdefault(int(k), []).append((b.astype(np.float32), float(c)))
    for cls_id in pred_by_cls:
        pred_by_cls[cls_id].sort(key=lambda item: item[1], reverse=True)
    return pred_by_cls


def summarize_counter(slot: Counter) -> dict[str, float | int]:
    return {
        "tp": slot.tp,
        "fp": slot.fp,
        "fn": slot.fn,
        "precision": slot.precision(),
        "recall": slot.recall(),
    }


def main() -> None:
    args = parse_args()
    dataset_root = Path(args.dataset_root)
    split_dirs = detect_dataset_splits(dataset_root)
    if args.split not in split_dirs:
        raise SystemExit(f"split '{args.split}' not found in dataset: {dataset_root}")
    img_dir, lbl_dir = split_dirs[args.split]
    label_paths = sorted(lbl_dir.glob("*.txt"))
    if args.max_images > 0:
        label_paths = label_paths[: args.max_images]
    if not label_paths:
        raise SystemExit(f"no labels found under {lbl_dir}")

    roi = RoiConfig(
        enabled=bool(args.roi_crop_enabled),
        x_min_ratio=args.roi_x_min_ratio,
        x_max_ratio=args.roi_x_max_ratio,
        y_min_ratio=args.roi_y_min_ratio,
        y_max_ratio=args.roi_y_max_ratio,
    )

    model = YOLO(str(args.model))
    stats: dict[int, Counter] = {}
    size_stats: dict[str, Counter] = {}
    class_size_stats: dict[int, dict[str, Counter]] = {}
    evaluated = 0
    missing_images = 0

    for idx, lp in enumerate(label_paths, start=1):
        image_path = find_image_for_stem(img_dir, lp.stem)
        if image_path is None:
            missing_images += 1
            continue
        image = cv2.imread(str(image_path))
        if image is None:
            missing_images += 1
            continue
        if args.mode == "overcast_sim":
            image = apply_overcast_sim(image, args.sat_scale, args.val_scale, args.gamma)
        h, w = image.shape[:2]
        gt_by_cls = load_gt_boxes(lp, w, h)
        infer_image, bounds = crop_roi(image, roi)
        result = model(infer_image, conf=args.conf, imgsz=args.imgsz, verbose=False)[0]
        pred_by_cls = load_pred_boxes(result, args.conf)
        pred_by_cls = remap_boxes(pred_by_cls, bounds)
        evaluate_image(gt_by_cls, pred_by_cls, stats, size_stats, class_size_stats, args.iou)
        evaluated += 1
        if idx % 100 == 0:
            print(f"[eval_detection_with_roi] processed={idx}/{len(label_paths)}")

    report = {
        "model": str(args.model),
        "dataset_root": str(dataset_root),
        "split": args.split,
        "mode": args.mode,
        "conf": args.conf,
        "iou": args.iou,
        "imgsz": args.imgsz,
        "evaluated_images": evaluated,
        "missing_images": missing_images,
        "roi": {
            "enabled": roi.enabled,
            "x_min_ratio": roi.x_min_ratio,
            "x_max_ratio": roi.x_max_ratio,
            "y_min_ratio": roi.y_min_ratio,
            "y_max_ratio": roi.y_max_ratio,
        },
        "classes": {},
        "size_buckets_px_area": {
            name: {"min_area": lo, "max_area": hi}
            for name, lo, hi in SIZE_BUCKETS
        },
        "sizes": {},
        "classes_by_size": {},
    }

    print(f"Evaluated images: {evaluated} (missing: {missing_images})")
    print("Per-class metrics:")
    for cls_id, class_name in enumerate(CANONICAL_CLASS_NAMES):
        slot = stats.get(cls_id, Counter())
        report["classes"][class_name] = summarize_counter(slot)
        print(
            f"  {class_name:12s} TP={slot.tp:5d} FP={slot.fp:5d} FN={slot.fn:5d} "
            f"P={slot.precision()*100:6.2f}% R={slot.recall()*100:6.2f}%"
        )

    print("\nSize bucket metrics:")
    for bucket, _, _ in SIZE_BUCKETS:
        slot = size_stats.get(bucket, Counter())
        report["sizes"][bucket] = summarize_counter(slot)
        print(
            f"  {bucket:8s} TP={slot.tp:5d} FP={slot.fp:5d} FN={slot.fn:5d} "
            f"P={slot.precision()*100:6.2f}% R={slot.recall()*100:6.2f}%"
        )

    for cls_id, class_name in enumerate(CANONICAL_CLASS_NAMES):
        report["classes_by_size"][class_name] = {}
        for bucket, _, _ in SIZE_BUCKETS:
            slot = class_size_stats.get(cls_id, {}).get(bucket, Counter())
            report["classes_by_size"][class_name][bucket] = summarize_counter(slot)

    if args.out_json:
        out = Path(args.out_json)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"Saved report JSON: {out}")


if __name__ == "__main__":
    main()
