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

IMG_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")


@dataclass
class Counter:
    tp: int = 0
    fp: int = 0
    fn: int = 0

    def precision(self) -> float:
        denom = self.tp + self.fp
        return float(self.tp) / denom if denom > 0 else 0.0

    def recall(self) -> float:
        denom = self.tp + self.fn
        return float(self.tp) / denom if denom > 0 else 0.0


SIZE_BUCKETS = (
    ("tiny", 0.0, 32.0 * 32.0),
    ("small", 32.0 * 32.0, 96.0 * 96.0),
    ("medium", 96.0 * 96.0, 180.0 * 180.0),
    ("large", 180.0 * 180.0, float("inf")),
)


def size_bucket_name(box: np.ndarray) -> str:
    x1, y1, x2, y2 = box
    area = max(0.0, float(x2 - x1)) * max(0.0, float(y2 - y1))
    for name, lo, hi in SIZE_BUCKETS:
        if lo <= area < hi:
            return name
    return SIZE_BUCKETS[-1][0]


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate per-class precision/recall for a YOLO detector.")
    parser.add_argument("--model", required=True, help="YOLO .pt model path")
    parser.add_argument("--dataset-root", required=True, help="Dataset root (supports standard/roboflow layout)")
    parser.add_argument("--split", choices=["train", "val", "test"], default="val", help="Split to evaluate")
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold")
    parser.add_argument("--iou", type=float, default=0.5, help="IoU threshold for TP matching")
    parser.add_argument("--imgsz", type=int, default=960, help="Inference image size")
    parser.add_argument("--max-images", type=int, default=0, help="Max images (0 = all)")
    parser.add_argument(
        "--mode",
        choices=["raw", "overcast_sim"],
        default="raw",
        help="raw=original images, overcast_sim=lower saturation/value + gamma shift",
    )
    parser.add_argument("--sat-scale", type=float, default=0.55, help="S scale for overcast_sim")
    parser.add_argument("--val-scale", type=float, default=0.90, help="V scale for overcast_sim")
    parser.add_argument("--gamma", type=float, default=1.15, help="Gamma for overcast_sim")
    parser.add_argument("--out-json", default="", help="Optional output JSON path")
    return parser.parse_args()


def find_image_for_stem(img_dir: Path, stem: str) -> Path | None:
    for ext in IMG_EXTS:
        candidate = img_dir / f"{stem}{ext}"
        if candidate.exists():
            return candidate
    return None


def yolo_to_xyxy_pixels(x: float, y: float, w: float, h: float, img_w: int, img_h: int):
    cx = x * img_w
    cy = y * img_h
    bw = w * img_w
    bh = h * img_h
    x1 = max(0.0, cx - bw / 2.0)
    y1 = max(0.0, cy - bh / 2.0)
    x2 = min(float(img_w - 1), cx + bw / 2.0)
    y2 = min(float(img_h - 1), cy + bh / 2.0)
    return np.array([x1, y1, x2, y2], dtype=np.float32)


def iou_xyxy(a: np.ndarray, b: np.ndarray) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)
    iw = max(0.0, inter_x2 - inter_x1)
    ih = max(0.0, inter_y2 - inter_y1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return float(inter / union) if union > 0 else 0.0


def apply_overcast_sim(image: np.ndarray, sat_scale: float, val_scale: float, gamma: float) -> np.ndarray:
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[:, :, 1] *= sat_scale
    hsv[:, :, 2] *= val_scale
    hsv[:, :, 1] = np.clip(hsv[:, :, 1], 0, 255)
    hsv[:, :, 2] = np.clip(hsv[:, :, 2], 0, 255)
    out = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)
    lut = np.array([((i / 255.0) ** gamma) * 255.0 for i in range(256)], dtype=np.uint8)
    return cv2.LUT(out, lut)


def load_gt_boxes(label_path: Path, img_w: int, img_h: int):
    gt_by_cls: dict[int, list[np.ndarray]] = {}
    for raw in label_path.read_text().splitlines():
        line = raw.strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) < 5:
            continue
        try:
            cls_id = int(parts[0])
            x, y, w, h = map(float, parts[1:5])
        except ValueError:
            continue
        box = yolo_to_xyxy_pixels(x, y, w, h, img_w, img_h)
        gt_by_cls.setdefault(cls_id, []).append(box)
    return gt_by_cls


def load_pred_boxes(result, conf_thresh: float):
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


def evaluate_image(
    gt_by_cls: dict[int, list[np.ndarray]],
    pred_by_cls: dict[int, list[tuple[np.ndarray, float]]],
    stats: dict[int, Counter],
    size_stats: dict[str, Counter],
    class_size_stats: dict[int, dict[str, Counter]],
    iou_thresh: float,
):
    all_classes = set(gt_by_cls.keys()) | set(pred_by_cls.keys())
    for cls_id in all_classes:
        gt = gt_by_cls.get(cls_id, [])
        pred = pred_by_cls.get(cls_id, [])
        matched = [False] * len(gt)
        matched_pred: list[int | None] = [None] * len(gt)

        tp = 0
        fp = 0
        for pred_idx, (p_box, _) in enumerate(pred):
            best_iou = 0.0
            best_gt_idx = -1
            for idx, g_box in enumerate(gt):
                if matched[idx]:
                    continue
                v = iou_xyxy(p_box, g_box)
                if v > best_iou:
                    best_iou = v
                    best_gt_idx = idx
            if best_gt_idx >= 0 and best_iou >= iou_thresh:
                matched[best_gt_idx] = True
                matched_pred[best_gt_idx] = pred_idx
                tp += 1
            else:
                fp += 1
        fn = int(len(gt) - sum(1 for x in matched if x))

        slot = stats.setdefault(cls_id, Counter())
        slot.tp += tp
        slot.fp += fp
        slot.fn += fn

        for gt_idx, g_box in enumerate(gt):
            bucket = size_bucket_name(g_box)
            size_slot = size_stats.setdefault(bucket, Counter())
            class_bucket_slot = class_size_stats.setdefault(cls_id, {}).setdefault(bucket, Counter())
            if matched[gt_idx]:
                size_slot.tp += 1
                class_bucket_slot.tp += 1
            else:
                size_slot.fn += 1
                class_bucket_slot.fn += 1

        for pred_idx, (p_box, _) in enumerate(pred):
            if pred_idx in matched_pred:
                continue
            bucket = size_bucket_name(p_box)
            size_slot = size_stats.setdefault(bucket, Counter())
            class_bucket_slot = class_size_stats.setdefault(cls_id, {}).setdefault(bucket, Counter())
            size_slot.fp += 1
            class_bucket_slot.fp += 1


def main():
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

    model = YOLO(str(args.model))
    stats: dict[int, Counter] = {}
    size_stats: dict[str, Counter] = {}
    class_size_stats: dict[int, dict[str, Counter]] = {}
    evaluated = 0
    missing_images = 0

    for lp in label_paths:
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
        result = model(image, conf=args.conf, imgsz=args.imgsz, verbose=False)[0]
        pred_by_cls = load_pred_boxes(result, args.conf)
        evaluate_image(gt_by_cls, pred_by_cls, stats, size_stats, class_size_stats, args.iou)
        evaluated += 1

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
    for cls_id in range(len(CANONICAL_CLASS_NAMES)):
        name = CANONICAL_CLASS_NAMES[cls_id]
        slot = stats.get(cls_id, Counter())
        p = slot.precision()
        r = slot.recall()
        report["classes"][name] = {
            "tp": slot.tp,
            "fp": slot.fp,
            "fn": slot.fn,
            "precision": p,
            "recall": r,
        }
        print(
            f"  {name:12s} "
            f"TP={slot.tp:5d} FP={slot.fp:5d} FN={slot.fn:5d} "
            f"P={p*100:6.2f}% R={r*100:6.2f}%"
        )

    print("\nSize bucket metrics:")
    for bucket, _, _ in SIZE_BUCKETS:
        slot = size_stats.get(bucket, Counter())
        p = slot.precision()
        r = slot.recall()
        report["sizes"][bucket] = {
            "tp": slot.tp,
            "fp": slot.fp,
            "fn": slot.fn,
            "precision": p,
            "recall": r,
        }
        print(
            f"  {bucket:8s} "
            f"TP={slot.tp:5d} FP={slot.fp:5d} FN={slot.fn:5d} "
            f"P={p*100:6.2f}% R={r*100:6.2f}%"
        )

    for cls_id in range(len(CANONICAL_CLASS_NAMES)):
        class_name = CANONICAL_CLASS_NAMES[cls_id]
        report["classes_by_size"][class_name] = {}
        for bucket, _, _ in SIZE_BUCKETS:
            slot = class_size_stats.get(cls_id, {}).get(bucket, Counter())
            report["classes_by_size"][class_name][bucket] = {
                "tp": slot.tp,
                "fp": slot.fp,
                "fn": slot.fn,
                "precision": slot.precision(),
                "recall": slot.recall(),
            }

    blue = report["classes"].get("BLUE")
    if blue:
        print(
            f"\nBLUE focus -> precision={blue['precision']*100:.2f}% "
            f"recall={blue['recall']*100:.2f}%"
        )

    if args.out_json:
        out = Path(args.out_json)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=2, ensure_ascii=False))
        print(f"Saved report JSON: {out}")


if __name__ == "__main__":
    main()
