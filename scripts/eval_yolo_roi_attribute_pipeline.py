#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
import torch.nn as nn
from ultralytics import YOLO

from dataset_utils import CANONICAL_CLASS_NAMES, detect_dataset_splits
from eval_detection_by_class import (
    Counter,
    SIZE_BUCKETS,
    apply_overcast_sim,
    evaluate_image,
    find_image_for_stem,
    load_gt_boxes,
    size_bucket_name,
)


COLOR_NAMES = ["BLUE", "RED", "YELLOW"]
SIZE_NAMES = ["BIG", "SMALL"]
COLOR_SIZE_TO_CLASS = {
    ("BLUE", None): 0,
    ("RED", None): 1,
    ("YELLOW", "BIG"): 2,
    ("YELLOW", "SMALL"): 3,
}


class TinyAttributeHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 16, 3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),
        )
        self.color = nn.Linear(64, len(COLOR_NAMES))
        self.size = nn.Linear(64, len(SIZE_NAMES))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        feat = self.features(x).flatten(1)
        return self.color(feat), self.size(feat)


@dataclass
class AttrPrediction:
    cls_id: int
    color_name: str
    size_name: str | None
    color_conf: float
    size_conf: float


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Evaluate YOLO boxes re-classified by an ROI color/attribute head."
    )
    p.add_argument("--model", required=True, help="YOLO .pt model used for boxes")
    p.add_argument("--attr-head", required=True, help="roi_attribute_head.pt checkpoint")
    p.add_argument("--dataset-root", required=True)
    p.add_argument("--split", choices=["train", "val", "test"], default="val")
    p.add_argument("--conf", type=float, default=0.25)
    p.add_argument("--iou", type=float, default=0.5)
    p.add_argument("--imgsz", type=int, default=960)
    p.add_argument("--roi-size", type=int, default=48)
    p.add_argument("--pad-ratio", type=float, default=0.18)
    p.add_argument("--device", default="", help="Default: cuda if available else cpu")
    p.add_argument("--max-images", type=int, default=0)
    p.add_argument(
        "--mode",
        choices=["raw", "overcast_sim"],
        default="raw",
    )
    p.add_argument("--sat-scale", type=float, default=0.55)
    p.add_argument("--val-scale", type=float, default=0.90)
    p.add_argument("--gamma", type=float, default=1.15)
    p.add_argument("--out-json", default="")
    return p.parse_args()


def load_attr_head(path: Path, device: torch.device) -> tuple[TinyAttributeHead, dict[str, Any]]:
    ckpt = torch.load(path, map_location=device)
    model = TinyAttributeHead().to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model, ckpt


def crop_roi(image: np.ndarray, box: np.ndarray, pad_ratio: float, roi_size: int) -> np.ndarray:
    h, w = image.shape[:2]
    x1, y1, x2, y2 = [float(v) for v in box]
    bw = max(1.0, x2 - x1)
    bh = max(1.0, y2 - y1)
    px = bw * pad_ratio
    py = bh * pad_ratio
    ix1 = max(0, int(round(x1 - px)))
    iy1 = max(0, int(round(y1 - py)))
    ix2 = min(w, int(round(x2 + px)))
    iy2 = min(h, int(round(y2 + py)))
    roi = image[iy1:iy2, ix1:ix2]
    if roi.size == 0:
        roi = np.zeros((roi_size, roi_size, 3), dtype=np.uint8)
    roi = cv2.resize(roi, (roi_size, roi_size), interpolation=cv2.INTER_LINEAR)
    roi = cv2.cvtColor(roi, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    roi = (roi - np.array([0.485, 0.456, 0.406], dtype=np.float32)) / np.array([0.229, 0.224, 0.225], dtype=np.float32)
    return roi


def classify_rois(
    attr_model: TinyAttributeHead,
    image: np.ndarray,
    boxes: list[np.ndarray],
    device: torch.device,
    roi_size: int,
    pad_ratio: float,
) -> list[AttrPrediction]:
    if not boxes:
        return []
    batch = np.stack([crop_roi(image, box, pad_ratio, roi_size).transpose(2, 0, 1) for box in boxes], axis=0)
    tensor = torch.from_numpy(batch).to(device)
    with torch.no_grad():
        color_logits, size_logits = attr_model(tensor)
        color_probs = torch.softmax(color_logits, dim=1).cpu().numpy()
        size_probs = torch.softmax(size_logits, dim=1).cpu().numpy()

    preds: list[AttrPrediction] = []
    for cp, sp in zip(color_probs, size_probs, strict=False):
        color_id = int(cp.argmax())
        color_name = COLOR_NAMES[color_id]
        color_conf = float(cp[color_id])
        if color_name == "YELLOW":
            size_id = int(sp.argmax())
            size_name = SIZE_NAMES[size_id]
            size_conf = float(sp[size_id])
        else:
            size_name = None
            size_conf = 1.0
        cls_id = COLOR_SIZE_TO_CLASS[(color_name, size_name)]
        preds.append(AttrPrediction(cls_id, color_name, size_name, color_conf, size_conf))
    return preds


def yolo_boxes(result, conf_thresh: float) -> list[tuple[np.ndarray, float, int]]:
    if result is None or result.boxes is None or len(result.boxes) == 0:
        return []
    xyxy = result.boxes.xyxy.cpu().numpy()
    conf = result.boxes.conf.cpu().numpy()
    cls = result.boxes.cls.cpu().numpy().astype(int)
    boxes: list[tuple[np.ndarray, float, int]] = []
    for b, c, k in zip(xyxy, conf, cls, strict=False):
        if float(c) < conf_thresh:
            continue
        boxes.append((b.astype(np.float32), float(c), int(k)))
    boxes.sort(key=lambda item: item[1], reverse=True)
    return boxes


def build_pred_by_cls(
    detections: list[tuple[np.ndarray, float, int]],
    attr_preds: list[AttrPrediction],
) -> tuple[dict[int, list[tuple[np.ndarray, float]]], dict[str, Any]]:
    pred_by_cls: dict[int, list[tuple[np.ndarray, float]]] = {}
    changed = 0
    color_counts = {name: 0 for name in COLOR_NAMES}
    final_counts = {name: 0 for name in CANONICAL_CLASS_NAMES}
    for (box, conf, yolo_cls), attr in zip(detections, attr_preds, strict=False):
        if attr.cls_id != yolo_cls:
            changed += 1
        color_counts[attr.color_name] += 1
        final_counts[CANONICAL_CLASS_NAMES[attr.cls_id]] += 1
        pred_by_cls.setdefault(attr.cls_id, []).append((box, conf))
    for cls_id in pred_by_cls:
        pred_by_cls[cls_id].sort(key=lambda item: item[1], reverse=True)
    return pred_by_cls, {"changed_classifications": changed, "color_counts": color_counts, "final_class_counts": final_counts}


def summarize_counter(slot: Counter) -> dict[str, Any]:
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

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    yolo = YOLO(str(args.model))
    attr_model, attr_ckpt = load_attr_head(Path(args.attr_head), device)

    stats: dict[int, Counter] = {}
    size_stats: dict[str, Counter] = {}
    class_size_stats: dict[int, dict[str, Counter]] = {}
    evaluated = 0
    missing_images = 0
    attr_summary = {
        "changed_classifications": 0,
        "total_detections": 0,
        "color_counts": {name: 0 for name in COLOR_NAMES},
        "final_class_counts": {name: 0 for name in CANONICAL_CLASS_NAMES},
    }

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
        result = yolo(image, conf=args.conf, imgsz=args.imgsz, verbose=False)[0]
        detections = yolo_boxes(result, args.conf)
        attr_preds = classify_rois(attr_model, image, [box for box, _, _ in detections], device, args.roi_size, args.pad_ratio)
        pred_by_cls, frame_attr_summary = build_pred_by_cls(detections, attr_preds)
        attr_summary["changed_classifications"] += frame_attr_summary["changed_classifications"]
        attr_summary["total_detections"] += len(detections)
        for name, count in frame_attr_summary["color_counts"].items():
            attr_summary["color_counts"][name] += count
        for name, count in frame_attr_summary["final_class_counts"].items():
            attr_summary["final_class_counts"][name] += count

        evaluate_image(gt_by_cls, pred_by_cls, stats, size_stats, class_size_stats, args.iou)
        evaluated += 1
        if idx % 100 == 0:
            print(f"[eval_yolo_roi_attribute_pipeline] processed={idx}/{len(label_paths)}")

    report: dict[str, Any] = {
        "model": str(args.model),
        "attr_head": str(args.attr_head),
        "attr_head_args": attr_ckpt.get("args", {}),
        "dataset_root": str(dataset_root),
        "split": args.split,
        "mode": args.mode,
        "conf": args.conf,
        "iou": args.iou,
        "imgsz": args.imgsz,
        "roi_size": args.roi_size,
        "pad_ratio": args.pad_ratio,
        "evaluated_images": evaluated,
        "missing_images": missing_images,
        "attr_summary": attr_summary,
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

    print("\nAttribute summary:")
    print(json.dumps(attr_summary, indent=2, ensure_ascii=False))

    if args.out_json:
        out = Path(args.out_json)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"Saved report JSON: {out}")


if __name__ == "__main__":
    main()
