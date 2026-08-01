#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import re
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any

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
from eval_detection_with_roi import RoiConfig, crop_roi, load_pred_boxes, remap_boxes


FRAME_PATTERN = re.compile(r"^(rosbag2_\d{4}_\d{2}_\d{2}-\d{2}_\d{2}_\d{2})_(\d+)$")


@dataclass
class SequenceItem:
    canonical_stem: str
    sequence_key: str
    frame_idx: int | None
    image_path: Path
    label_path: Path


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Evaluate a causal low-confidence temporal gate on an ordered, de-duplicated validation subset."
    )
    p.add_argument("--model", required=True)
    p.add_argument("--dataset-root", required=True)
    p.add_argument("--split", choices=["train", "val", "test"], default="val")
    p.add_argument("--conf", type=float, default=0.25, help="Publish confidence threshold")
    p.add_argument("--infer-conf", type=float, default=0.25, help="Model inference threshold before temporal gate")
    p.add_argument("--iou", type=float, default=0.5)
    p.add_argument("--imgsz", type=int, default=960)
    p.add_argument("--max-images", type=int, default=0)
    p.add_argument("--mode", choices=["raw", "overcast_sim"], default="raw")
    p.add_argument("--sat-scale", type=float, default=0.55)
    p.add_argument("--val-scale", type=float, default=0.90)
    p.add_argument("--gamma", type=float, default=1.15)
    p.add_argument("--dedupe-base-frames", action="store_true")
    p.add_argument("--roi-crop-enabled", action="store_true")
    p.add_argument("--roi-x-min-ratio", type=float, default=0.0)
    p.add_argument("--roi-x-max-ratio", type=float, default=1.0)
    p.add_argument("--roi-y-min-ratio", type=float, default=0.0)
    p.add_argument("--roi-y-max-ratio", type=float, default=1.0)
    p.add_argument("--low-conf-gate-enabled", action="store_true")
    p.add_argument("--rescue-class-names", nargs="*", default=[], help="Restrict low-conf rescue to these canonical class names")
    p.add_argument("--low-conf-candidate-min-conf", type=float, default=0.25)
    p.add_argument("--low-conf-min-area-px", type=float, default=0.0)
    p.add_argument("--low-conf-stable-frames", type=int, default=1)
    p.add_argument("--low-conf-match-dist-px", type=float, default=40.0)
    p.add_argument("--max-frame-gap", type=int, default=8)
    p.add_argument("--out-json", default="")
    return p.parse_args()


def canonical_base_stem(stem: str) -> str:
    base = stem
    if ".rf." in base:
        base = base.split(".rf.", 1)[0]
    return base


def parse_sequence_key(base_stem: str) -> tuple[str, int | None]:
    raw = base_stem
    if raw.endswith("_jpg"):
        raw = raw[:-4]
    if "__rosbag2_" in raw:
        raw = raw.split("__", 1)[1]
    match = FRAME_PATTERN.match(raw)
    if not match:
        return f"UNPARSED::{raw}", None
    return match.group(1), int(match.group(2))


def collect_items(
    dataset_root: Path,
    split: str,
    max_images: int,
    dedupe_base_frames: bool,
) -> tuple[list[SequenceItem], dict[str, int]]:
    split_dirs = detect_dataset_splits(dataset_root)
    if split not in split_dirs:
        raise SystemExit(f"split '{split}' not found in dataset: {dataset_root}")
    img_dir, lbl_dir = split_dirs[split]
    label_paths = sorted(lbl_dir.glob("*.txt"))
    if not label_paths:
        raise SystemExit(f"no labels found under {lbl_dir}")

    items: list[SequenceItem] = []
    seen_base_stems: set[str] = set()
    duplicate_skips = 0
    missing_images = 0

    for lp in label_paths:
        base_stem = canonical_base_stem(lp.stem)
        if dedupe_base_frames and base_stem in seen_base_stems:
            duplicate_skips += 1
            continue
        image_path = find_image_for_stem(img_dir, lp.stem)
        if image_path is None:
            missing_images += 1
            continue
        seen_base_stems.add(base_stem)
        sequence_key, frame_idx = parse_sequence_key(base_stem)
        items.append(
            SequenceItem(
                canonical_stem=base_stem,
                sequence_key=sequence_key,
                frame_idx=frame_idx,
                image_path=image_path,
                label_path=lp,
            )
        )
        if max_images > 0 and len(items) >= max_images:
            break

    items.sort(key=lambda item: (item.sequence_key, -1 if item.frame_idx is None else item.frame_idx, item.canonical_stem))
    meta = {
        "items": len(items),
        "duplicate_skips": duplicate_skips,
        "missing_images": missing_images,
        "sequences": len({item.sequence_key for item in items}),
    }
    return items, meta


def bbox_center_area(box: np.ndarray) -> tuple[float, float, float]:
    x1, y1, x2, y2 = box.astype(float)
    if x2 < x1:
        x1, x2 = x2, x1
    if y2 < y1:
        y1, y2 = y2, y1
    width = max(0.0, x2 - x1)
    height = max(0.0, y2 - y1)
    return x1 + width * 0.5, y1 + height * 0.5, width * height


def is_temporally_stable(
    cls_id: int,
    center_x: float,
    center_y: float,
    history: deque[list[tuple[int, float, float, float]]],
    required_history_hits: int,
    match_dist_px: float,
) -> bool:
    if required_history_hits <= 0:
        return True
    if len(history) < required_history_hits:
        return False
    max_dist_sq = match_dist_px * match_dist_px
    for prev_frame in history:
        found_match = False
        for prev_cls_id, prev_x, prev_y, _prev_area in prev_frame:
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


def apply_temporal_gate(
    pred_by_cls: dict[int, list[tuple[np.ndarray, float]]],
    publish_conf: float,
    gate_enabled: bool,
    rescue_class_ids: set[int] | None,
    candidate_min_conf: float,
    min_area_px: float,
    history: deque[list[tuple[int, float, float, float]]],
    required_history_hits: int,
    match_dist_px: float,
) -> tuple[dict[int, list[tuple[np.ndarray, float]]], list[tuple[int, float, float, float]], int]:
    kept: dict[int, list[tuple[np.ndarray, float]]] = {}
    frame_detections: list[tuple[int, float, float, float]] = []
    rescued_low_conf = 0

    for cls_id in sorted(pred_by_cls.keys()):
        for box, conf in pred_by_cls[cls_id]:
            center_x, center_y, area = bbox_center_area(box)
            frame_detections.append((cls_id, center_x, center_y, area))

            if conf >= publish_conf:
                kept.setdefault(cls_id, []).append((box, conf))
                continue
            if not gate_enabled:
                continue
            if rescue_class_ids is not None and cls_id not in rescue_class_ids:
                continue
            if conf < candidate_min_conf:
                continue
            if area < min_area_px:
                continue
            if not is_temporally_stable(
                cls_id=cls_id,
                center_x=center_x,
                center_y=center_y,
                history=history,
                required_history_hits=required_history_hits,
                match_dist_px=match_dist_px,
            ):
                continue
            kept.setdefault(cls_id, []).append((box, conf))
            rescued_low_conf += 1

    for cls_id in kept:
        kept[cls_id].sort(key=lambda item: item[1], reverse=True)
    return kept, frame_detections, rescued_low_conf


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
    model_path = Path(args.model)
    if not dataset_root.exists():
        raise SystemExit(f"dataset root not found: {dataset_root}")
    if not model_path.exists():
        raise SystemExit(f"model not found: {model_path}")

    infer_conf = min(float(args.infer_conf), float(args.conf))
    candidate_min_conf = min(float(args.low_conf_candidate_min_conf), float(args.conf))
    stable_frames = max(1, int(args.low_conf_stable_frames))
    required_history_hits = max(0, stable_frames - 1)
    low_conf_min_area_px = max(0.0, float(args.low_conf_min_area_px))
    low_conf_match_dist_px = max(1.0, float(args.low_conf_match_dist_px))
    max_frame_gap = max(0, int(args.max_frame_gap))
    rescue_class_ids: set[int] | None = None
    if args.rescue_class_names:
        rescue_class_ids = set()
        for raw_name in args.rescue_class_names:
            if raw_name not in CANONICAL_CLASS_NAMES:
                raise SystemExit(
                    f"invalid rescue class '{raw_name}', expected one of {CANONICAL_CLASS_NAMES}"
                )
            rescue_class_ids.add(CANONICAL_CLASS_NAMES.index(raw_name))

    roi = RoiConfig(
        enabled=bool(args.roi_crop_enabled),
        x_min_ratio=args.roi_x_min_ratio,
        x_max_ratio=args.roi_x_max_ratio,
        y_min_ratio=args.roi_y_min_ratio,
        y_max_ratio=args.roi_y_max_ratio,
    )
    items, items_meta = collect_items(
        dataset_root=dataset_root,
        split=args.split,
        max_images=args.max_images,
        dedupe_base_frames=bool(args.dedupe_base_frames),
    )
    model = YOLO(str(model_path))

    stats: dict[int, Counter] = {}
    size_stats: dict[str, Counter] = {}
    class_size_stats: dict[int, dict[str, Counter]] = {}
    history: deque[list[tuple[int, float, float, float]]] = deque(maxlen=max(1, required_history_hits))
    current_sequence: str | None = None
    last_frame_idx: int | None = None
    evaluated = 0
    resets_due_sequence = 0
    resets_due_gap = 0
    rescued_low_conf_total = 0

    for idx, item in enumerate(items, start=1):
        if current_sequence is None or item.sequence_key != current_sequence:
            if current_sequence is not None:
                resets_due_sequence += 1
            history.clear()
            current_sequence = item.sequence_key
            last_frame_idx = None
        elif (
            last_frame_idx is not None
            and item.frame_idx is not None
            and max_frame_gap > 0
            and (item.frame_idx - last_frame_idx) > max_frame_gap
        ):
            history.clear()
            resets_due_gap += 1

        image = cv2.imread(str(item.image_path))
        if image is None:
            continue
        if args.mode == "overcast_sim":
            image = apply_overcast_sim(image, args.sat_scale, args.val_scale, args.gamma)
        height, width = image.shape[:2]
        gt_by_cls = load_gt_boxes(item.label_path, width, height)
        infer_image, bounds = crop_roi(image, roi)
        result = model(infer_image, conf=infer_conf, imgsz=args.imgsz, verbose=False)[0]
        pred_by_cls = load_pred_boxes(result, infer_conf)
        pred_by_cls = remap_boxes(pred_by_cls, bounds)
        pred_by_cls, frame_detections, rescued_low_conf = apply_temporal_gate(
            pred_by_cls=pred_by_cls,
            publish_conf=float(args.conf),
            gate_enabled=bool(args.low_conf_gate_enabled),
            rescue_class_ids=rescue_class_ids,
            candidate_min_conf=candidate_min_conf,
            min_area_px=low_conf_min_area_px,
            history=history,
            required_history_hits=required_history_hits,
            match_dist_px=low_conf_match_dist_px,
        )
        history.append(frame_detections)
        rescued_low_conf_total += rescued_low_conf
        evaluate_image(gt_by_cls, pred_by_cls, stats, size_stats, class_size_stats, args.iou)
        evaluated += 1
        last_frame_idx = item.frame_idx
        if idx % 100 == 0:
            print(f"[eval_temporal_low_conf] processed={idx}/{len(items)} rescued_low_conf={rescued_low_conf_total}")

    report: dict[str, Any] = {
        "model": str(model_path),
        "dataset_root": str(dataset_root),
        "split": args.split,
        "mode": args.mode,
        "conf": args.conf,
        "infer_conf": infer_conf,
        "iou": args.iou,
        "imgsz": args.imgsz,
        "evaluated_images": evaluated,
        "roi": {
            "enabled": roi.enabled,
            "x_min_ratio": roi.x_min_ratio,
            "x_max_ratio": roi.x_max_ratio,
            "y_min_ratio": roi.y_min_ratio,
            "y_max_ratio": roi.y_max_ratio,
        },
        "temporal_gate": {
            "enabled": bool(args.low_conf_gate_enabled),
            "candidate_min_conf": candidate_min_conf,
            "min_area_px": low_conf_min_area_px,
            "stable_frames": stable_frames,
            "required_history_hits": required_history_hits,
            "match_dist_px": low_conf_match_dist_px,
            "max_frame_gap": max_frame_gap,
            "rescue_class_names": args.rescue_class_names,
            "rescued_low_conf_total": rescued_low_conf_total,
        },
        "sequence_eval": {
            **items_meta,
            "resets_due_sequence": resets_due_sequence,
            "resets_due_gap": resets_due_gap,
        },
        "classes": {},
        "size_buckets_px_area": {
            name: {"min_area": lo, "max_area": hi}
            for name, lo, hi in SIZE_BUCKETS
        },
        "sizes": {},
        "classes_by_size": {},
    }

    print(f"Evaluated images: {evaluated}")
    print("Per-class metrics:")
    for cls_id, class_name in enumerate(CANONICAL_CLASS_NAMES):
        slot = stats.get(cls_id, Counter())
        report["classes"][class_name] = summarize_counter(slot)
        print(
            f"  {class_name:12s} TP={slot.tp:5d} FP={slot.fp:5d} FN={slot.fn:5d} "
            f"P={slot.precision()*100:6.2f}% R={slot.recall()*100:6.2f}%"
        )

    print("\nSize bucket metrics:")
    for bucket, _lo, _hi in SIZE_BUCKETS:
        slot = size_stats.get(bucket, Counter())
        report["sizes"][bucket] = summarize_counter(slot)
        print(
            f"  {bucket:8s} TP={slot.tp:5d} FP={slot.fp:5d} FN={slot.fn:5d} "
            f"P={slot.precision()*100:6.2f}% R={slot.recall()*100:6.2f}%"
        )

    for cls_id, class_name in enumerate(CANONICAL_CLASS_NAMES):
        report["classes_by_size"][class_name] = {}
        for bucket, _lo, _hi in SIZE_BUCKETS:
            slot = class_size_stats.get(cls_id, {}).get(bucket, Counter())
            report["classes_by_size"][class_name][bucket] = summarize_counter(slot)

    if args.out_json:
        out_json = Path(args.out_json)
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"Saved report JSON: {out_json}")


if __name__ == "__main__":
    main()
