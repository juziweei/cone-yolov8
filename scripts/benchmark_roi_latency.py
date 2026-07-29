#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from ultralytics import YOLO

from dataset_utils import detect_dataset_splits
from eval_detection_by_class import find_image_for_stem
from eval_detection_with_roi import RoiConfig, crop_roi, load_pred_boxes, remap_boxes

try:
    import torch
except Exception:  # pragma: no cover - benchmark should still run on CPU-only envs
    torch = None


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Benchmark in-memory inference latency for one ROI/imgsz case on a fixed dataset split."
    )
    p.add_argument("--model", required=True)
    p.add_argument("--dataset-root", required=True)
    p.add_argument("--split", choices=["train", "val", "test"], default="val")
    p.add_argument("--conf", type=float, default=0.25)
    p.add_argument("--imgsz", type=int, default=960)
    p.add_argument("--max-images", type=int, default=0)
    p.add_argument("--warmup-images", type=int, default=20)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--case-name", default="")
    p.add_argument("--dedupe-base-frames", action="store_true")
    p.add_argument("--roi-crop-enabled", action="store_true")
    p.add_argument("--roi-x-min-ratio", type=float, default=0.0)
    p.add_argument("--roi-x-max-ratio", type=float, default=1.0)
    p.add_argument("--roi-y-min-ratio", type=float, default=0.0)
    p.add_argument("--roi-y-max-ratio", type=float, default=1.0)
    p.add_argument("--out-json", required=True)
    return p.parse_args()


def canonical_base_stem(stem: str) -> str:
    base = stem
    if ".rf." in base:
        base = base.split(".rf.", 1)[0]
    return base


def collect_images(
    dataset_root: Path,
    split: str,
    max_images: int,
    dedupe_base_frames: bool,
) -> list[np.ndarray]:
    split_dirs = detect_dataset_splits(dataset_root)
    if split not in split_dirs:
        raise SystemExit(f"split '{split}' not found in dataset: {dataset_root}")
    img_dir, lbl_dir = split_dirs[split]
    label_paths = sorted(lbl_dir.glob("*.txt"))
    if not label_paths:
        raise SystemExit(f"no labels found under {lbl_dir}")

    images: list[np.ndarray] = []
    seen_base_stems: set[str] = set()
    for lp in label_paths:
        base_stem = canonical_base_stem(lp.stem)
        if dedupe_base_frames and base_stem in seen_base_stems:
            continue
        image_path = find_image_for_stem(img_dir, lp.stem)
        if image_path is None:
            continue
        image = cv2.imread(str(image_path))
        if image is None:
            continue
        seen_base_stems.add(base_stem)
        images.append(image)
        if max_images > 0 and len(images) >= max_images:
            break
    if not images:
        raise SystemExit(f"no readable images found for split '{split}' under {dataset_root}")
    return images


def summarize_series(values: list[float]) -> dict[str, float]:
    arr = np.asarray(values, dtype=np.float64)
    return {
        "avg_ms": float(arr.mean()),
        "std_ms": float(arr.std()),
        "p50_ms": float(np.percentile(arr, 50)),
        "p90_ms": float(np.percentile(arr, 90)),
        "p95_ms": float(np.percentile(arr, 95)),
        "min_ms": float(arr.min()),
        "max_ms": float(arr.max()),
    }


def benchmark_case(
    model: YOLO,
    images: list[np.ndarray],
    roi: RoiConfig,
    conf: float,
    imgsz: int,
    warmup_images: int,
    repeats: int,
) -> dict[str, Any]:
    measured_images = list(images)
    warmup_count = min(max(0, warmup_images), len(measured_images))

    crop_ms_all: list[float] = []
    infer_ms_all: list[float] = []
    post_ms_all: list[float] = []
    total_ms_all: list[float] = []
    detection_counts_all: list[int] = []
    per_repeat: list[dict[str, Any]] = []

    def maybe_sync_cuda() -> None:
        if torch is None:
            return
        if torch.cuda.is_available():
            torch.cuda.synchronize()

    for repeat_idx in range(repeats):
        for image in measured_images[:warmup_count]:
            infer_image, _ = crop_roi(image, roi)
            model(infer_image, conf=conf, imgsz=imgsz, verbose=False)[0]
        maybe_sync_cuda()

        repeat_crop_ms: list[float] = []
        repeat_infer_ms: list[float] = []
        repeat_post_ms: list[float] = []
        repeat_total_ms: list[float] = []
        repeat_detection_counts: list[int] = []

        for image in measured_images:
            t0 = time.perf_counter()
            infer_image, bounds = crop_roi(image, roi)
            t1 = time.perf_counter()
            maybe_sync_cuda()
            result = model(infer_image, conf=conf, imgsz=imgsz, verbose=False)[0]
            maybe_sync_cuda()
            t2 = time.perf_counter()
            pred_by_cls = load_pred_boxes(result, conf)
            pred_by_cls = remap_boxes(pred_by_cls, bounds)
            t3 = time.perf_counter()

            crop_ms = (t1 - t0) * 1000.0
            infer_ms = (t2 - t1) * 1000.0
            post_ms = (t3 - t2) * 1000.0
            total_ms = (t3 - t0) * 1000.0
            detection_count = sum(len(items) for items in pred_by_cls.values())

            repeat_crop_ms.append(crop_ms)
            repeat_infer_ms.append(infer_ms)
            repeat_post_ms.append(post_ms)
            repeat_total_ms.append(total_ms)
            repeat_detection_counts.append(detection_count)

        crop_ms_all.extend(repeat_crop_ms)
        infer_ms_all.extend(repeat_infer_ms)
        post_ms_all.extend(repeat_post_ms)
        total_ms_all.extend(repeat_total_ms)
        detection_counts_all.extend(repeat_detection_counts)
        per_repeat.append(
            {
                "repeat_index": repeat_idx + 1,
                "measured_images": len(measured_images),
                "crop": summarize_series(repeat_crop_ms),
                "infer": summarize_series(repeat_infer_ms),
                "post": summarize_series(repeat_post_ms),
                "total": summarize_series(repeat_total_ms),
                "avg_detections_per_image": float(statistics.mean(repeat_detection_counts)),
            }
        )

    total_summary = summarize_series(total_ms_all)
    return {
        "measured_images_per_repeat": len(measured_images),
        "warmup_images": warmup_count,
        "repeats": repeats,
        "avg_detections_per_image": float(statistics.mean(detection_counts_all)),
        "crop": summarize_series(crop_ms_all),
        "infer": summarize_series(infer_ms_all),
        "post": summarize_series(post_ms_all),
        "total": total_summary,
        "estimated_fps_from_avg_total": float(1000.0 / total_summary["avg_ms"]) if total_summary["avg_ms"] > 0 else 0.0,
        "per_repeat": per_repeat,
    }


def main() -> None:
    args = parse_args()
    dataset_root = Path(args.dataset_root)
    model_path = Path(args.model)
    if not dataset_root.exists():
        raise SystemExit(f"dataset root not found: {dataset_root}")
    if not model_path.exists():
        raise SystemExit(f"model not found: {model_path}")

    images = collect_images(
        dataset_root=dataset_root,
        split=args.split,
        max_images=args.max_images,
        dedupe_base_frames=bool(args.dedupe_base_frames),
    )
    roi = RoiConfig(
        enabled=bool(args.roi_crop_enabled),
        x_min_ratio=args.roi_x_min_ratio,
        x_max_ratio=args.roi_x_max_ratio,
        y_min_ratio=args.roi_y_min_ratio,
        y_max_ratio=args.roi_y_max_ratio,
    )
    model = YOLO(str(model_path))
    summary = benchmark_case(
        model=model,
        images=images,
        roi=roi,
        conf=args.conf,
        imgsz=args.imgsz,
        warmup_images=args.warmup_images,
        repeats=max(1, args.repeats),
    )

    report = {
        "case_name": args.case_name,
        "model": str(model_path),
        "dataset_root": str(dataset_root),
        "split": args.split,
        "conf": args.conf,
        "imgsz": args.imgsz,
        "dedupe_base_frames": bool(args.dedupe_base_frames),
        "roi": {
            "enabled": roi.enabled,
            "x_min_ratio": roi.x_min_ratio,
            "x_max_ratio": roi.x_max_ratio,
            "y_min_ratio": roi.y_min_ratio,
            "y_max_ratio": roi.y_max_ratio,
        },
        "summary": summary,
        "notes": [
            "Benchmark preloads images into memory and excludes disk I/O.",
            "Measured stages are ROI crop, YOLO forward call, and prediction remap/post-processing.",
            "ROS publish/subscription overhead is not included in this offline benchmark.",
        ],
    }
    out_json = Path(args.out_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[benchmark_roi_latency] saved report: {out_json}")
    print(
        "[benchmark_roi_latency] "
        f"case={args.case_name or 'unnamed'} imgs={summary['measured_images_per_repeat']} "
        f"avg_total={summary['total']['avg_ms']:.2f} ms "
        f"p95_total={summary['total']['p95_ms']:.2f} ms "
        f"fps={summary['estimated_fps_from_avg_total']:.2f}"
    )


if __name__ == "__main__":
    main()
