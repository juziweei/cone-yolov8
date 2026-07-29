#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import os
import re
import shutil
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np


IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


@dataclass
class FrameStats:
    image_path: Path
    order_index: int
    group_prefix: str
    frame_number: int | None
    width: int
    height: int
    brightness_mean: float
    saturation_mean: float
    value_mean: float
    sharpness_laplacian: float
    entropy: float
    edge_density: float
    prev_frame_delta: float
    dhash: int
    grayscale_like: bool
    mean_abs_bg: float
    mean_abs_gr: float
    score: float
    reasons: list[str] = field(default_factory=list)
    selected: bool = False
    selection_bucket: str = ""


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=(
            "Select diverse raw rosbag frames for Roboflow manual labeling. "
            "This script does not run detection, write labels, or pseudo-label images."
        )
    )
    p.add_argument("--input-dir", required=True, help="Directory containing extracted raw images")
    p.add_argument("--output-dir", default="", help="Optional directory to copy/symlink selected images")
    p.add_argument("--output-csv", default="", help="All-frame scoring CSV path")
    p.add_argument("--selected-csv", default="", help="Selected-frame manifest CSV path")
    p.add_argument("--top-k", type=int, default=500, help="Maximum selected images")
    p.add_argument("--copy-mode", choices=["copy", "symlink"], default="copy")
    p.add_argument("--max-images", type=int, default=0, help="Score at most N images, 0 means all")
    p.add_argument("--log-every", type=int, default=200)
    p.add_argument("--min-hash-distance", type=int, default=6, help="Minimum dHash Hamming distance between selected frames")
    p.add_argument("--min-frame-gap", type=int, default=2, help="Minimum numeric frame gap within the same bag prefix")
    p.add_argument("--hard-lighting-ratio", type=float, default=0.40, help="Target share for low-saturation/dark/overexposed frames")
    p.add_argument("--scene-change-ratio", type=float, default=0.20, help="Target share for scene-change/diversity frames")
    p.add_argument("--low-saturation", type=float, default=55.0)
    p.add_argument("--dark-value", type=float, default=90.0)
    p.add_argument("--bright-value", type=float, default=190.0)
    p.add_argument("--scene-change-delta", type=float, default=8.0)
    p.add_argument("--min-usable-sharpness", type=float, default=18.0)
    return p.parse_args()


def iter_images(input_dir: Path) -> list[Path]:
    return sorted(p for p in input_dir.iterdir() if p.is_file() and p.suffix.lower() in IMG_EXTS)


def split_frame_id(stem: str) -> tuple[str, int | None]:
    if ".rf." in stem:
        stem = stem.split(".rf.", 1)[0]
    if stem.endswith("_jpg"):
        stem = stem[:-4]

    match = re.match(r"^(.*)_(\d+)$", stem)
    if not match:
        return stem, None
    prefix, number = match.groups()
    try:
        return prefix, int(number)
    except ValueError:
        return prefix, None


def dhash(gray: np.ndarray, hash_size: int = 8) -> int:
    small = cv2.resize(gray, (hash_size + 1, hash_size), interpolation=cv2.INTER_AREA)
    diff = small[:, 1:] > small[:, :-1]
    value = 0
    for bit in diff.flatten():
        value = (value << 1) | int(bit)
    return value


def hamming_distance(a: int, b: int) -> int:
    return int((a ^ b).bit_count())


def entropy(gray: np.ndarray) -> float:
    hist = cv2.calcHist([gray], [0], None, [256], [0, 256]).ravel()
    prob = hist / max(float(hist.sum()), 1.0)
    prob = prob[prob > 0]
    return float(-(prob * np.log2(prob)).sum())


def edge_density(gray: np.ndarray) -> float:
    edges = cv2.Canny(gray, 80, 160)
    return float(np.count_nonzero(edges)) / max(float(edges.size), 1.0)


def mean_abs_delta(prev_gray_small: np.ndarray | None, gray: np.ndarray) -> tuple[float, np.ndarray]:
    small = cv2.resize(gray, (160, 90), interpolation=cv2.INTER_AREA)
    if prev_gray_small is None:
        return 999.0, small
    delta = cv2.absdiff(prev_gray_small, small)
    return float(delta.mean()), small


def grayscale_like_image(image_bgr: np.ndarray) -> tuple[bool, float, float]:
    b, g, r = cv2.split(image_bgr)
    mean_abs_bg = float(np.abs(b.astype(np.int16) - g.astype(np.int16)).mean())
    mean_abs_gr = float(np.abs(g.astype(np.int16) - r.astype(np.int16)).mean())
    is_gray = bool(np.array_equal(b, g) and np.array_equal(g, r))
    if is_gray:
        return True, mean_abs_bg, mean_abs_gr
    if mean_abs_bg < 0.6 and mean_abs_gr < 0.6:
        return True, mean_abs_bg, mean_abs_gr
    return False, mean_abs_bg, mean_abs_gr


def score_frame(
    *,
    saturation_mean: float,
    value_mean: float,
    sharpness_laplacian: float,
    frame_delta: float,
    entropy_value: float,
    edge_density_value: float,
    grayscale_like: bool,
    args: argparse.Namespace,
) -> tuple[float, list[str]]:
    score = 0.0
    reasons: list[str] = []

    if grayscale_like:
        score -= 2.5
        reasons.append("grayscale_source")
    elif saturation_mean <= args.low_saturation:
        score += 2.2 + min(1.0, (args.low_saturation - saturation_mean) / max(args.low_saturation, 1.0))
        reasons.append("low_saturation")
    if value_mean <= args.dark_value:
        score += 1.2 + min(1.0, (args.dark_value - value_mean) / max(args.dark_value, 1.0))
        reasons.append("dark")
    if value_mean >= args.bright_value:
        score += 0.9 + min(1.0, (value_mean - args.bright_value) / max(255.0 - args.bright_value, 1.0))
        reasons.append("bright")

    if frame_delta >= args.scene_change_delta:
        score += 1.5 + min(1.0, frame_delta / 35.0)
        reasons.append("scene_change")
    elif frame_delta < 1.4:
        score -= 1.0
        reasons.append("near_duplicate_motion")

    if sharpness_laplacian < args.min_usable_sharpness:
        score -= 1.4
        reasons.append("very_blurry")
    elif sharpness_laplacian < args.min_usable_sharpness * 2.0:
        score += 0.2
        reasons.append("slightly_blurry")
    else:
        score += 0.5
        reasons.append("sharp_enough")

    if entropy_value >= 6.2:
        score += 0.5
        reasons.append("high_texture")
    elif entropy_value < 4.0:
        score -= 0.5
        reasons.append("low_texture")

    if edge_density_value >= 0.06:
        score += 0.35
        reasons.append("structured_scene")

    if not reasons:
        reasons.append("normal")
    return score, reasons


def analyze_images(image_paths: list[Path], args: argparse.Namespace) -> list[FrameStats]:
    rows: list[FrameStats] = []
    prev_gray_small: np.ndarray | None = None

    for idx, image_path in enumerate(image_paths, start=1):
        image = cv2.imread(str(image_path))
        if image is None:
            continue

        h, w = image.shape[:2]
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        _, s, v = cv2.split(hsv)
        is_grayscale_like, mean_abs_bg, mean_abs_gr = grayscale_like_image(image)

        frame_delta, prev_gray_small = mean_abs_delta(prev_gray_small, gray)
        sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        ent = entropy(gray)
        edges = edge_density(gray)
        sat_mean = float(s.mean())
        val_mean = float(v.mean())
        bright_mean = float(gray.mean())
        score, reasons = score_frame(
            saturation_mean=sat_mean,
            value_mean=val_mean,
            sharpness_laplacian=sharpness,
            frame_delta=frame_delta,
            entropy_value=ent,
            edge_density_value=edges,
            grayscale_like=is_grayscale_like,
            args=args,
        )
        prefix, frame_number = split_frame_id(image_path.stem)

        rows.append(
            FrameStats(
                image_path=image_path,
                order_index=idx,
                group_prefix=prefix,
                frame_number=frame_number,
                width=w,
                height=h,
                brightness_mean=bright_mean,
                saturation_mean=sat_mean,
                value_mean=val_mean,
                sharpness_laplacian=sharpness,
                entropy=ent,
                edge_density=edges,
                prev_frame_delta=frame_delta,
                dhash=dhash(gray),
                grayscale_like=is_grayscale_like,
                mean_abs_bg=mean_abs_bg,
                mean_abs_gr=mean_abs_gr,
                score=score,
                reasons=reasons,
            )
        )

        if args.log_every > 0 and idx % args.log_every == 0:
            print(f"[select_roboflow_candidates] scored={idx}/{len(image_paths)}")

    return rows


def frame_too_close(a: FrameStats, b: FrameStats, min_frame_gap: int) -> bool:
    if min_frame_gap <= 0:
        return False
    if a.group_prefix != b.group_prefix:
        return False
    if a.frame_number is None or b.frame_number is None:
        return False
    return abs(a.frame_number - b.frame_number) < min_frame_gap


def can_select(row: FrameStats, selected: list[FrameStats], min_hash_distance: int, min_frame_gap: int) -> bool:
    for chosen in selected:
        if frame_too_close(row, chosen, min_frame_gap):
            return False
        if min_hash_distance > 0 and hamming_distance(row.dhash, chosen.dhash) < min_hash_distance:
            return False
    return True


def select_from_bucket(
    candidates: list[FrameStats],
    selected: list[FrameStats],
    selected_ids: set[Path],
    target_count: int,
    bucket: str,
    args: argparse.Namespace,
    *,
    relaxed: bool = False,
) -> None:
    if target_count <= 0:
        return

    hash_distance = max(0, args.min_hash_distance // 2) if relaxed else args.min_hash_distance
    frame_gap = max(0, args.min_frame_gap // 2) if relaxed else args.min_frame_gap
    for row in candidates:
        if len(selected) >= target_count:
            return
        if row.image_path in selected_ids:
            continue
        if not can_select(row, selected, hash_distance, frame_gap):
            continue
        row.selected = True
        row.selection_bucket = bucket if not relaxed else f"{bucket}_relaxed"
        selected.append(row)
        selected_ids.add(row.image_path)


def select_candidates(rows: list[FrameStats], args: argparse.Namespace) -> list[FrameStats]:
    if args.top_k <= 0:
        return []

    ranked = sorted(rows, key=lambda row: (-row.score, row.image_path.name))
    hard_rows = [r for r in ranked if {"low_saturation", "dark", "bright"} & set(r.reasons)]
    scene_rows = [r for r in ranked if "scene_change" in r.reasons]

    selected: list[FrameStats] = []
    selected_ids: set[Path] = set()
    hard_target = min(args.top_k, max(0, round(args.top_k * args.hard_lighting_ratio)))
    scene_target = min(args.top_k, hard_target + max(0, round(args.top_k * args.scene_change_ratio)))

    select_from_bucket(hard_rows, selected, selected_ids, hard_target, "hard_lighting", args)
    select_from_bucket(scene_rows, selected, selected_ids, scene_target, "scene_change", args)
    select_from_bucket(ranked, selected, selected_ids, args.top_k, "diverse_fill", args)

    if len(selected) < args.top_k:
        select_from_bucket(hard_rows, selected, selected_ids, args.top_k, "hard_lighting", args, relaxed=True)
        select_from_bucket(scene_rows, selected, selected_ids, args.top_k, "scene_change", args, relaxed=True)
        select_from_bucket(ranked, selected, selected_ids, args.top_k, "diverse_fill", args, relaxed=True)

    if len(selected) < args.top_k:
        for row in ranked:
            if len(selected) >= args.top_k:
                break
            if row.image_path in selected_ids:
                continue
            row.selected = True
            row.selection_bucket = "last_resort_fill"
            selected.append(row)
            selected_ids.add(row.image_path)

    return selected


def row_to_csv(row: FrameStats) -> dict[str, str]:
    return {
        "selected": "1" if row.selected else "0",
        "selection_bucket": row.selection_bucket,
        "score": f"{row.score:.6f}",
        "image_path": str(row.image_path),
        "image_name": row.image_path.name,
        "order_index": str(row.order_index),
        "group_prefix": row.group_prefix,
        "frame_number": "" if row.frame_number is None else str(row.frame_number),
        "width": str(row.width),
        "height": str(row.height),
        "brightness_mean": f"{row.brightness_mean:.3f}",
        "saturation_mean": f"{row.saturation_mean:.3f}",
        "value_mean": f"{row.value_mean:.3f}",
        "sharpness_laplacian": f"{row.sharpness_laplacian:.3f}",
        "entropy": f"{row.entropy:.3f}",
        "edge_density": f"{row.edge_density:.6f}",
        "prev_frame_delta": f"{row.prev_frame_delta:.3f}",
        "grayscale_like": "1" if row.grayscale_like else "0",
        "mean_abs_bg": f"{row.mean_abs_bg:.3f}",
        "mean_abs_gr": f"{row.mean_abs_gr:.3f}",
        "dhash_hex": f"{row.dhash:016x}",
        "reasons": "|".join(row.reasons),
    }


def write_csv(path: Path, rows: list[FrameStats]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(row_to_csv(rows[0]).keys()) if rows else [
        "selected",
        "selection_bucket",
        "score",
        "image_path",
        "image_name",
        "order_index",
        "group_prefix",
        "frame_number",
        "width",
        "height",
        "brightness_mean",
        "saturation_mean",
        "value_mean",
        "sharpness_laplacian",
        "entropy",
        "edge_density",
        "prev_frame_delta",
        "grayscale_like",
        "mean_abs_bg",
        "mean_abs_gr",
        "dhash_hex",
        "reasons",
    ]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row_to_csv(row))


def materialize(selected: list[FrameStats], output_dir: Path, mode: str) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    for row in selected:
        dst = output_dir / row.image_path.name
        if dst.exists():
            continue
        if mode == "symlink":
            os.symlink(row.image_path, dst)
        else:
            shutil.copy2(row.image_path, dst)


def print_summary(rows: list[FrameStats], selected: list[FrameStats], output_csv: Path, selected_csv: Path, output_dir: Path | None) -> None:
    reason_counts: dict[str, int] = {}
    bucket_counts: dict[str, int] = {}
    grayscale_count = 0
    for row in selected:
        bucket_counts[row.selection_bucket] = bucket_counts.get(row.selection_bucket, 0) + 1
        if row.grayscale_like:
            grayscale_count += 1
        for reason in row.reasons:
            reason_counts[reason] = reason_counts.get(reason, 0) + 1

    grayscale_total = sum(1 for row in rows if row.grayscale_like)
    print(f"[select_roboflow_candidates] scored_frames={len(rows)}")
    print(f"[select_roboflow_candidates] selected_frames={len(selected)}")
    print(f"[select_roboflow_candidates] grayscale_like_frames={grayscale_total}")
    print(f"[select_roboflow_candidates] all_frame_csv={output_csv}")
    print(f"[select_roboflow_candidates] selected_csv={selected_csv}")
    if output_dir is not None:
        print(f"[select_roboflow_candidates] selected_images={output_dir}")
    if grayscale_total > 0:
        print(
            "[select_roboflow_candidates] warning: grayscale-like frames detected. "
            "Do not use these as the main source for color-labeled BLUE/RED/YELLOW annotation."
        )
    if bucket_counts:
        print("[select_roboflow_candidates] bucket_counts:")
        for key, value in sorted(bucket_counts.items()):
            print(f"  {key}: {value}")
    if reason_counts:
        print("[select_roboflow_candidates] selected_reason_counts:")
        for key, value in sorted(reason_counts.items(), key=lambda item: (-item[1], item[0])):
            print(f"  {key}: {value}")


def main() -> None:
    args = parse_args()
    input_dir = Path(args.input_dir)
    if not input_dir.exists():
        raise SystemExit(f"Input directory not found: {input_dir}")
    image_paths = iter_images(input_dir)
    if args.max_images > 0:
        image_paths = image_paths[: args.max_images]
    if not image_paths:
        raise SystemExit(f"No images found under: {input_dir}")

    output_csv = Path(args.output_csv) if args.output_csv else input_dir.parent / "roboflow_candidate_scores.csv"
    selected_csv = Path(args.selected_csv) if args.selected_csv else input_dir.parent / "roboflow_selected_manifest.csv"

    rows = analyze_images(image_paths, args)
    selected = select_candidates(rows, args)
    rows_for_report = sorted(rows, key=lambda row: (-int(row.selected), -row.score, row.image_path.name))

    write_csv(output_csv, rows_for_report)
    write_csv(selected_csv, selected)

    output_dir = Path(args.output_dir) if args.output_dir else None
    if output_dir is not None:
        materialize(selected, output_dir, args.copy_mode)

    print_summary(rows, selected, output_csv, selected_csv, output_dir)


if __name__ == "__main__":
    main()
