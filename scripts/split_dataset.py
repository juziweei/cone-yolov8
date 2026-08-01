#!/usr/bin/env python3
import argparse
import hashlib
import os
import random
import shutil
from datetime import datetime
from pathlib import Path

import yaml

from dataset_utils import (
    CANONICAL_CLASS_NAMES,
    bbox_is_reasonable,
    canonical_yaml_text,
    class_name_to_id,
    detect_dataset_splits,
    label_line_to_bbox,
    sample_group_key,
)


ROOT = Path(__file__).resolve().parents[1]


IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def _timestamped_name(prefix: str) -> str:
    cleaned = "_".join(str(prefix).strip().split()) or "cone_split"
    return f"{cleaned}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"


def _link_file(src: Path, dst: Path, mode: str):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        return
    src = src.resolve()
    if mode == "symlink":
        os.symlink(src, dst)
    elif mode == "hardlink":
        os.link(src, dst)
    else:
        shutil.copy2(src, dst)


def _assign_split(group_key: str, val_ratio: float, split_mode: str, rng: random.Random) -> str:
    if split_mode == "random":
        return "val" if rng.random() < val_ratio else "train"
    value = int(hashlib.md5(group_key.encode("utf-8")).hexdigest()[:8], 16) / 0xFFFFFFFF
    return "val" if value < val_ratio else "train"


def _balanced_group_assignments(
    group_stats: dict[str, list[int]], val_ratio: float, seed: int
) -> dict[str, str]:
    """Choose whole groups while keeping sample and class ratios near val_ratio."""
    if not 0.0 < val_ratio < 1.0:
        raise ValueError("val_ratio must be between 0 and 1")
    if len(group_stats) < 2:
        raise ValueError("balanced splitting requires at least two groups")

    keys = sorted(group_stats)
    vector_size = len(next(iter(group_stats.values())))
    totals = [sum(group_stats[key][idx] for key in keys) for idx in range(vector_size)]
    targets = [total * val_ratio for total in totals]

    def score(selected: set[str]) -> float:
        if not selected or len(selected) == len(keys):
            return float("inf")
        val_counts = [sum(group_stats[key][idx] for key in selected) for idx in range(vector_size)]
        result = 0.0
        for idx, (actual, target, total) in enumerate(zip(val_counts, targets, totals)):
            if total == 0:
                continue
            relative_error = (actual - target) / max(target, 1.0)
            weight = 2.0 if idx == 0 else 1.0
            result += weight * relative_error * relative_error
        return result

    rng = random.Random(seed)
    hash_selected = {
        key
        for key in keys
        if _assign_split(key, val_ratio, "hash", rng) == "val"
    }
    best_selected = hash_selected
    best_score = score(best_selected)

    # Multiple deterministic random starts avoid a locally good split that
    # accidentally puts most examples of a rare class in validation.
    for _ in range(max(4096, len(keys) * 128)):
        selected = {key for key in keys if rng.random() < val_ratio}
        candidate_score = score(selected)
        if candidate_score < best_score:
            best_selected = selected
            best_score = candidate_score

    # Finish with single-group hill climbing. Whole groups remain indivisible.
    while True:
        improved_selected = best_selected
        improved_score = best_score
        for key in keys:
            candidate = set(best_selected)
            if key in candidate:
                candidate.remove(key)
            else:
                candidate.add(key)
            candidate_score = score(candidate)
            if candidate_score + 1e-12 < improved_score:
                improved_selected = candidate
                improved_score = candidate_score
        if improved_score + 1e-12 >= best_score:
            break
        best_selected = improved_selected
        best_score = improved_score

    return {key: ("val" if key in best_selected else "train") for key in keys}


def _collect_samples(dataset_root: Path):
    split_dirs = detect_dataset_splits(dataset_root)
    if not split_dirs:
        raise SystemExit(f"Unsupported dataset layout: {dataset_root}")

    samples = []
    for _, (img_dir, lbl_dir) in split_dirs.items():
        for label_path in sorted(lbl_dir.rglob("*.txt")):
            stem = label_path.stem
            image_path = None
            for ext in IMG_EXTS:
                cand = img_dir / f"{stem}{ext}"
                if cand.exists():
                    image_path = cand
                    break
            if image_path is None:
                continue
            samples.append((image_path, label_path))
    if not samples:
        raise SystemExit(f"No labeled samples found in {dataset_root}")
    return samples


def _load_name_map(dataset_root: Path) -> dict[int, int]:
    for yaml_name in ("data.yaml", "cone.yaml"):
        yaml_path = dataset_root / yaml_name
        if not yaml_path.exists():
            continue
        with yaml_path.open() as f:
            data = yaml.safe_load(f) or {}
        names = data.get("names", {})
        if isinstance(names, list):
            source_names = {idx: name for idx, name in enumerate(names)}
        elif isinstance(names, dict):
            source_names = {int(idx): name for idx, name in names.items()}
        else:
            source_names = {}

        name_map: dict[int, int] = {}
        for src_id, src_name in source_names.items():
            dst_id = class_name_to_id(src_name)
            if dst_id is not None:
                name_map[int(src_id)] = dst_id
        if name_map:
            return name_map
    return {idx: idx for idx in range(len(CANONICAL_CLASS_NAMES))}


def _normalize_label_file(src: Path, dst: Path, max_box_size: float, class_id_map: dict[int, int]):
    out_lines = []
    for raw_line in src.read_text().splitlines():
        line = raw_line.strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) < 5:
            continue
        try:
            cls_id = int(parts[0])
        except ValueError:
            continue
        mapped_cls_id = class_id_map.get(cls_id)
        if mapped_cls_id is None:
            continue
        bbox = label_line_to_bbox(parts)
        if bbox is None:
            continue
        x, y, w, h = bbox
        if not bbox_is_reasonable(x, y, w, h, max_size=max_box_size):
            continue
        out_lines.append(f"{mapped_cls_id} {x:.6f} {y:.6f} {w:.6f} {h:.6f}")
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text("\n".join(out_lines) + ("\n" if out_lines else ""))
    return len(out_lines)


def parse_args():
    parser = argparse.ArgumentParser(description="Re-split a labeled cone dataset by bag/time chunks.")
    parser.add_argument("--src", required=True, help="Source dataset root")
    parser.add_argument("--out-root", default="", help="Exact output dataset root")
    parser.add_argument("--dataset-name", default="cone_split", help="Output dataset prefix under data/")
    parser.add_argument("--val-ratio", type=float, default=0.2, help="Validation split ratio")
    parser.add_argument(
        "--split-mode",
        choices=["balanced", "hash", "random"],
        default="balanced",
        help="balanced keeps whole frame groups and also balances class counts",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed for random split mode")
    parser.add_argument("--group-chunk-size", type=int, default=50, help="Frames per time chunk within the same bag")
    parser.add_argument("--link-mode", choices=["symlink", "hardlink", "copy"], default="copy")
    parser.add_argument("--max-box-size", type=float, default=0.35, help="Drop normalized boxes with width/height larger than this threshold")
    return parser.parse_args()


def main():
    args = parse_args()
    src_root = Path(args.src)
    if not src_root.exists():
        raise SystemExit(f"Source dataset not found: {src_root}")

    out_root = Path(args.out_root) if args.out_root else ROOT / "data" / _timestamped_name(args.dataset_name)
    if out_root.exists() and any(out_root.iterdir()):
        raise SystemExit(f"Output dataset already exists and is not empty: {out_root}")

    rng = random.Random(args.seed)
    samples = _collect_samples(src_root)
    class_id_map = _load_name_map(src_root)

    img_train_dir = out_root / "images/train"
    img_val_dir = out_root / "images/val"
    lbl_train_dir = out_root / "labels/train"
    lbl_val_dir = out_root / "labels/val"
    for path in (img_train_dir, img_val_dir, lbl_train_dir, lbl_val_dir):
        path.mkdir(parents=True, exist_ok=True)

    grouped_samples = {}
    for image_path, label_path in samples:
        group_key = sample_group_key(label_path.stem, args.group_chunk_size)
        grouped_samples.setdefault(group_key, []).append((image_path, label_path))

    group_stats = {}
    if args.split_mode == "balanced":
        for group_key, group_samples in grouped_samples.items():
            vector = [len(group_samples)] + [0] * len(CANONICAL_CLASS_NAMES)
            for _, label_path in group_samples:
                for raw_line in label_path.read_text().splitlines():
                    parts = raw_line.strip().split()
                    if len(parts) < 5:
                        continue
                    try:
                        src_cls_id = int(parts[0])
                    except ValueError:
                        continue
                    mapped_cls_id = class_id_map.get(src_cls_id)
                    bbox = label_line_to_bbox(parts)
                    if mapped_cls_id is None or bbox is None:
                        continue
                    if bbox_is_reasonable(*bbox, max_size=args.max_box_size):
                        vector[mapped_cls_id + 1] += 1
            group_stats[group_key] = vector
        group_assignments = _balanced_group_assignments(group_stats, args.val_ratio, args.seed)
    else:
        group_assignments = {
            group_key: _assign_split(group_key, args.val_ratio, args.split_mode, rng)
            for group_key in grouped_samples
        }

    stats = {"train": 0, "val": 0}
    class_stats = {
        "train": [0] * len(CANONICAL_CLASS_NAMES),
        "val": [0] * len(CANONICAL_CLASS_NAMES),
    }
    boxes_written = 0
    empty_labels = 0
    for group_key, group_samples in grouped_samples.items():
        split = group_assignments[group_key]
        for image_path, label_path in group_samples:
            img_dst_dir = img_val_dir if split == "val" else img_train_dir
            lbl_dst_dir = lbl_val_dir if split == "val" else lbl_train_dir
            _link_file(image_path, img_dst_dir / image_path.name, args.link_mode)
            label_dst = lbl_dst_dir / label_path.name
            written = _normalize_label_file(
                label_path, label_dst, args.max_box_size, class_id_map
            )
            boxes_written += written
            if written == 0:
                empty_labels += 1
            else:
                for line in label_dst.read_text().splitlines():
                    class_stats[split][int(line.split()[0])] += 1
            stats[split] += 1

    cone_yaml = out_root / "cone.yaml"
    # Omit an absolute root so the dataset directory can be copied between
    # Windows and Linux without rewriting cone.yaml.
    cone_yaml.write_text(canonical_yaml_text(train="images/train", val="images/val"))

    print(f"Source dataset: {src_root}")
    print(f"Output dataset: {out_root}")
    print(f"Train samples: {stats['train']}")
    print(f"Val samples: {stats['val']}")
    print(f"Group count: {len(grouped_samples)}")
    print(f"Boxes written: {boxes_written}")
    print(f"Empty labels after filtering: {empty_labels}")
    print(f"Train class counts: {class_stats['train']}")
    print(f"Val class counts: {class_stats['val']}")
    print(f"Dataset yaml: {cone_yaml}")


if __name__ == "__main__":
    main()
