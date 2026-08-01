#!/usr/bin/env python3
"""
Delete label lines whose width or height is below a threshold.

Coordinates are normalized (0-1). Default threshold: 0.01 for both w and h.

Usage (dry-run, shows what would be removed):
    python filter_small_boxes.py --dataset-root /path/to/dataset

Actually apply:
    python filter_small_boxes.py --dataset-root /path/to/dataset --apply

Custom threshold (remove if w < 0.005 OR h < 0.008):
    python filter_small_boxes.py --dataset-root /path/to/dataset --min-w 0.005 --min-h 0.008 --apply
"""
import argparse
from pathlib import Path

from dataset_utils import detect_dataset_splits, label_line_to_bbox


def filter_label_file(
    label_path: Path,
    min_w: float,
    min_h: float,
    apply: bool,
) -> tuple[int, int]:
    """Return (total_boxes, removed_boxes). Rewrites file if apply=True."""
    lines_in = label_path.read_text().splitlines()
    kept = []
    removed = 0
    total = 0

    for raw in lines_in:
        line = raw.strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) < 5:
            kept.append(line)
            continue
        try:
            int(parts[0])
        except ValueError:
            kept.append(line)
            continue

        bbox = label_line_to_bbox(parts)
        if bbox is None:
            kept.append(line)
            continue

        total += 1
        _, _, w, h = bbox
        if w < min_w or h < min_h:
            removed += 1
        else:
            kept.append(line)

    if apply and removed > 0:
        label_path.write_text("\n".join(kept) + ("\n" if kept else ""))

    return total, removed


def main():
    parser = argparse.ArgumentParser(description="Filter out small bounding boxes from YOLO TXT labels.")
    parser.add_argument("--dataset-root", required=True, help="Dataset root directory")
    parser.add_argument("--min-w", type=float, default=0.01, help="Min normalized width (default: 0.01)")
    parser.add_argument("--min-h", type=float, default=0.01, help="Min normalized height (default: 0.01)")
    parser.add_argument("--apply", action="store_true", help="Actually rewrite files (default: dry-run only)")
    args = parser.parse_args()

    dataset_root = Path(args.dataset_root)
    split_dirs = detect_dataset_splits(dataset_root)
    if not split_dirs:
        raise SystemExit(f"No supported dataset layout found under: {dataset_root}")

    print(f"Dataset : {dataset_root}")
    print(f"Threshold: w < {args.min_w} OR h < {args.min_h}")
    print(f"Mode    : {'APPLY' if args.apply else 'DRY-RUN (pass --apply to write)'}")
    print("-" * 60)

    total_boxes = 0
    total_removed = 0
    total_files_affected = 0

    for split, (_, label_dir) in sorted(split_dirs.items()):
        split_boxes = 0
        split_removed = 0
        split_files = 0
        for label_path in sorted(label_dir.rglob("*.txt")):
            n_total, n_removed = filter_label_file(label_path, args.min_w, args.min_h, args.apply)
            split_boxes += n_total
            split_removed += n_removed
            if n_removed > 0:
                split_files += 1
                print(f"  [{split}] {label_path.name}  removed {n_removed}/{n_total}")
        print(f"[{split}] {split_removed}/{split_boxes} boxes removed across {split_files} files")
        total_boxes += split_boxes
        total_removed += split_removed
        total_files_affected += split_files

    print("-" * 60)
    print(f"Total: {total_removed}/{total_boxes} boxes removed, {total_files_affected} files affected")
    if not args.apply:
        print("(dry-run — no files changed, re-run with --apply to apply)")


if __name__ == "__main__":
    main()
