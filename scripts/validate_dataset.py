#!/usr/bin/env python3
import argparse
from pathlib import Path

from dataset_utils import CANONICAL_CLASS_NAMES, detect_dataset_splits, find_datasets, label_line_to_bbox

IMG_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")

def find_image_for_label(img_dir: Path, stem: str) -> Path | None:
    for ext in IMG_EXTS:
        cand = img_dir / f"{stem}{ext}"
        if cand.exists():
            return cand
    return None


def validate_dataset(dataset_root: Path, num_classes: int, max_errors: int):
    stats = {i: 0 for i in range(num_classes)}
    errors = []
    empty_labels = 0
    bad_lines = 0
    out_of_bounds = 0
    bad_class = 0
    missing_images = 0
    total_boxes = 0
    total_labels = 0

    split_dirs = detect_dataset_splits(dataset_root)
    if not split_dirs:
        raise SystemExit(f"Unsupported dataset layout: {dataset_root}")

    for split in ("train", "val", "test"):
        dirs = split_dirs.get(split)
        if dirs is None:
            continue
        img_dir, label_dir = dirs
        for label_path in sorted(label_dir.rglob("*.txt")):
            total_labels += 1
            if label_path.stat().st_size == 0:
                empty_labels += 1
                continue
            image_path = find_image_for_label(img_dir, label_path.stem)
            if image_path is None:
                missing_images += 1
            with label_path.open() as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    parts = line.split()
                    if len(parts) < 5:
                        bad_lines += 1
                        if len(errors) < max_errors:
                            errors.append(f"{label_path}: invalid line '{line}'")
                        continue
                    try:
                        cls_id = int(parts[0])
                    except ValueError:
                        bad_lines += 1
                        if len(errors) < max_errors:
                            errors.append(f"{label_path}: invalid numbers '{line}'")
                        continue
                    bbox = label_line_to_bbox(parts)
                    if bbox is None:
                        bad_lines += 1
                        if len(errors) < max_errors:
                            errors.append(f"{label_path}: unsupported label format '{line}'")
                        continue
                    x, y, w, h = bbox
                    total_boxes += 1
                    if not (0 <= cls_id < num_classes):
                        bad_class += 1
                        if len(errors) < max_errors:
                            errors.append(f"{label_path}: class id out of range: {cls_id}")
                        continue
                    stats[cls_id] += 1
                    if not (0.0 <= x <= 1.0 and 0.0 <= y <= 1.0 and 0.0 < w <= 1.0 and 0.0 < h <= 1.0):
                        out_of_bounds += 1
                        if len(errors) < max_errors:
                            errors.append(f"{label_path}: bbox out of bounds '{line}'")

    print(f"Dataset: {dataset_root}")
    print(f"Labels: {total_labels}  Boxes: {total_boxes}")
    print(f"Empty labels: {empty_labels}")
    print(f"Missing images: {missing_images}")
    print(f"Bad lines: {bad_lines}")
    print(f"Bad class ids: {bad_class}")
    print(f"Out-of-bounds bboxes: {out_of_bounds}")
    print("Class distribution:")
    for k in range(num_classes):
        print(f"  {k}: {stats[k]}")
    if errors:
        print("\nSample errors:")
        for e in errors:
            print(f"  {e}")
    print("-" * 60)


def main():
    parser = argparse.ArgumentParser(description="Validate YOLO dataset labels")
    parser.add_argument("--dataset-root", default="", help="Dataset root with images/ and labels/")
    parser.add_argument("--data-root", default="", help="Root containing multiple datasets")
    parser.add_argument("--num-classes", type=int, default=len(CANONICAL_CLASS_NAMES), help="Number of classes")
    parser.add_argument("--max-errors", type=int, default=20, help="Max error lines to print")
    args = parser.parse_args()

    if args.dataset_root:
        validate_dataset(Path(args.dataset_root), args.num_classes, args.max_errors)
        return

    if args.data_root:
        data_root = Path(args.data_root)
        datasets = find_datasets(data_root)
        if not datasets:
            raise SystemExit(f"No datasets found under {data_root}")
        for ds in datasets:
            validate_dataset(ds, args.num_classes, args.max_errors)
        return

    raise SystemExit("Provide --dataset-root or --data-root")


if __name__ == "__main__":
    main()
