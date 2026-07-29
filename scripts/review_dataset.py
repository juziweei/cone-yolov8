#!/usr/bin/env python3
import argparse
from pathlib import Path

from dataset_utils import CANONICAL_CLASS_NAMES, detect_dataset_splits, label_line_to_bbox


IMG_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")


def find_image_for_label(img_dir: Path, stem: str) -> Path | None:
    for ext in IMG_EXTS:
        cand = img_dir / f"{stem}{ext}"
        if cand.exists():
            return cand
    return None


def suspicious_reasons(cls_id: int, x: float, y: float, w: float, h: float, large_box: float) -> list[str]:
    reasons = []
    if w > large_box or h > large_box:
        reasons.append(f"large_box({w:.3f},{h:.3f})")
    if x < 0.02 or x > 0.98 or y < 0.02 or y > 0.98:
        reasons.append(f"near_edge({x:.3f},{y:.3f})")
    if cls_id == 2 and h < 0.02:
        reasons.append(f"yellow_big_too_short({h:.3f})")
    if cls_id == 3 and h > 0.10:
        reasons.append(f"yellow_small_too_tall({h:.3f})")
    if cls_id in (0, 1) and (w > 0.05 or h > 0.12):
        reasons.append(f"color_cone_too_large({w:.3f},{h:.3f})")
    return reasons


def review_dataset(dataset_root: Path, large_box: float, max_print: int):
    split_dirs = detect_dataset_splits(dataset_root)
    if not split_dirs:
        raise SystemExit(f"Unsupported dataset layout: {dataset_root}")

    suspicious = []
    total_boxes = 0
    for split, (img_dir, label_dir) in split_dirs.items():
        for label_path in sorted(label_dir.rglob("*.txt")):
            image_path = find_image_for_label(img_dir, label_path.stem)
            line_no = 0
            box_count = 0
            for raw_line in label_path.read_text().splitlines():
                line_no += 1
                parts = raw_line.split()
                if len(parts) < 5:
                    continue
                try:
                    cls_id = int(parts[0])
                except ValueError:
                    continue
                bbox = label_line_to_bbox(parts)
                if bbox is None:
                    suspicious.append((split, image_path, label_path, line_no, "unsupported_label_format", raw_line))
                    continue
                x, y, w, h = bbox
                total_boxes += 1
                box_count += 1
                reasons = suspicious_reasons(cls_id, x, y, w, h, large_box)
                if reasons:
                    class_name = CANONICAL_CLASS_NAMES[cls_id] if 0 <= cls_id < len(CANONICAL_CLASS_NAMES) else str(cls_id)
                    suspicious.append(
                        (
                            split,
                            image_path,
                            label_path,
                            line_no,
                            ",".join(reasons),
                            f"{class_name} {x:.6f} {y:.6f} {w:.6f} {h:.6f}",
                        )
                    )
            if box_count >= 8:
                suspicious.append((split, image_path, label_path, 0, f"many_boxes({box_count})", ""))

    print(f"Dataset: {dataset_root}")
    print(f"Total boxes reviewed: {total_boxes}")
    print(f"Suspicious entries: {len(suspicious)}")
    print("-" * 60)
    for item in suspicious[:max_print]:
        split, image_path, label_path, line_no, reason, text = item
        print(f"[{split}] {image_path}")
        print(f"  label: {label_path}")
        if line_no > 0:
            print(f"  line: {line_no}")
        print(f"  reason: {reason}")
        if text:
            print(f"  data: {text}")
    if len(suspicious) > max_print:
        print("-" * 60)
        print(f"... truncated {len(suspicious) - max_print} more suspicious entries")


def main():
    parser = argparse.ArgumentParser(description="Review a cone dataset and flag suspicious labels for manual recheck.")
    parser.add_argument("--dataset-root", required=True, help="Dataset root to review")
    parser.add_argument("--large-box", type=float, default=0.12, help="Flag boxes larger than this normalized width/height")
    parser.add_argument("--max-print", type=int, default=50, help="Max suspicious entries to print")
    args = parser.parse_args()

    review_dataset(Path(args.dataset_root), args.large_box, args.max_print)


if __name__ == "__main__":
    main()
