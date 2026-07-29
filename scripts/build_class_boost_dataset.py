#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
import shutil
from collections import Counter
from datetime import datetime
from pathlib import Path

from dataset_utils import CANONICAL_CLASS_NAMES, canonical_yaml_text, detect_dataset_splits

IMG_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")


def parse_args():
    p = argparse.ArgumentParser(description="Duplicate train samples containing target class for lightweight class balancing.")
    p.add_argument("--src", required=True, help="Source dataset root")
    p.add_argument("--target-class", type=int, required=True, help="Target class id to boost")
    p.add_argument("--factor", type=int, default=3, help="Duplicate factor for train samples containing target class")
    p.add_argument("--out-root", default="", help="Exact output dataset root")
    p.add_argument("--dataset-name", default="cone_class_boost", help="Output dataset prefix")
    p.add_argument("--link-mode", choices=["symlink", "hardlink", "copy"], default="symlink")
    return p.parse_args()


def timestamped_name(prefix: str) -> str:
    cleaned = "_".join(str(prefix).strip().split()) or "cone_class_boost"
    return f"{cleaned}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"


def find_image_for_stem(img_dir: Path, stem: str) -> Path | None:
    for ext in IMG_EXTS:
        p = img_dir / f"{stem}{ext}"
        if p.exists():
            return p
    return None


def link_file(src: Path, dst: Path, mode: str):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if mode == "symlink":
        os.symlink(src, dst)
    elif mode == "hardlink":
        os.link(src, dst)
    else:
        shutil.copy2(src, dst)


def read_class_ids(label_path: Path) -> set[int]:
    out: set[int] = set()
    for raw in label_path.read_text().splitlines():
        line = raw.strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) < 5:
            continue
        try:
            out.add(int(parts[0]))
        except ValueError:
            continue
    return out


def class_hist(label_dir: Path) -> Counter:
    hist = Counter()
    for lp in label_dir.glob("*.txt"):
        for raw in lp.read_text().splitlines():
            line = raw.strip()
            if not line:
                continue
            parts = line.split()
            if len(parts) < 5:
                continue
            try:
                cls_id = int(parts[0])
            except ValueError:
                continue
            hist[cls_id] += 1
    return hist


def print_hist(title: str, hist: Counter):
    total = sum(hist.values())
    print(title)
    for idx, name in enumerate(CANONICAL_CLASS_NAMES):
        count = int(hist.get(idx, 0))
        ratio = (count / total * 100.0) if total > 0 else 0.0
        print(f"  {idx} {name:12s}: {count:6d} ({ratio:5.2f}%)")


def main():
    args = parse_args()
    if args.factor < 1:
        raise SystemExit("--factor must be >= 1")
    if args.target_class < 0 or args.target_class >= len(CANONICAL_CLASS_NAMES):
        raise SystemExit(f"--target-class must be in [0, {len(CANONICAL_CLASS_NAMES)-1}]")

    src_root = Path(args.src)
    if not src_root.exists():
        raise SystemExit(f"source dataset not found: {src_root}")
    splits = detect_dataset_splits(src_root)
    if "train" not in splits:
        raise SystemExit(f"train split not found: {src_root}")

    ws_root = Path(os.environ.get("CONE_WS_ROOT", Path(__file__).resolve().parents[1]))
    out_root = Path(args.out_root) if args.out_root else (ws_root / "data" / timestamped_name(args.dataset_name))
    if out_root.exists():
        raise SystemExit(f"output path already exists: {out_root}")

    for split_name in splits:
        (out_root / "images" / split_name).mkdir(parents=True, exist_ok=True)
        (out_root / "labels" / split_name).mkdir(parents=True, exist_ok=True)

    sample_count = Counter()
    boosted_train_samples = 0
    duplicated_samples = 0

    for split_name, (img_dir, lbl_dir) in splits.items():
        for lp in sorted(lbl_dir.glob("*.txt")):
            image_path = find_image_for_stem(img_dir, lp.stem)
            if image_path is None:
                continue
            cls_ids = read_class_ids(lp)
            repeat = 1
            if split_name == "train" and args.target_class in cls_ids:
                boosted_train_samples += 1
                repeat = args.factor
            for i in range(repeat):
                suffix = "" if i == 0 else f"__c{args.target_class}boost{i:02d}"
                out_stem = f"{lp.stem}{suffix}"
                img_dst = out_root / "images" / split_name / f"{out_stem}{image_path.suffix.lower()}"
                lbl_dst = out_root / "labels" / split_name / f"{out_stem}.txt"
                link_file(image_path, img_dst, args.link_mode)
                lbl_dst.write_text(lp.read_text())
                sample_count[split_name] += 1
                if split_name == "train" and i > 0:
                    duplicated_samples += 1

    yaml_path = out_root / "cone.yaml"
    yaml_path.write_text(
        canonical_yaml_text(
            root=out_root,
            train="images/train",
            val="images/val" if "val" in splits else None,
            test="images/test" if "test" in splits else None,
        )
    )

    before_hist = class_hist(splits["train"][1])
    after_hist = class_hist(out_root / "labels" / "train")
    target_name = CANONICAL_CLASS_NAMES[args.target_class]

    print(f"Source dataset: {src_root}")
    print(f"Output dataset: {out_root}")
    print(f"Dataset yaml: {yaml_path}")
    print(f"Link mode: {args.link_mode}")
    print(f"Target class: {args.target_class} ({target_name})")
    print(f"Boost factor: {args.factor}")
    print(f"Train samples containing target class (before boost): {boosted_train_samples}")
    print(f"Added duplicated train samples: {duplicated_samples}")
    print(f"Split sample counts: {dict(sample_count)}")
    print_hist("Train class histogram (before):", before_hist)
    print_hist("Train class histogram (after):", after_hist)


if __name__ == "__main__":
    main()
