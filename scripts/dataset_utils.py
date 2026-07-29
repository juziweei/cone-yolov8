#!/usr/bin/env python3
from __future__ import annotations

import re
from pathlib import Path


CANONICAL_CLASS_NAMES = [
    "BLUE",
    "RED",
    "YELLOW_BIG",
    "YELLOW_SMALL",
]


CLASS_NAME_ALIASES = {
    "blue": "BLUE",
    "blue_cone": "BLUE",
    "red": "RED",
    "red_cone": "RED",
    "big_red_cone": "RED",
    "red_big_cone": "RED",
    "big_yellow_cone": "YELLOW_BIG",
    "yellow_big": "YELLOW_BIG",
    "yellow_big_cone": "YELLOW_BIG",
    "orange_big": "YELLOW_BIG",
    "small_yellow_cone": "YELLOW_SMALL",
    "yellow_small": "YELLOW_SMALL",
    "yellow_small_cone": "YELLOW_SMALL",
    "orange_small": "YELLOW_SMALL",
}


def canonical_yaml_text(*, train, val=None, test=None, root: Path | None = None) -> str:
    lines = []
    if root is not None:
        lines.append(f"path: {root}")
    lines.append(f"train: {train}")
    if val is not None:
        lines.append(f"val: {val}")
    if test is not None:
        lines.append(f"test: {test}")
    lines.append("")
    lines.append(f"nc: {len(CANONICAL_CLASS_NAMES)}")
    lines.append("names:")
    for idx, name in enumerate(CANONICAL_CLASS_NAMES):
        lines.append(f"  {idx}: {name}")
    lines.append("")
    return "\n".join(lines)


def normalize_class_name(name: str) -> str | None:
    if name is None:
        return None
    normalized = str(name).strip()
    if not normalized:
        return None
    upper = normalized.upper()
    if upper in CANONICAL_CLASS_NAMES:
        return upper
    key = normalized.lower()
    return CLASS_NAME_ALIASES.get(key)


def class_name_to_id(name: str) -> int | None:
    canonical = normalize_class_name(name)
    if canonical is None:
        return None
    return CANONICAL_CLASS_NAMES.index(canonical)


def label_line_to_bbox(parts: list[str]) -> tuple[float, float, float, float] | None:
    if len(parts) == 5:
        try:
            x, y, w, h = map(float, parts[1:5])
        except ValueError:
            return None
        return x, y, w, h

    if len(parts) < 7 or len(parts) % 2 == 0:
        return None

    try:
        coords = [float(v) for v in parts[1:]]
    except ValueError:
        return None

    xs = coords[0::2]
    ys = coords[1::2]
    if not xs or not ys:
        return None
    min_x = min(xs)
    max_x = max(xs)
    min_y = min(ys)
    max_y = max(ys)
    x = (min_x + max_x) / 2.0
    y = (min_y + max_y) / 2.0
    w = max_x - min_x
    h = max_y - min_y
    return x, y, w, h


def bbox_is_reasonable(x: float, y: float, w: float, h: float, *, max_size: float = 0.35, min_size: float = 1e-4) -> bool:
    if not (0.0 <= x <= 1.0 and 0.0 <= y <= 1.0):
        return False
    if not (min_size <= w <= 1.0 and min_size <= h <= 1.0):
        return False
    if w > max_size or h > max_size:
        return False
    if x - w / 2.0 < 0.0 or x + w / 2.0 > 1.0:
        return False
    if y - h / 2.0 < 0.0 or y + h / 2.0 > 1.0:
        return False
    return True


def standard_split_dirs(dataset_root: Path) -> dict[str, tuple[Path, Path]]:
    splits: dict[str, tuple[Path, Path]] = {}
    for split in ("train", "val", "test"):
        img_dir = dataset_root / "images" / split
        lbl_dir = dataset_root / "labels" / split
        if img_dir.exists() and lbl_dir.exists():
            splits[split] = (img_dir, lbl_dir)
    return splits


def roboflow_split_dirs(dataset_root: Path) -> dict[str, tuple[Path, Path]]:
    splits: dict[str, tuple[Path, Path]] = {}
    layout = {
        "train": "train",
        "val": "valid",
        "test": "test",
    }
    for split, folder in layout.items():
        img_dir = dataset_root / folder / "images"
        lbl_dir = dataset_root / folder / "labels"
        if img_dir.exists() and lbl_dir.exists():
            splits[split] = (img_dir, lbl_dir)
    fallback_val_img = dataset_root / "val" / "images"
    fallback_val_lbl = dataset_root / "val" / "labels"
    if "val" not in splits and fallback_val_img.exists() and fallback_val_lbl.exists():
        splits["val"] = (fallback_val_img, fallback_val_lbl)
    return splits


def detect_dataset_splits(dataset_root: Path) -> dict[str, tuple[Path, Path]]:
    standard = standard_split_dirs(dataset_root)
    if "train" in standard:
        return standard
    roboflow = roboflow_split_dirs(dataset_root)
    if "train" in roboflow:
        return roboflow
    return {}


def find_datasets(data_root: Path) -> list[Path]:
    datasets = []
    for path in sorted(data_root.iterdir()):
        if path.is_dir() and "train" in detect_dataset_splits(path):
            datasets.append(path)
    return datasets


def sample_group_key(stem: str, chunk_size: int = 50) -> str:
    """Group nearby frames from the same bag into one split bucket."""
    base = str(stem)
    if ".rf." in base:
        base = base.split(".rf.", 1)[0]
    if base.endswith("_jpg"):
        base = base[:-4]
    # Some Roboflow exports prepend an independent sequence number, for
    # example ``001715__rosbag2_..._001714``.  Keeping that prefix would make
    # every adjacent frame look like a different group and leak near-identical
    # frames across train/validation splits.
    base = re.sub(r"^\d+__", "", base)

    match = re.match(r"^(.*)_(\d+)$", base)
    if not match:
        return base

    prefix, frame_idx_text = match.groups()
    try:
        frame_idx = int(frame_idx_text)
    except ValueError:
        return base

    if chunk_size <= 0:
        return prefix
    chunk_idx = frame_idx // chunk_size
    return f"{prefix}__chunk{chunk_idx:05d}"
