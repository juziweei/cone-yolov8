#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Create contact sheets from a Roboflow candidate manifest CSV.")
    p.add_argument("--manifest", required=True, help="selected.csv from select_roboflow_candidates.py")
    p.add_argument("--out-dir", required=True, help="Directory for contact sheet images and review manifest")
    p.add_argument("--per-sheet", type=int, default=20)
    p.add_argument("--cols", type=int, default=5)
    p.add_argument("--thumb-width", type=int, default=320)
    p.add_argument("--label-height", type=int, default=54)
    p.add_argument("--font-scale", type=float, default=0.48)
    return p.parse_args()


def load_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def pick_evenly(rows: list[dict[str, str]], count: int) -> list[dict[str, str]]:
    if count <= 0 or not rows:
        return []
    if len(rows) <= count:
        return rows[:]
    if count == 1:
        return [rows[0]]
    out = []
    for i in range(count):
        idx = round(i * (len(rows) - 1) / (count - 1))
        out.append(rows[idx])
    return out


def sample_groups(rows: list[dict[str, str]], per_sheet: int) -> dict[str, list[dict[str, str]]]:
    groups: dict[str, list[dict[str, str]]] = {}
    groups["top_ranked"] = rows[:per_sheet]

    by_bucket: dict[str, list[dict[str, str]]] = defaultdict(list)
    by_bag: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        by_bucket[row.get("selection_bucket", "")].append(row)
        by_bag[row.get("group_prefix", "")].append(row)

    hard = []
    for key in ("hard_lighting", "hard_lighting_relaxed"):
        hard.extend(by_bucket.get(key, []))
    groups["hard_lighting"] = pick_evenly(hard, per_sheet)

    scene = []
    for key in ("scene_change", "scene_change_relaxed"):
        scene.extend(by_bucket.get(key, []))
    groups["scene_change"] = pick_evenly(scene, per_sheet)

    diverse = []
    for key in ("diverse_fill", "diverse_fill_relaxed", "last_resort_fill"):
        diverse.extend(by_bucket.get(key, []))
    groups["diverse_fill"] = pick_evenly(diverse, per_sheet)

    for bag, bag_rows in sorted(by_bag.items()):
        safe_bag = bag.replace("/", "_")
        groups[f"bag_{safe_bag}"] = pick_evenly(bag_rows, min(per_sheet, len(bag_rows)))

    return {name: items for name, items in groups.items() if items}


def wrap_text(text: str, max_chars: int) -> list[str]:
    if len(text) <= max_chars:
        return [text]
    parts = text.split()
    lines: list[str] = []
    current = ""
    for part in parts:
        if len(current) + len(part) + 1 <= max_chars:
            current = f"{current} {part}".strip()
        else:
            if current:
                lines.append(current)
            current = part
    if current:
        lines.append(current)
    if not lines:
        return [text[:max_chars]]
    return lines[:3]


def render_tile(row: dict[str, str], thumb_width: int, label_height: int, font_scale: float) -> np.ndarray | None:
    image_path = Path(row["image_path"])
    image = cv2.imread(str(image_path))
    if image is None:
        return None
    h, w = image.shape[:2]
    scale = thumb_width / max(float(w), 1.0)
    thumb_h = max(1, round(h * scale))
    thumb = cv2.resize(image, (thumb_width, thumb_h), interpolation=cv2.INTER_AREA)
    label = np.full((label_height, thumb_width, 3), 245, dtype=np.uint8)

    score = row.get("score", "")
    bucket = row.get("selection_bucket", "")
    frame = row.get("frame_number", "")
    gray = row.get("grayscale_like", "")
    text1 = f"{row.get('image_name', image_path.name)}"
    text2 = f"{bucket} score={score} frame={frame} gray={gray}"
    text3 = row.get("reasons", "")

    y = 16
    for line in [text1, text2, *wrap_text(text3.replace("|", " "), 46)]:
        cv2.putText(label, line[:62], (8, y), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (20, 20, 20), 1, cv2.LINE_AA)
        y += 16
        if y >= label_height - 4:
            break

    return np.vstack([thumb, label])


def make_sheet(rows: list[dict[str, str]], out_path: Path, cols: int, thumb_width: int, label_height: int, font_scale: float) -> None:
    tiles = [tile for row in rows if (tile := render_tile(row, thumb_width, label_height, font_scale)) is not None]
    if not tiles:
        return

    tile_h = max(tile.shape[0] for tile in tiles)
    tile_w = thumb_width
    rows_count = int(np.ceil(len(tiles) / max(cols, 1)))
    canvas = np.full((rows_count * tile_h, cols * tile_w, 3), 255, dtype=np.uint8)
    for idx, tile in enumerate(tiles):
        r = idx // cols
        c = idx % cols
        y = r * tile_h
        x = c * tile_w
        canvas[y : y + tile.shape[0], x : x + tile.shape[1]] = tile
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), canvas)


def write_review_manifest(path: Path, groups: dict[str, list[dict[str, str]]]) -> None:
    fieldnames = [
        "review_group",
        "image_name",
        "image_path",
        "selection_bucket",
        "score",
        "group_prefix",
        "frame_number",
        "saturation_mean",
        "value_mean",
        "grayscale_like",
        "reasons",
    ]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for group_name, rows in groups.items():
            for row in rows:
                writer.writerow({name: row.get(name, "") for name in fieldnames} | {"review_group": group_name})


def main() -> None:
    args = parse_args()
    manifest = Path(args.manifest)
    out_dir = Path(args.out_dir)
    rows = load_rows(manifest)
    if not rows:
        raise SystemExit(f"No rows found in manifest: {manifest}")

    groups = sample_groups(rows, max(1, args.per_sheet))
    out_dir.mkdir(parents=True, exist_ok=True)
    for group_name, group_rows in groups.items():
        make_sheet(
            group_rows,
            out_dir / f"{group_name}.jpg",
            max(1, args.cols),
            max(120, args.thumb_width),
            max(36, args.label_height),
            args.font_scale,
        )
    write_review_manifest(out_dir / "review_manifest.csv", groups)
    print(f"[make_candidate_contact_sheets] groups={len(groups)}")
    print(f"[make_candidate_contact_sheets] out_dir={out_dir}")
    print(f"[make_candidate_contact_sheets] review_manifest={out_dir / 'review_manifest.csv'}")


if __name__ == "__main__":
    main()
