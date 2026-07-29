#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean
from typing import Any

from compare_raw_compressed_metrics import (
    Cone2D,
    align_timestamps,
    iou_xyxy,
    parse_cones_echo,
)


COLOR_NAMES = {
    0: "BLUE",
    1: "RED",
    2: "YELLOW_BIG",
    3: "YELLOW_SMALL",
    4: "UNKNOWN",
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Analyze baseline-only and candidate-only detections from detector A/B cone echo logs."
    )
    p.add_argument("--baseline-cones-log", required=True)
    p.add_argument("--candidate-cones-log", required=True)
    p.add_argument("--iou-thresh", type=float, default=0.5)
    p.add_argument("--stamp-tol-ms", type=float, default=20.0)
    p.add_argument("--image-height", type=float, default=720.0)
    p.add_argument("--roi-y-min-ratio", type=float, default=0.30)
    p.add_argument("--out-json", required=True)
    p.add_argument("--out-md", default="")
    return p.parse_args()


def bucket_conf(conf: float) -> str:
    if conf < 0.25:
        return "<0.25"
    if conf < 0.40:
        return "0.25-0.40"
    if conf < 0.60:
        return "0.40-0.60"
    if conf < 0.80:
        return "0.60-0.80"
    return ">=0.80"


def bucket_area(area: float) -> str:
    if area < 400:
        return "<400"
    if area < 1200:
        return "400-1200"
    if area < 3000:
        return "1200-3000"
    return ">=3000"


def bucket_y(cy: float, image_height: float) -> str:
    if image_height <= 0:
        return "unknown"
    ratio = cy / image_height
    if ratio < 0.30:
        return "<0.30"
    if ratio < 0.45:
        return "0.30-0.45"
    if ratio < 0.60:
        return "0.45-0.60"
    if ratio < 0.75:
        return "0.60-0.75"
    return ">=0.75"


def summarize_values(values: list[float]) -> dict[str, float | int | None]:
    if not values:
        return {
            "count": 0,
            "avg": None,
            "min": None,
            "max": None,
        }
    return {
        "count": len(values),
        "avg": mean(values),
        "min": min(values),
        "max": max(values),
    }


def empty_counter() -> dict[str, int]:
    return defaultdict(int)


def summarize_detections(items: list[Cone2D], image_height: float) -> dict[str, Any]:
    by_color: dict[str, int] = empty_counter()
    by_conf: dict[str, int] = empty_counter()
    by_area: dict[str, int] = empty_counter()
    by_y: dict[str, int] = empty_counter()
    confidences: list[float] = []
    areas: list[float] = []
    centers_y: list[float] = []

    for cone in items:
        color_name = COLOR_NAMES.get(int(cone.color), str(cone.color))
        area = float(cone.w) * float(cone.h)
        by_color[color_name] += 1
        by_conf[bucket_conf(float(cone.conf))] += 1
        by_area[bucket_area(area)] += 1
        by_y[bucket_y(float(cone.cy), image_height)] += 1
        confidences.append(float(cone.conf))
        areas.append(area)
        centers_y.append(float(cone.cy))

    return {
        "count": len(items),
        "by_color": dict(sorted(by_color.items())),
        "by_conf": dict(sorted(by_conf.items())),
        "by_area": dict(sorted(by_area.items())),
        "by_center_y_ratio": dict(sorted(by_y.items())),
        "confidence": summarize_values(confidences),
        "area_px": summarize_values(areas),
        "center_y_px": summarize_values(centers_y),
    }


def match_frame(
    baseline: list[Cone2D],
    candidate: list[Cone2D],
    iou_thresh: float,
) -> tuple[list[tuple[int, int, float]], list[Cone2D], list[Cone2D]]:
    candidates: list[tuple[float, int, int]] = []
    for bi, b in enumerate(baseline):
        bb = b.bbox_xyxy()
        for ci, c in enumerate(candidate):
            if b.color != c.color:
                continue
            iou = iou_xyxy(bb, c.bbox_xyxy())
            if iou >= iou_thresh:
                candidates.append((iou, bi, ci))

    candidates.sort(key=lambda item: item[0], reverse=True)
    used_b: set[int] = set()
    used_c: set[int] = set()
    matches: list[tuple[int, int, float]] = []
    for iou, bi, ci in candidates:
        if bi in used_b or ci in used_c:
            continue
        used_b.add(bi)
        used_c.add(ci)
        matches.append((bi, ci, iou))

    baseline_only = [cone for idx, cone in enumerate(baseline) if idx not in used_b]
    candidate_only = [cone for idx, cone in enumerate(candidate) if idx not in used_c]
    return matches, baseline_only, candidate_only


def dedupe_cones_by_position(cones: list[Cone2D], iou_thresh: float) -> list[Cone2D]:
    kept: list[Cone2D] = []
    for cone in sorted(cones, key=lambda item: item.conf, reverse=True):
        if any(iou_xyxy(cone.bbox_xyxy(), prev.bbox_xyxy()) >= iou_thresh for prev in kept):
            continue
        kept.append(cone)
    return kept


def match_frame_position_only(
    baseline: list[Cone2D],
    candidate: list[Cone2D],
    iou_thresh: float,
) -> tuple[int, int, int]:
    candidates: list[tuple[float, int, int]] = []
    for bi, b in enumerate(baseline):
        bb = b.bbox_xyxy()
        for ci, c in enumerate(candidate):
            iou = iou_xyxy(bb, c.bbox_xyxy())
            if iou >= iou_thresh:
                candidates.append((iou, bi, ci))

    candidates.sort(key=lambda item: item[0], reverse=True)
    used_b: set[int] = set()
    used_c: set[int] = set()
    tp = 0
    for _, bi, ci in candidates:
        if bi in used_b or ci in used_c:
            continue
        used_b.add(bi)
        used_c.add(ci)
        tp += 1
    fp = len(candidate) - tp
    fn = len(baseline) - tp
    return tp, fp, fn


def cone_level_position_compare(
    baseline: dict[int, list[Cone2D]],
    candidate: dict[int, list[Cone2D]],
    pairs: list[tuple[int, int]],
    iou_thresh: float,
) -> dict[str, Any]:
    tp = 0
    fp = 0
    fn = 0
    baseline_raw_total = 0
    candidate_raw_total = 0
    baseline_dedup_total = 0
    candidate_dedup_total = 0

    for baseline_ts, candidate_ts in pairs:
        baseline_raw = baseline.get(baseline_ts, [])
        candidate_raw = candidate.get(candidate_ts, [])
        baseline_dedup = dedupe_cones_by_position(baseline_raw, iou_thresh)
        candidate_dedup = dedupe_cones_by_position(candidate_raw, iou_thresh)

        frame_tp, frame_fp, frame_fn = match_frame_position_only(
            baseline_dedup,
            candidate_dedup,
            iou_thresh,
        )
        tp += frame_tp
        fp += frame_fp
        fn += frame_fn
        baseline_raw_total += len(baseline_raw)
        candidate_raw_total += len(candidate_raw)
        baseline_dedup_total += len(baseline_dedup)
        candidate_dedup_total += len(candidate_dedup)

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    return {
        "definition": "Per-frame boxes are first deduplicated by position IoU, then baseline and candidate are matched by position only, ignoring color.",
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision_like": precision,
        "recall_like": recall,
        "baseline_raw_detections": baseline_raw_total,
        "candidate_raw_detections": candidate_raw_total,
        "baseline_dedup_cones": baseline_dedup_total,
        "candidate_dedup_cones": candidate_dedup_total,
        "baseline_duplicate_boxes_removed": baseline_raw_total - baseline_dedup_total,
        "candidate_duplicate_boxes_removed": candidate_raw_total - candidate_dedup_total,
        "avg_baseline_dedup_cones_per_aligned_frame": baseline_dedup_total / len(pairs) if pairs else 0.0,
        "avg_candidate_dedup_cones_per_aligned_frame": candidate_dedup_total / len(pairs) if pairs else 0.0,
    }


def color_confusion_for_unmatched(
    baseline_only: list[Cone2D],
    candidate_only: list[Cone2D],
    iou_thresh: float,
) -> dict[str, int]:
    out: dict[str, int] = empty_counter()
    for b in baseline_only:
        best: tuple[float, Cone2D] | None = None
        for c in candidate_only:
            iou = iou_xyxy(b.bbox_xyxy(), c.bbox_xyxy())
            if iou < iou_thresh:
                continue
            if best is None or iou > best[0]:
                best = (iou, c)
        if best is None:
            continue
        b_name = COLOR_NAMES.get(int(b.color), str(b.color))
        c_name = COLOR_NAMES.get(int(best[1].color), str(best[1].color))
        out[f"{b_name}->{c_name}"] += 1
    return dict(sorted(out.items()))


def internal_cross_color_overlap(
    frame_map: dict[int, list[Cone2D]],
    iou_thresh: float,
) -> dict[str, Any]:
    by_pair: dict[str, int] = empty_counter()
    frames_with_overlap = 0
    overlaps = 0
    for cones in frame_map.values():
        frame_has_overlap = False
        for i, left in enumerate(cones):
            for right in cones[i + 1 :]:
                if left.color == right.color:
                    continue
                iou = iou_xyxy(left.bbox_xyxy(), right.bbox_xyxy())
                if iou < iou_thresh:
                    continue
                left_name = COLOR_NAMES.get(int(left.color), str(left.color))
                right_name = COLOR_NAMES.get(int(right.color), str(right.color))
                pair = "<->".join(sorted([left_name, right_name]))
                by_pair[pair] += 1
                overlaps += 1
                frame_has_overlap = True
        if frame_has_overlap:
            frames_with_overlap += 1
    return {
        "frames_with_overlap": frames_with_overlap,
        "overlap_pairs": overlaps,
        "by_pair": dict(sorted(by_pair.items())),
    }


def write_md(report: dict[str, Any], out_path: Path) -> None:
    lines: list[str] = []
    lines.append("# Detector A/B Difference Analysis")
    lines.append("")
    lines.append(f"- aligned_frames: `{report['aligned_frames']}`")
    lines.append(f"- matched_detections: `{report['matched_detections']}`")
    lines.append(f"- baseline_only: `{report['baseline_only']['count']}`")
    lines.append(f"- candidate_only: `{report['candidate_only']['count']}`")
    lines.append("")

    for section_key, title in (
        ("baseline_only", "Baseline-Only Detections"),
        ("candidate_only", "Candidate-Only Detections"),
    ):
        section = report[section_key]
        lines.append(f"## {title}")
        lines.append("")
        lines.append(f"- count: `{section['count']}`")
        lines.append(f"- confidence avg/min/max: `{fmt_stats(section['confidence'])}`")
        lines.append(f"- area avg/min/max px: `{fmt_stats(section['area_px'])}`")
        lines.append(f"- center_y avg/min/max px: `{fmt_stats(section['center_y_px'])}`")
        lines.append("")
        lines.append("| bucket | count |")
        lines.append("| --- | ---: |")
        for key, value in section["by_color"].items():
            lines.append(f"| color {key} | {value} |")
        for key, value in section["by_conf"].items():
            lines.append(f"| conf {key} | {value} |")
        for key, value in section["by_area"].items():
            lines.append(f"| area {key} | {value} |")
        for key, value in section["by_center_y_ratio"].items():
            lines.append(f"| center_y_ratio {key} | {value} |")
        lines.append("")

    lines.append("## Unmatched Color Overlap")
    lines.append("")
    lines.append("Same-position unmatched boxes with different colors, using the same IoU threshold.")
    lines.append("")
    lines.append("| transition | count |")
    lines.append("| --- | ---: |")
    for key, value in report["unmatched_color_overlap"].items():
        lines.append(f"| {key} | {value} |")
    lines.append("")

    cone_level = report["cone_level_position_compare"]
    lines.append("## Cone-Level Position Compare")
    lines.append("")
    lines.append(cone_level["definition"])
    lines.append("")
    lines.append("| metric | value |")
    lines.append("| --- | ---: |")
    for key in (
        "tp",
        "fp",
        "fn",
        "precision_like",
        "recall_like",
        "baseline_raw_detections",
        "candidate_raw_detections",
        "baseline_dedup_cones",
        "candidate_dedup_cones",
        "baseline_duplicate_boxes_removed",
        "candidate_duplicate_boxes_removed",
        "avg_baseline_dedup_cones_per_aligned_frame",
        "avg_candidate_dedup_cones_per_aligned_frame",
    ):
        value = cone_level[key]
        if isinstance(value, float):
            lines.append(f"| {key} | {value:.4f} |")
        else:
            lines.append(f"| {key} | {value} |")
    lines.append("")

    lines.append("## Internal Cross-Color Overlap")
    lines.append("")
    lines.append("Overlapping boxes with different colors inside the same detector output.")
    lines.append("")
    for key, title in (
        ("baseline_internal_cross_color_overlap", "Baseline"),
        ("candidate_internal_cross_color_overlap", "Candidate"),
    ):
        section = report[key]
        lines.append(f"### {title}")
        lines.append("")
        lines.append(f"- frames_with_overlap: `{section['frames_with_overlap']}`")
        lines.append(f"- overlap_pairs: `{section['overlap_pairs']}`")
        lines.append("")
        lines.append("| pair | count |")
        lines.append("| --- | ---: |")
        for pair, value in section["by_pair"].items():
            lines.append(f"| {pair} | {value} |")
        lines.append("")
    out_path.write_text("\n".join(lines), encoding="utf-8")


def fmt_stats(stats: dict[str, Any]) -> str:
    if stats["count"] == 0:
        return "N/A"
    return f"{stats['avg']:.2f}/{stats['min']:.2f}/{stats['max']:.2f}"


def main() -> None:
    args = parse_args()
    baseline = parse_cones_echo(Path(args.baseline_cones_log))
    candidate = parse_cones_echo(Path(args.candidate_cones_log))
    tol_ns = int(max(0.0, args.stamp_tol_ms) * 1_000_000.0)
    pairs = align_timestamps(baseline, candidate, tol_ns)

    all_matches: list[tuple[int, int, float]] = []
    all_baseline_only: list[Cone2D] = []
    all_candidate_only: list[Cone2D] = []
    color_overlap: dict[str, int] = empty_counter()

    for baseline_ts, candidate_ts in pairs:
        matches, baseline_only, candidate_only = match_frame(
            baseline.get(baseline_ts, []),
            candidate.get(candidate_ts, []),
            args.iou_thresh,
        )
        all_matches.extend(matches)
        all_baseline_only.extend(baseline_only)
        all_candidate_only.extend(candidate_only)
        for key, value in color_confusion_for_unmatched(
            baseline_only,
            candidate_only,
            args.iou_thresh,
        ).items():
            color_overlap[key] += value

    report = {
        "inputs": {
            "baseline_cones_log": args.baseline_cones_log,
            "candidate_cones_log": args.candidate_cones_log,
        },
        "settings": {
            "iou_thresh": args.iou_thresh,
            "stamp_tolerance_ms": args.stamp_tol_ms,
            "image_height": args.image_height,
            "roi_y_min_ratio": args.roi_y_min_ratio,
        },
        "baseline_frames": len(baseline),
        "candidate_frames": len(candidate),
        "aligned_frames": len(pairs),
        "matched_detections": len(all_matches),
        "baseline_only": summarize_detections(all_baseline_only, args.image_height),
        "candidate_only": summarize_detections(all_candidate_only, args.image_height),
        "unmatched_color_overlap": dict(sorted(color_overlap.items())),
        "cone_level_position_compare": cone_level_position_compare(
            baseline,
            candidate,
            pairs,
            args.iou_thresh,
        ),
        "baseline_internal_cross_color_overlap": internal_cross_color_overlap(
            baseline,
            args.iou_thresh,
        ),
        "candidate_internal_cross_color_overlap": internal_cross_color_overlap(
            candidate,
            args.iou_thresh,
        ),
    }

    out_json = Path(args.out_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    if args.out_md:
        write_md(report, Path(args.out_md))
    print(f"[analyze_detector_ab_diff] wrote {out_json}")


if __name__ == "__main__":
    main()
