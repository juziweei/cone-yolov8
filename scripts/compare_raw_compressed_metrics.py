#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple


@dataclass
class Cone2D:
    cx: float
    cy: float
    w: float
    h: float
    conf: float
    color: int

    def bbox_xyxy(self) -> Tuple[float, float, float, float]:
        half_w = max(0.0, self.w) * 0.5
        half_h = max(0.0, self.h) * 0.5
        return (self.cx - half_w, self.cy - half_h, self.cx + half_w, self.cy + half_h)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Compare raw vs compressed detector outputs and summarize latency/rate/error metrics."
    )
    p.add_argument("--raw-cones-log", required=True)
    p.add_argument("--compressed-cones-log", required=True)
    p.add_argument("--raw-detector-log", required=True)
    p.add_argument("--compressed-detector-log", required=True)
    p.add_argument("--raw-hz-log", required=True)
    p.add_argument("--compressed-hz-log", required=True)
    p.add_argument("--warmup-frames", type=int, default=20, help="Ignore first N latency frames as warmup")
    p.add_argument("--iou-thresh", type=float, default=0.5)
    p.add_argument("--stamp-tol-ms", type=float, default=20.0)
    p.add_argument("--out-json", required=True)
    return p.parse_args()


CONE_BLOCK_PATTERN = re.compile(
    r"- center:\s*\n"
    r"\s*x:\s*([-+0-9.eE]+)\s*\n"
    r"\s*y:\s*([-+0-9.eE]+)\s*\n"
    r"\s*z:\s*[-+0-9.eE]+\s*\n"
    r"\s*size:\s*\n"
    r"\s*x:\s*([-+0-9.eE]+)\s*\n"
    r"\s*y:\s*([-+0-9.eE]+)\s*\n"
    r"\s*z:\s*[-+0-9.eE]+\s*\n"
    r"\s*confidence:\s*([-+0-9.eE]+)\s*\n"
    r"\s*color:\s*(\d+)\s*",
    re.MULTILINE,
)

STAMP_PATTERN = re.compile(
    r"stamp:\s*\n\s*sec:\s*(-?\d+)\s*\n\s*nanosec:\s*(\d+)",
    re.MULTILINE,
)

LAT_LAST_PATTERN = re.compile(
    r"Pipeline latency \([^)]+\): last=([0-9]+(?:\.[0-9]+)?) ms"
)

HZ_AVG_PATTERN = re.compile(r"average rate:\s*([0-9]+(?:\.[0-9]+)?)")


def _safe_float(v: str) -> float:
    try:
        return float(v)
    except Exception:
        return 0.0


def parse_cones_echo(path: Path) -> Dict[int, List[Cone2D]]:
    txt = path.read_text(encoding="utf-8", errors="ignore") if path.exists() else ""
    blocks = txt.split("\n---\n")
    out: Dict[int, List[Cone2D]] = {}
    for block in blocks:
        sm = STAMP_PATTERN.search(block)
        if not sm:
            continue
        sec = int(sm.group(1))
        nsec = int(sm.group(2))
        ts = sec * 1_000_000_000 + nsec

        cones: List[Cone2D] = []
        for m in CONE_BLOCK_PATTERN.finditer(block):
            cones.append(
                Cone2D(
                    cx=_safe_float(m.group(1)),
                    cy=_safe_float(m.group(2)),
                    w=max(0.0, _safe_float(m.group(3))),
                    h=max(0.0, _safe_float(m.group(4))),
                    conf=_safe_float(m.group(5)),
                    color=int(m.group(6)),
                )
            )
        out[ts] = cones
    return out


def parse_latency_series(path: Path) -> List[float]:
    txt = path.read_text(encoding="utf-8", errors="ignore") if path.exists() else ""
    vals: List[float] = []
    for line in txt.splitlines():
        m = LAT_LAST_PATTERN.search(line)
        if m:
            vals.append(float(m.group(1)))
    return vals


def parse_topic_hz(path: Path) -> float:
    txt = path.read_text(encoding="utf-8", errors="ignore") if path.exists() else ""
    vals = HZ_AVG_PATTERN.findall(txt)
    if not vals:
        return 0.0
    return float(vals[-1])


def latency_summary(values: List[float], warmup_frames: int) -> Dict[str, float | int | None]:
    if not values:
        return {
            "samples": 0,
            "warmup_ignored": 0,
            "avg_ms_all": None,
            "min_ms_all": None,
            "max_ms_all": None,
            "avg_ms_steady": None,
            "min_ms_steady": None,
            "max_ms_steady": None,
        }

    warmup_ignored = min(max(0, warmup_frames), len(values))
    steady = values[warmup_ignored:] if warmup_ignored < len(values) else []

    res: Dict[str, float | int | None] = {
        "samples": len(values),
        "warmup_ignored": warmup_ignored,
        "avg_ms_all": sum(values) / len(values),
        "min_ms_all": min(values),
        "max_ms_all": max(values),
    }

    if steady:
        res.update(
            {
                "avg_ms_steady": sum(steady) / len(steady),
                "min_ms_steady": min(steady),
                "max_ms_steady": max(steady),
            }
        )
    else:
        res.update(
            {
                "avg_ms_steady": None,
                "min_ms_steady": None,
                "max_ms_steady": None,
            }
        )
    return res


def iou_xyxy(a: Tuple[float, float, float, float], b: Tuple[float, float, float, float]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b

    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)

    iw = max(0.0, inter_x2 - inter_x1)
    ih = max(0.0, inter_y2 - inter_y1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0

    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    if union <= 0.0:
        return 0.0
    return inter / union


def align_timestamps(
    raw_map: Dict[int, List[Cone2D]],
    cmp_map: Dict[int, List[Cone2D]],
    tol_ns: int,
) -> List[Tuple[int, int]]:
    raw_ts = sorted(raw_map.keys())
    cmp_ts = sorted(cmp_map.keys())
    if not raw_ts or not cmp_ts:
        return []

    exact = sorted(set(raw_ts).intersection(cmp_ts))
    if exact:
        return [(t, t) for t in exact]

    pairs: List[Tuple[int, int]] = []
    i = 0
    j = 0
    while i < len(raw_ts) and j < len(cmp_ts):
        rt = raw_ts[i]
        ct = cmp_ts[j]
        d = ct - rt
        if abs(d) <= tol_ns:
            pairs.append((rt, ct))
            i += 1
            j += 1
            continue
        if rt < ct:
            i += 1
        else:
            j += 1
    return pairs


def frame_match(
    raw_cones: List[Cone2D],
    cmp_cones: List[Cone2D],
    iou_thresh: float,
) -> Tuple[int, int, int]:
    candidates: List[Tuple[float, int, int]] = []
    for ri, rc in enumerate(raw_cones):
        rb = rc.bbox_xyxy()
        for ci, cc in enumerate(cmp_cones):
            if rc.color != cc.color:
                continue
            cb = cc.bbox_xyxy()
            iv = iou_xyxy(rb, cb)
            if iv >= iou_thresh:
                candidates.append((iv, ri, ci))

    candidates.sort(key=lambda x: x[0], reverse=True)
    used_r = set()
    used_c = set()
    tp = 0
    for _, ri, ci in candidates:
        if ri in used_r or ci in used_c:
            continue
        used_r.add(ri)
        used_c.add(ci)
        tp += 1

    fp = len(cmp_cones) - tp
    fn = len(raw_cones) - tp
    return tp, fp, fn


def compare_detections(
    raw_map: Dict[int, List[Cone2D]],
    cmp_map: Dict[int, List[Cone2D]],
    iou_thresh: float,
    stamp_tol_ms: float,
) -> Dict[str, float | int]:
    tol_ns = int(max(0.0, stamp_tol_ms) * 1_000_000.0)
    pairs = align_timestamps(raw_map, cmp_map, tol_ns)

    tp = 0
    fp = 0
    fn = 0
    raw_det_total = 0
    cmp_det_total = 0

    for rt, ct in pairs:
        raw_cones = raw_map.get(rt, [])
        cmp_cones = cmp_map.get(ct, [])
        raw_det_total += len(raw_cones)
        cmp_det_total += len(cmp_cones)
        a, b, c = frame_match(raw_cones, cmp_cones, iou_thresh)
        tp += a
        fp += b
        fn += c

    precision_like = (tp / (tp + fp)) if (tp + fp) > 0 else 0.0
    recall_like = (tp / (tp + fn)) if (tp + fn) > 0 else 0.0

    aligned_raw_ts = {p[0] for p in pairs}
    aligned_cmp_ts = {p[1] for p in pairs}

    return {
        "aligned_frames": len(pairs),
        "raw_frames": len(raw_map),
        "compressed_frames": len(cmp_map),
        "raw_only_frames": max(0, len(raw_map) - len(aligned_raw_ts)),
        "compressed_only_frames": max(0, len(cmp_map) - len(aligned_cmp_ts)),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision_like": precision_like,
        "recall_like": recall_like,
        "false_positive_rate": (fp / (tp + fp)) if (tp + fp) > 0 else 0.0,
        "miss_rate": (fn / (tp + fn)) if (tp + fn) > 0 else 0.0,
        "avg_raw_dets_per_aligned_frame": (raw_det_total / len(pairs)) if pairs else 0.0,
        "avg_compressed_dets_per_aligned_frame": (cmp_det_total / len(pairs)) if pairs else 0.0,
    }


def main() -> None:
    args = parse_args()

    raw_cones = parse_cones_echo(Path(args.raw_cones_log))
    cmp_cones = parse_cones_echo(Path(args.compressed_cones_log))

    raw_latency = parse_latency_series(Path(args.raw_detector_log))
    cmp_latency = parse_latency_series(Path(args.compressed_detector_log))

    raw_hz = parse_topic_hz(Path(args.raw_hz_log))
    cmp_hz = parse_topic_hz(Path(args.compressed_hz_log))

    compare = compare_detections(
        raw_map=raw_cones,
        cmp_map=cmp_cones,
        iou_thresh=args.iou_thresh,
        stamp_tol_ms=args.stamp_tol_ms,
    )

    report = {
        "definitions": {
            "false_positive_rate": "Relative to raw baseline: FP / (TP + FP)",
            "miss_rate": "Relative to raw baseline: FN / (TP + FN)",
            "latency_max_excludes_startup": f"max_ms_steady ignores first {max(0, args.warmup_frames)} frames",
        },
        "settings": {
            "warmup_frames": max(0, args.warmup_frames),
            "iou_thresh": args.iou_thresh,
            "stamp_tolerance_ms": args.stamp_tol_ms,
        },
        "raw": {
            "topic_hz": raw_hz,
            "latency": latency_summary(raw_latency, args.warmup_frames),
            "frames_with_cone_msgs": len(raw_cones),
        },
        "compressed": {
            "topic_hz": cmp_hz,
            "latency": latency_summary(cmp_latency, args.warmup_frames),
            "frames_with_cone_msgs": len(cmp_cones),
        },
        "relative_error_compressed_vs_raw": compare,
    }

    out = Path(args.out_json)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
