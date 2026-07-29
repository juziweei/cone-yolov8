#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from compare_raw_compressed_metrics import (
    compare_detections,
    latency_summary,
    parse_cones_echo,
    parse_latency_series,
    parse_topic_hz,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Compare baseline vs candidate detector outputs, latency, and topic rate from rosbag A/B logs."
    )
    p.add_argument("--baseline-cones-log", required=True)
    p.add_argument("--candidate-cones-log", required=True)
    p.add_argument("--baseline-detector-log", required=True)
    p.add_argument("--candidate-detector-log", required=True)
    p.add_argument("--baseline-hz-log", required=True)
    p.add_argument("--candidate-hz-log", required=True)
    p.add_argument("--warmup-frames", type=int, default=20)
    p.add_argument("--iou-thresh", type=float, default=0.5)
    p.add_argument("--stamp-tol-ms", type=float, default=20.0)
    p.add_argument("--min-rate-ratio", type=float, default=0.95)
    p.add_argument("--max-latency-ratio", type=float, default=1.10)
    p.add_argument("--max-relative-fp-rate", type=float, default=0.20)
    p.add_argument("--min-relative-recall-like", type=float, default=0.90)
    p.add_argument("--min-baseline-hz", type=float, default=5.0)
    p.add_argument("--max-baseline-avg-latency-ms", type=float, default=500.0)
    p.add_argument("--max-baseline-max-latency-ms", type=float, default=1000.0)
    p.add_argument("--min-baseline-latency-samples", type=int, default=10)
    p.add_argument("--min-aligned-frames", type=int, default=25)
    p.add_argument("--out-json", required=True)
    p.add_argument("--out-md", default="")
    return p.parse_args()


def ratio(numerator: float | None, denominator: float | None) -> float | None:
    if numerator is None or denominator is None or denominator <= 0.0:
        return None
    return float(numerator) / float(denominator)


def fmt(value: float | int | None, digits: int = 2) -> str:
    if value is None:
        return "N/A"
    if isinstance(value, int):
        return str(value)
    return f"{float(value):.{digits}f}"


def pct(value: float | None) -> str:
    if value is None:
        return "N/A"
    return f"{value * 100.0:.2f}%"


def evaluate_gate(report: dict[str, Any], args: argparse.Namespace) -> tuple[bool, list[str]]:
    failures: list[str] = []
    rate_ratio = report["deltas"]["topic_hz_ratio"]
    avg_latency_ratio = report["deltas"]["avg_latency_ratio_steady"]
    compare = report["relative_candidate_vs_baseline"]

    if rate_ratio is not None and rate_ratio < args.min_rate_ratio:
        failures.append(
            f"candidate topic hz ratio {rate_ratio:.3f} < required {args.min_rate_ratio:.3f}"
        )
    if avg_latency_ratio is not None and avg_latency_ratio > args.max_latency_ratio:
        failures.append(
            f"candidate avg latency ratio {avg_latency_ratio:.3f} > allowed {args.max_latency_ratio:.3f}"
        )
    if compare["false_positive_rate"] > args.max_relative_fp_rate:
        failures.append(
            f"relative FP rate {pct(compare['false_positive_rate'])} > allowed {pct(args.max_relative_fp_rate)}"
        )
    if compare["recall_like"] < args.min_relative_recall_like:
        failures.append(
            f"relative recall-like {pct(compare['recall_like'])} < required {pct(args.min_relative_recall_like)}"
        )
    return not failures, failures


def evaluate_evidence_validity(report: dict[str, Any], args: argparse.Namespace) -> list[str]:
    baseline = report["baseline"]
    relative = report["relative_candidate_vs_baseline"]
    latency = baseline["latency"]
    reasons: list[str] = []

    baseline_hz = float(baseline.get("topic_hz") or 0.0)
    if baseline_hz < args.min_baseline_hz:
        reasons.append(
            f"baseline topic hz {baseline_hz:.3f} < valid evidence minimum {args.min_baseline_hz:.3f}"
        )

    baseline_samples = int(latency.get("samples") or 0)
    if baseline_samples < args.min_baseline_latency_samples:
        reasons.append(
            f"baseline latency samples {baseline_samples} < valid evidence minimum {args.min_baseline_latency_samples}"
        )

    baseline_avg = latency.get("avg_ms_steady")
    if baseline_avg is None:
        reasons.append("baseline steady avg latency is unavailable")
    elif float(baseline_avg) > args.max_baseline_avg_latency_ms:
        reasons.append(
            f"baseline steady avg latency {float(baseline_avg):.2f} ms > valid evidence maximum {args.max_baseline_avg_latency_ms:.2f} ms"
        )

    baseline_max = latency.get("max_ms_steady")
    if baseline_max is None:
        reasons.append("baseline steady max latency is unavailable")
    elif float(baseline_max) > args.max_baseline_max_latency_ms:
        reasons.append(
            f"baseline steady max latency {float(baseline_max):.2f} ms > valid evidence maximum {args.max_baseline_max_latency_ms:.2f} ms"
        )

    aligned_frames = int(relative.get("aligned_frames") or 0)
    if aligned_frames < args.min_aligned_frames:
        reasons.append(
            f"aligned frames {aligned_frames} < valid evidence minimum {args.min_aligned_frames}"
        )

    return reasons


def write_md(report: dict[str, Any], out_path: Path) -> None:
    baseline = report["baseline"]
    candidate = report["candidate"]
    deltas = report["deltas"]
    rel = report["relative_candidate_vs_baseline"]

    lines: list[str] = []
    lines.append("# Detector Rosbag A/B Comparison")
    lines.append("")
    lines.append(f"- decision: `{report['status'].upper()}`")
    lines.append("")
    if report["blocked_reasons"]:
        lines.append("## Blocked Reasons")
        lines.append("")
        for reason in report["blocked_reasons"]:
            lines.append(f"- {reason}")
        lines.append("")
    if report["failures"]:
        lines.append("## Failures")
        lines.append("")
        for failure in report["failures"]:
            lines.append(f"- {failure}")
        lines.append("")

    lines.append("## Rate And Latency")
    lines.append("")
    lines.append("| item | baseline | candidate | ratio/delta |")
    lines.append("| --- | ---: | ---: | ---: |")
    lines.append(
        f"| /yolo/cones hz | {fmt(baseline['topic_hz'])} | {fmt(candidate['topic_hz'])} | {fmt(deltas['topic_hz_ratio'], 3)} |"
    )
    lines.append(
        f"| avg latency steady ms | {fmt(baseline['latency']['avg_ms_steady'])} | {fmt(candidate['latency']['avg_ms_steady'])} | {fmt(deltas['avg_latency_ratio_steady'], 3)} |"
    )
    lines.append(
        f"| max latency steady ms | {fmt(baseline['latency']['max_ms_steady'])} | {fmt(candidate['latency']['max_ms_steady'])} | {fmt(deltas['max_latency_ratio_steady'], 3)} |"
    )
    lines.append(
        f"| latency samples | {fmt(baseline['latency']['samples'])} | {fmt(candidate['latency']['samples'])} |  |"
    )
    lines.append("")

    lines.append("## Relative Output Change")
    lines.append("")
    lines.append("Candidate output is matched against baseline output by timestamp and 2D IoU.")
    lines.append("")
    lines.append("| metric | value |")
    lines.append("| --- | ---: |")
    lines.append(f"| aligned frames | {rel['aligned_frames']} |")
    lines.append(f"| baseline frames | {rel['raw_frames']} |")
    lines.append(f"| candidate frames | {rel['compressed_frames']} |")
    lines.append(f"| TP / FP / FN | {rel['tp']} / {rel['fp']} / {rel['fn']} |")
    lines.append(f"| precision-like | {pct(rel['precision_like'])} |")
    lines.append(f"| recall-like | {pct(rel['recall_like'])} |")
    lines.append(f"| false positive rate | {pct(rel['false_positive_rate'])} |")
    lines.append(f"| miss rate | {pct(rel['miss_rate'])} |")
    lines.append(f"| avg baseline dets/frame | {fmt(rel['avg_raw_dets_per_aligned_frame'])} |")
    lines.append(f"| avg candidate dets/frame | {fmt(rel['avg_compressed_dets_per_aligned_frame'])} |")
    lines.append("")

    lines.append("## Evidence")
    lines.append("")
    lines.append(f"- baseline_cones_log: `{report['inputs']['baseline_cones_log']}`")
    lines.append(f"- candidate_cones_log: `{report['inputs']['candidate_cones_log']}`")
    lines.append(f"- baseline_detector_log: `{report['inputs']['baseline_detector_log']}`")
    lines.append(f"- candidate_detector_log: `{report['inputs']['candidate_detector_log']}`")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[compare_detector_ab_metrics] wrote markdown: {out_path}")


def main() -> None:
    args = parse_args()
    baseline_cones = parse_cones_echo(Path(args.baseline_cones_log))
    candidate_cones = parse_cones_echo(Path(args.candidate_cones_log))
    baseline_latency = parse_latency_series(Path(args.baseline_detector_log))
    candidate_latency = parse_latency_series(Path(args.candidate_detector_log))
    baseline_hz = parse_topic_hz(Path(args.baseline_hz_log))
    candidate_hz = parse_topic_hz(Path(args.candidate_hz_log))

    baseline_latency_summary = latency_summary(baseline_latency, args.warmup_frames)
    candidate_latency_summary = latency_summary(candidate_latency, args.warmup_frames)
    compare = compare_detections(
        raw_map=baseline_cones,
        cmp_map=candidate_cones,
        iou_thresh=args.iou_thresh,
        stamp_tol_ms=args.stamp_tol_ms,
    )

    report: dict[str, Any] = {
        "inputs": {
            "baseline_cones_log": args.baseline_cones_log,
            "candidate_cones_log": args.candidate_cones_log,
            "baseline_detector_log": args.baseline_detector_log,
            "candidate_detector_log": args.candidate_detector_log,
            "baseline_hz_log": args.baseline_hz_log,
            "candidate_hz_log": args.candidate_hz_log,
        },
        "settings": {
            "warmup_frames": args.warmup_frames,
            "iou_thresh": args.iou_thresh,
            "stamp_tolerance_ms": args.stamp_tol_ms,
            "min_rate_ratio": args.min_rate_ratio,
            "max_latency_ratio": args.max_latency_ratio,
            "max_relative_fp_rate": args.max_relative_fp_rate,
            "min_relative_recall_like": args.min_relative_recall_like,
            "min_baseline_hz": args.min_baseline_hz,
            "max_baseline_avg_latency_ms": args.max_baseline_avg_latency_ms,
            "max_baseline_max_latency_ms": args.max_baseline_max_latency_ms,
            "min_baseline_latency_samples": args.min_baseline_latency_samples,
            "min_aligned_frames": args.min_aligned_frames,
        },
        "baseline": {
            "topic_hz": baseline_hz,
            "latency": baseline_latency_summary,
            "frames_with_cone_msgs": len(baseline_cones),
        },
        "candidate": {
            "topic_hz": candidate_hz,
            "latency": candidate_latency_summary,
            "frames_with_cone_msgs": len(candidate_cones),
        },
        "deltas": {
            "topic_hz_ratio": ratio(candidate_hz, baseline_hz),
            "avg_latency_ratio_steady": ratio(
                candidate_latency_summary["avg_ms_steady"],
                baseline_latency_summary["avg_ms_steady"],
            ),
            "max_latency_ratio_steady": ratio(
                candidate_latency_summary["max_ms_steady"],
                baseline_latency_summary["max_ms_steady"],
            ),
        },
        "relative_candidate_vs_baseline": compare,
    }
    blocked_reasons = evaluate_evidence_validity(report, args)
    if blocked_reasons:
        report["status"] = "blocked"
        report["pass"] = False
        report["failures"] = []
        report["blocked_reasons"] = blocked_reasons
    else:
        ok, failures = evaluate_gate(report, args)
        report["status"] = "pass" if ok else "fail"
        report["pass"] = ok
        report["failures"] = failures
        report["blocked_reasons"] = []

    out_json = Path(args.out_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[compare_detector_ab_metrics] wrote json: {out_json}")
    if args.out_md:
        write_md(report, Path(args.out_md))
    print(f"[compare_detector_ab_metrics] decision={report['status'].upper()}")
    if report["blocked_reasons"]:
        for failure in report["blocked_reasons"]:
            print(f"  - {failure}")
    if report["failures"]:
        for failure in report["failures"]:
            print(f"  - {failure}")


if __name__ == "__main__":
    main()
