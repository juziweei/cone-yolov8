#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import subprocess
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BAG = ROOT / "rosbag/rosbag2_2026_05_10-15_02_50"
DEFAULT_CANDIDATE_CSV = ROOT / "data/cone_raw_manual_candidate_raw_20260707_163244_roboflow_candidates/selected.csv"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Run multiple start-offset detector A/B windows on a single valid bag and summarize the evidence."
    )
    p.add_argument("--bag", default=str(DEFAULT_BAG))
    p.add_argument("--candidate-csv", default=str(DEFAULT_CANDIDATE_CSV))
    p.add_argument("--workspace", default=str(ROOT))
    p.add_argument("--baseline-params", default="")
    p.add_argument("--candidate-params", default="")
    p.add_argument("--duration", type=int, default=30)
    p.add_argument("--warmup-frames", type=int, default=10)
    p.add_argument("--ros-domain-base", type=int, default=77)
    p.add_argument("--offsets", nargs="*", type=int, default=[])
    p.add_argument("--window-labels", nargs="*", default=[])
    p.add_argument("--out-dir", default="")
    p.add_argument("--dry-run", action="store_true")
    return p.parse_args()


def read_json(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def suggest_offsets(candidate_csv: Path, duration: int) -> list[tuple[str, int]]:
    if not candidate_csv.exists():
        return [("early", 0), ("mid", max(duration, 150)), ("late", max(duration * 2, 300))]

    rows = []
    with candidate_csv.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            bag_key = row.get("bag_name") or row.get("group_prefix") or ""
            if bag_key != "rosbag2_2026_05_10-15_02_50":
                continue
            try:
                frame_idx = int(
                    row.get("frame_number")
                    or row.get("frame_idx")
                    or row.get("frame_index")
                    or row.get("frame")
                    or "0"
                )
            except Exception:
                continue
            tags = (row.get("flags") or row.get("tag") or "").split("|")
            rows.append((frame_idx, tags))

    if not rows:
        return [("early", 0), ("mid", max(duration, 150)), ("late", max(duration * 2, 300))]

    fps = 10.0
    hard_seconds = [frame_idx / fps for frame_idx, _tags in rows]
    hard_seconds.sort()
    percentiles = {
        "early": hard_seconds[max(0, int(len(hard_seconds) * 0.15) - 1)],
        "mid": hard_seconds[max(0, int(len(hard_seconds) * 0.50) - 1)],
        "late": hard_seconds[max(0, int(len(hard_seconds) * 0.85) - 1)],
    }
    out: list[tuple[str, int]] = []
    for label, sec in percentiles.items():
        start = max(0, int(sec) - max(5, duration // 3))
        out.append((label, start))
    dedup: list[tuple[str, int]] = []
    used = set()
    for label, start in out:
        while start in used:
            start += max(5, duration // 2)
        used.add(start)
        dedup.append((label, start))
    return dedup


def run_one(args: argparse.Namespace, label: str, start_offset: int, out_dir: Path, window_index: int) -> dict[str, Any]:
    case_dir = out_dir / f"{label}_offset_{start_offset:04d}s"
    ros_domain_id = int(args.ros_domain_base) + int(window_index)
    cmd = [
        "bash",
        str(Path(args.workspace) / "scripts/run_detector_ab_bag.sh"),
        "--workspace",
        args.workspace,
        "--bag",
        args.bag,
        "--duration",
        str(args.duration),
        "--warmup-frames",
        str(args.warmup_frames),
        "--start-offset",
        str(start_offset),
        "--ros-domain-id",
        str(ros_domain_id),
        "--out-dir",
        str(case_dir),
    ]
    if args.baseline_params:
        cmd.extend(["--baseline-params", args.baseline_params])
    if args.candidate_params:
        cmd.extend(["--candidate-params", args.candidate_params])
    print("+ " + " ".join(cmd))
    case_dir.mkdir(parents=True, exist_ok=True)
    (case_dir / "window_command.txt").write_text(" ".join(cmd) + "\n", encoding="utf-8")
    if args.dry_run:
        return {
            "label": label,
            "start_offset_sec": start_offset,
            "ros_domain_id": ros_domain_id,
            "case_dir": str(case_dir),
            "status": "dry_run",
        }

    with (case_dir / "window_stdout.log").open("w", encoding="utf-8") as f:
        proc = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, text=True)

    report = read_json(case_dir / "compare_report.json")
    if report is None:
        return {
            "label": label,
            "start_offset_sec": start_offset,
            "ros_domain_id": ros_domain_id,
            "case_dir": str(case_dir),
            "status": "blocked" if proc.returncode != 0 else "fail",
            "reason": "missing compare_report.json",
        }
    status = report.get("status") or ("pass" if report.get("pass") else "fail")
    reason_items = report.get("blocked_reasons") or report.get("failures") or []
    return {
        "label": label,
        "start_offset_sec": start_offset,
        "ros_domain_id": ros_domain_id,
        "case_dir": str(case_dir),
        "status": status,
        "reason": "; ".join(reason_items),
        "topic_hz_baseline": report.get("baseline", {}).get("topic_hz"),
        "topic_hz_candidate": report.get("candidate", {}).get("topic_hz"),
        "avg_latency_baseline": report.get("baseline", {}).get("latency", {}).get("avg_ms_steady"),
        "avg_latency_candidate": report.get("candidate", {}).get("latency", {}).get("avg_ms_steady"),
        "relative_precision_like": report.get("relative_candidate_vs_baseline", {}).get("precision_like"),
        "relative_recall_like": report.get("relative_candidate_vs_baseline", {}).get("recall_like"),
    }


def fmt(value: Any, digits: int = 2) -> str:
    if value is None:
        return "N/A"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def pct(value: Any) -> str:
    if value is None:
        return "N/A"
    return f"{float(value) * 100.0:.2f}%"


def write_summary(out_dir: Path, rows: list[dict[str, Any]], args: argparse.Namespace) -> None:
    counts = Counter(row["status"] for row in rows)
    lines: list[str] = []
    lines.append("# Detector A/B Window Summary")
    lines.append("")
    lines.append(f"- bag: `{args.bag}`")
    lines.append(f"- duration_sec: `{args.duration}`")
    lines.append(f"- warmup_frames: `{args.warmup_frames}`")
    lines.append(f"- ros_domain_base: `{args.ros_domain_base}`")
    lines.append(
        f"- pass/fail/blocked/dry_run: `{counts.get('pass', 0)}/{counts.get('fail', 0)}/{counts.get('blocked', 0)}/{counts.get('dry_run', 0)}`"
    )
    lines.append("")
    lines.append("| label | offset sec | ROS domain | status | reason | baseline hz | candidate hz | baseline latency | candidate latency | precision-like | recall-like |")
    lines.append("| --- | ---: | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |")
    for row in rows:
        lines.append(
            f"| {row['label']} | {row['start_offset_sec']} | {row.get('ros_domain_id', 'N/A')} | {row['status']} | {row.get('reason', '')} | "
            f"{fmt(row.get('topic_hz_baseline'))} | {fmt(row.get('topic_hz_candidate'))} | "
            f"{fmt(row.get('avg_latency_baseline'))} | {fmt(row.get('avg_latency_candidate'))} | "
            f"{pct(row.get('relative_precision_like'))} | {pct(row.get('relative_recall_like'))} |"
        )
    lines.append("")
    lines.append("## Evidence")
    lines.append("")
    for row in rows:
        lines.append(f"- {row['label']}: `{row['case_dir']}`")
    (out_dir / "window_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (out_dir / "window_summary.json").write_text(
        json.dumps({"settings": vars(args), "results": rows}, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(f"[run_detector_ab_windows] wrote {out_dir / 'window_summary.md'}")


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir) if args.out_dir else ROOT / "runs" / f"detector_ab_windows_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.offsets:
        labels = args.window_labels if args.window_labels else [f"w{i+1}" for i in range(len(args.offsets))]
        windows = list(zip(labels, args.offsets, strict=False))
    else:
        windows = suggest_offsets(Path(args.candidate_csv), args.duration)

    rows: list[dict[str, Any]] = []
    for idx, (label, start_offset) in enumerate(windows):
        rows.append(run_one(args, label, int(start_offset), out_dir, idx))

    write_summary(out_dir, rows, args)
    if any(row["status"] == "fail" for row in rows):
        raise SystemExit(2)


if __name__ == "__main__":
    main()
