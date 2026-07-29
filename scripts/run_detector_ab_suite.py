#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BAGS = [
    ROOT / "rosbag/rosbag2_2026_05_10-15_02_50",
    ROOT / "rosbag/rosbag2_2026_05_05-09_00_19",
]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Run detector baseline-vs-candidate rosbag A/B over multiple bags and summarize pass/fail/blocked status."
    )
    p.add_argument("--workspace", default=str(ROOT))
    p.add_argument("--bags", nargs="*", default=[str(p) for p in DEFAULT_BAGS])
    p.add_argument("--baseline-params", default="")
    p.add_argument("--candidate-params", default="")
    p.add_argument("--duration", type=int, default=30)
    p.add_argument("--bag-rate", type=float, default=1.0)
    p.add_argument("--warmup-frames", type=int, default=10)
    p.add_argument("--out-dir", default="")
    p.add_argument("--continue-on-fail", action="store_true")
    p.add_argument("--summarize-existing", action="store_true", help="Rebuild suite summary from existing per-bag directories without rerunning ROS")
    p.add_argument("--dry-run", action="store_true")
    return p.parse_args()


def read_json(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def read_tail(path: Path, max_chars: int = 4000) -> str:
    if not path.exists():
        return ""
    txt = path.read_text(encoding="utf-8", errors="ignore")
    return txt[-max_chars:]


def bag_name(path: Path) -> str:
    return path.name.rstrip("/")


def classify_failure(case_dir: Path, returncode: int) -> tuple[str, str]:
    logs = []
    for rel in (
        "baseline/bag.log",
        "candidate/bag.log",
        "baseline/detector.log",
        "candidate/detector.log",
        "compare_stdout.log",
    ):
        logs.append(read_tail(case_dir / rel))
    combined = "\n".join(logs)
    if "database disk image is malformed" in combined or "SQLite error (11)" in combined:
        return "blocked", "rosbag sqlite database is malformed"
    if "Operation not permitted" in combined and "TRANSPORT_UDP" in combined:
        return "blocked", "ROS/DDS socket denied by runtime environment"
    if "detector failed" in combined:
        return "fail", "detector failed to start"
    return "fail", f"A/B command exited with {returncode}"


def report_has_no_runtime_evidence(report: dict[str, Any]) -> bool:
    baseline = report.get("baseline", {})
    candidate = report.get("candidate", {})
    relative = report.get("relative_candidate_vs_baseline", {})
    return (
        float(baseline.get("topic_hz") or 0.0) <= 0.0
        and float(candidate.get("topic_hz") or 0.0) <= 0.0
        and int(baseline.get("latency", {}).get("samples") or 0) == 0
        and int(candidate.get("latency", {}).get("samples") or 0) == 0
        and int(relative.get("aligned_frames") or 0) == 0
    )


def run_one(args: argparse.Namespace, bag: Path, out_dir: Path) -> dict[str, Any]:
    case_dir = out_dir / bag_name(bag)
    cmd = [
        "bash",
        str(Path(args.workspace) / "scripts/run_detector_ab_bag.sh"),
        "--workspace",
        args.workspace,
        "--bag",
        str(bag),
        "--duration",
        str(args.duration),
        "--bag-rate",
        str(args.bag_rate),
        "--warmup-frames",
        str(args.warmup_frames),
        "--out-dir",
        str(case_dir),
    ]
    if args.baseline_params:
        cmd.extend(["--baseline-params", args.baseline_params])
    if args.candidate_params:
        cmd.extend(["--candidate-params", args.candidate_params])

    print("+ " + " ".join(cmd))
    case_dir.mkdir(parents=True, exist_ok=True)
    (case_dir / "suite_command.txt").write_text(" ".join(cmd) + "\n", encoding="utf-8")
    if args.dry_run:
        return {
            "bag": str(bag),
            "case_dir": str(case_dir),
            "status": "dry_run",
            "reason": "",
        }

    with (case_dir / "suite_stdout.log").open("w", encoding="utf-8") as f:
        proc = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, text=True)

    report = read_json(case_dir / "compare_report.json")
    if report is not None:
        if report_has_no_runtime_evidence(report):
            blocked_status, blocked_reason = classify_failure(case_dir, proc.returncode)
            if blocked_status == "blocked":
                return {
                    "bag": str(bag),
                    "case_dir": str(case_dir),
                    "status": "blocked",
                    "reason": blocked_reason,
                }
        status = report.get("status") or ("pass" if report.get("pass") else "fail")
        reason = "; ".join(report.get("blocked_reasons") or report.get("failures") or [])
        return {
            "bag": str(bag),
            "case_dir": str(case_dir),
            "status": status,
            "reason": reason,
            "topic_hz_baseline": report.get("baseline", {}).get("topic_hz"),
            "topic_hz_candidate": report.get("candidate", {}).get("topic_hz"),
            "avg_latency_baseline": report.get("baseline", {}).get("latency", {}).get("avg_ms_steady"),
            "avg_latency_candidate": report.get("candidate", {}).get("latency", {}).get("avg_ms_steady"),
            "relative_precision_like": report.get("relative_candidate_vs_baseline", {}).get("precision_like"),
            "relative_recall_like": report.get("relative_candidate_vs_baseline", {}).get("recall_like"),
        }

    status, reason = classify_failure(case_dir, proc.returncode)
    return {
        "bag": str(bag),
        "case_dir": str(case_dir),
        "status": status,
        "reason": reason,
        "returncode": proc.returncode,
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
    passed = sum(1 for row in rows if row["status"] == "pass")
    failed = sum(1 for row in rows if row["status"] == "fail")
    blocked = sum(1 for row in rows if row["status"] == "blocked")

    lines: list[str] = []
    lines.append("# Detector A/B Suite Summary")
    lines.append("")
    lines.append(f"- duration_sec: `{args.duration}`")
    lines.append(f"- bag_rate: `{args.bag_rate}`")
    lines.append(f"- warmup_frames: `{args.warmup_frames}`")
    lines.append(f"- pass/fail/blocked: `{passed}/{failed}/{blocked}`")
    lines.append("")
    lines.append("| bag | status | reason | baseline hz | candidate hz | baseline latency | candidate latency | precision-like | recall-like |")
    lines.append("| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |")
    for row in rows:
        lines.append(
            f"| {Path(row['bag']).name} | {row['status']} | {row.get('reason', '')} | "
            f"{fmt(row.get('topic_hz_baseline'))} | {fmt(row.get('topic_hz_candidate'))} | "
            f"{fmt(row.get('avg_latency_baseline'))} | {fmt(row.get('avg_latency_candidate'))} | "
            f"{pct(row.get('relative_precision_like'))} | {pct(row.get('relative_recall_like'))} |"
        )
    lines.append("")
    lines.append("## Evidence")
    lines.append("")
    for row in rows:
        lines.append(f"- {Path(row['bag']).name}: `{row['case_dir']}`")

    (out_dir / "suite_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (out_dir / "suite_summary.json").write_text(
        json.dumps({"settings": vars(args), "results": rows}, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(f"[run_detector_ab_suite] wrote {out_dir / 'suite_summary.md'}")


def summarize_existing_one(bag: Path, out_dir: Path) -> dict[str, Any]:
    case_dir = out_dir / bag_name(bag)
    report = read_json(case_dir / "compare_report.json")
    if report is not None:
        if report_has_no_runtime_evidence(report):
            blocked_status, blocked_reason = classify_failure(case_dir, 0)
            if blocked_status == "blocked":
                return {
                    "bag": str(bag),
                    "case_dir": str(case_dir),
                    "status": "blocked",
                    "reason": blocked_reason,
                }
        status = report.get("status") or ("pass" if report.get("pass") else "fail")
        return {
            "bag": str(bag),
            "case_dir": str(case_dir),
            "status": status,
            "reason": "; ".join(report.get("blocked_reasons") or report.get("failures") or []),
            "topic_hz_baseline": report.get("baseline", {}).get("topic_hz"),
            "topic_hz_candidate": report.get("candidate", {}).get("topic_hz"),
            "avg_latency_baseline": report.get("baseline", {}).get("latency", {}).get("avg_ms_steady"),
            "avg_latency_candidate": report.get("candidate", {}).get("latency", {}).get("avg_ms_steady"),
            "relative_precision_like": report.get("relative_candidate_vs_baseline", {}).get("precision_like"),
            "relative_recall_like": report.get("relative_candidate_vs_baseline", {}).get("recall_like"),
        }
    blocked_status, blocked_reason = classify_failure(case_dir, 0)
    return {
        "bag": str(bag),
        "case_dir": str(case_dir),
        "status": blocked_status,
        "reason": blocked_reason,
    }


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir) if args.out_dir else ROOT / "runs" / f"detector_ab_suite_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    out_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, Any]] = []
    for bag_text in args.bags:
        bag = Path(bag_text)
        if not bag.exists():
            row = {
                "bag": str(bag),
                "case_dir": str(out_dir / bag_name(bag)),
                "status": "blocked",
                "reason": "bag path not found",
            }
        elif args.summarize_existing:
            row = summarize_existing_one(bag, out_dir)
        else:
            row = run_one(args, bag, out_dir)
        rows.append(row)
        if row["status"] == "fail" and not args.continue_on_fail:
            break

    write_summary(out_dir, rows, args)
    if any(row["status"] == "fail" for row in rows):
        raise SystemExit(2)


if __name__ == "__main__":
    main()
