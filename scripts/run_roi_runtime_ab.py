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
DEFAULT_MODEL = ROOT / "runs/cone_round2_r2_gpu_20260401_e80_continue_1002/weights/best.pt"
DEFAULT_DATASET = ROOT / "data/cone_round2_v2_controlled_20260401_090142"


CASES = {
    "baseline_960": {"roi": False, "imgsz": 960, "roi_y_min_ratio": 0.0},
    "roi_030_960": {"roi": True, "imgsz": 960, "roi_y_min_ratio": 0.30},
    "roi_030_768": {"roi": True, "imgsz": 768, "roi_y_min_ratio": 0.30},
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Benchmark runtime for baseline vs ROI cases on the fixed validation split."
    )
    p.add_argument("--model", default=str(DEFAULT_MODEL))
    p.add_argument("--dataset-root", default=str(DEFAULT_DATASET))
    p.add_argument("--split", choices=["train", "val", "test"], default="val")
    p.add_argument("--conf", type=float, default=0.25)
    p.add_argument("--max-images", type=int, default=0)
    p.add_argument("--warmup-images", type=int, default=20)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--out-dir", default="")
    p.add_argument("--dry-run", action="store_true")
    return p.parse_args()


def run_cmd(cmd: list[str], log_path: Path, dry_run: bool) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    print("+ " + " ".join(cmd))
    if dry_run:
        log_path.write_text("DRY RUN\n" + " ".join(cmd) + "\n", encoding="utf-8")
        return
    with log_path.open("w", encoding="utf-8") as f:
        proc = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, text=True)
    if proc.returncode != 0:
        raise SystemExit(f"command failed with exit code {proc.returncode}; see {log_path}")


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def pct(delta: float) -> str:
    return f"{delta * 100.0:+.2f}%"


def delta_ratio(candidate: float, baseline: float) -> float:
    if baseline <= 0.0:
        return 0.0
    return (candidate - baseline) / baseline


def decision_label(avg_delta: float, p95_delta: float) -> str:
    if avg_delta <= -0.03 and p95_delta <= 0.02:
        return "faster"
    if avg_delta <= 0.05 and p95_delta <= 0.10:
        return "latency_preserved"
    return "slower"


def bench_cmd(args: argparse.Namespace, out_json: Path, case_name: str, case: dict[str, Any]) -> list[str]:
    cmd = [
        sys.executable,
        str(ROOT / "scripts/benchmark_roi_latency.py"),
        "--model",
        str(args.model),
        "--dataset-root",
        str(args.dataset_root),
        "--split",
        args.split,
        "--conf",
        str(args.conf),
        "--imgsz",
        str(case["imgsz"]),
        "--warmup-images",
        str(args.warmup_images),
        "--repeats",
        str(args.repeats),
        "--case-name",
        case_name,
        "--dedupe-base-frames",
        "--out-json",
        str(out_json),
    ]
    if args.max_images > 0:
        cmd.extend(["--max-images", str(args.max_images)])
    if case["roi"]:
        cmd.extend(
            [
                "--roi-crop-enabled",
                "--roi-x-min-ratio",
                "0.0",
                "--roi-x-max-ratio",
                "1.0",
                "--roi-y-min-ratio",
                str(case["roi_y_min_ratio"]),
                "--roi-y-max-ratio",
                "1.0",
            ]
        )
    return cmd


def write_summary(out_dir: Path, reports: dict[str, dict[str, Any]]) -> None:
    baseline = reports["baseline_960"]["summary"]
    base_avg = float(baseline["total"]["avg_ms"])
    base_p95 = float(baseline["total"]["p95_ms"])
    base_fps = float(baseline["estimated_fps_from_avg_total"])

    lines: list[str] = []
    lines.append("# ROI Runtime Benchmark Summary")
    lines.append("")
    lines.append("This benchmark preloads images into memory and measures `ROI crop -> YOLO forward -> remap/post`.")
    lines.append("Disk I/O and ROS2 publish/subscription overhead are intentionally excluded.")
    lines.append("")
    lines.append("| case | roi | imgsz | avg total ms | p95 total ms | avg infer ms | est. FPS | avg detections/img | decision vs baseline |")
    lines.append("| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |")
    for case_name in CASES:
        report = reports[case_name]["summary"]
        case = CASES[case_name]
        avg_total = float(report["total"]["avg_ms"])
        p95_total = float(report["total"]["p95_ms"])
        avg_infer = float(report["infer"]["avg_ms"])
        fps = float(report["estimated_fps_from_avg_total"])
        decision = "baseline"
        if case_name != "baseline_960":
            decision = decision_label(delta_ratio(avg_total, base_avg), delta_ratio(p95_total, base_p95))
        lines.append(
            f"| {case_name} | {'on' if case['roi'] else 'off'} | {case['imgsz']} | "
            f"{avg_total:.2f} | {p95_total:.2f} | {avg_infer:.2f} | {fps:.2f} | "
            f"{report['avg_detections_per_image']:.2f} | {decision} |"
        )

    lines.append("")
    lines.append("## Deltas vs baseline_960")
    lines.append("")
    lines.append("| case | avg total delta | p95 total delta | FPS delta |")
    lines.append("| --- | ---: | ---: | ---: |")
    for case_name in CASES:
        if case_name == "baseline_960":
            continue
        report = reports[case_name]["summary"]
        avg_total = float(report["total"]["avg_ms"])
        p95_total = float(report["total"]["p95_ms"])
        fps = float(report["estimated_fps_from_avg_total"])
        lines.append(
            f"| {case_name} | {pct(delta_ratio(avg_total, base_avg))} | "
            f"{pct(delta_ratio(p95_total, base_p95))} | {pct(delta_ratio(fps, base_fps))} |"
        )

    lines.append("")
    lines.append("## Evidence Files")
    lines.append("")
    for case_name in CASES:
        lines.append(f"- {case_name}: `{out_dir / case_name / 'benchmark.json'}`")
    lines.append("")
    lines.append("## Current Interpretation")
    lines.append("")
    lines.append("- `roi_030_960` is the accuracy winner. This benchmark checks whether it also preserves latency.")
    lines.append("- `roi_030_768` quantifies the speed upside of dropping imgsz, but it must still be read together with the earlier accuracy A/B failure.")
    lines.append("")
    (out_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[run_roi_runtime_ab] wrote summary: {out_dir / 'summary.md'}")


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir) if args.out_dir else ROOT / "runs" / f"roi_runtime_ab_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    out_dir.mkdir(parents=True, exist_ok=True)

    reports: dict[str, dict[str, Any]] = {}
    for case_name, case in CASES.items():
        case_dir = out_dir / case_name
        case_dir.mkdir(parents=True, exist_ok=True)
        out_json = case_dir / "benchmark.json"
        run_cmd(bench_cmd(args, out_json, case_name, case), case_dir / "benchmark.log", args.dry_run)
        if not args.dry_run:
            reports[case_name] = read_json(out_json)

    metadata = {
        "model": str(args.model),
        "dataset_root": str(args.dataset_root),
        "split": args.split,
        "conf": args.conf,
        "max_images": args.max_images,
        "warmup_images": args.warmup_images,
        "repeats": args.repeats,
        "cases": CASES,
        "dry_run": args.dry_run,
    }
    (out_dir / "metadata.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    if args.dry_run:
        print(f"[run_roi_runtime_ab] dry run output: {out_dir}")
        return

    write_summary(out_dir, reports)


if __name__ == "__main__":
    main()
