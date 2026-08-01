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
    "baseline": {"roi": False, "imgsz": 960, "roi_y_min_ratio": 0.0},
    "roi_030": {"roi": True, "imgsz": 960, "roi_y_min_ratio": 0.30},
    "roi_035": {"roi": True, "imgsz": 960, "roi_y_min_ratio": 0.35},
    "roi_030_768": {"roi": True, "imgsz": 768, "roi_y_min_ratio": 0.30},
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run ROI + imgsz A/B evaluation on the fixed validation set.")
    p.add_argument("--model", default=str(DEFAULT_MODEL))
    p.add_argument("--dataset-root", default=str(DEFAULT_DATASET))
    p.add_argument("--split", choices=["train", "val", "test"], default="val")
    p.add_argument("--conf", type=float, default=0.25)
    p.add_argument("--iou", type=float, default=0.5)
    p.add_argument("--max-images", type=int, default=0)
    p.add_argument("--out-dir", default="")
    p.add_argument("--skip-overcast", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    return p.parse_args()


def run_cmd(cmd: list[str], log_path: Path, dry_run: bool) -> int:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    print("+ " + " ".join(cmd))
    if dry_run:
        log_path.write_text("DRY RUN\n" + " ".join(cmd) + "\n", encoding="utf-8")
        return 0
    with log_path.open("w", encoding="utf-8") as f:
        proc = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, text=True)
    return proc.returncode


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def fmt_pct(value: float | None) -> str:
    if value is None:
        return "N/A"
    return f"{value * 100.0:.2f}%"


def roi_eval_cmd(args: argparse.Namespace, out_json: Path, case_name: str, case: dict[str, Any], mode: str) -> list[str]:
    cmd = [
        sys.executable,
        str(ROOT / "scripts/eval_detection_with_roi.py"),
        "--model",
        str(args.model),
        "--dataset-root",
        str(args.dataset_root),
        "--split",
        args.split,
        "--conf",
        str(args.conf),
        "--iou",
        str(args.iou),
        "--imgsz",
        str(case["imgsz"]),
        "--mode",
        mode,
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


def compare_cmd(baseline_json: Path, candidate_json: Path, out_prefix: Path) -> list[str]:
    return [
        sys.executable,
        str(ROOT / "scripts/compare_eval_reports.py"),
        "--baseline-json",
        str(baseline_json),
        "--candidate-json",
        str(candidate_json),
        "--out-md",
        str(out_prefix.with_suffix(".md")),
        "--out-json",
        str(out_prefix.with_suffix(".json")),
    ]


def write_summary(out_dir: Path, case_reports: dict[str, dict[str, Any]], skip_overcast: bool) -> None:
    lines: list[str] = []
    lines.append("# ROI + imgsz A/B Summary")
    lines.append("")
    lines.append("| case | roi | imgsz | raw tiny P/R | raw BLUE P/R | raw RED P/R | raw YELLOW_SMALL P/R |")
    lines.append("| --- | --- | ---: | ---: | ---: | ---: | ---: |")
    for case_name in CASES:
        raw = case_reports[case_name]["raw"]
        roi_enabled = raw.get("roi", {}).get("enabled", False)
        imgsz = raw.get("imgsz")
        tiny = raw["sizes"]["tiny"]
        blue = raw["classes"]["BLUE"]
        red = raw["classes"]["RED"]
        ys = raw["classes"]["YELLOW_SMALL"]
        lines.append(
            f"| {case_name} | {'on' if roi_enabled else 'off'} | {imgsz} | "
            f"{fmt_pct(tiny['precision'])}/{fmt_pct(tiny['recall'])} | "
            f"{fmt_pct(blue['precision'])}/{fmt_pct(blue['recall'])} | "
            f"{fmt_pct(red['precision'])}/{fmt_pct(red['recall'])} | "
            f"{fmt_pct(ys['precision'])}/{fmt_pct(ys['recall'])} |"
        )

    if not skip_overcast:
        lines.append("")
        lines.append("| case | overcast tiny P/R | overcast BLUE P/R | overcast RED P/R | overcast YELLOW_SMALL P/R |")
        lines.append("| --- | ---: | ---: | ---: | ---: |")
        for case_name in CASES:
            over = case_reports[case_name]["overcast_sim"]
            tiny = over["sizes"]["tiny"]
            blue = over["classes"]["BLUE"]
            red = over["classes"]["RED"]
            ys = over["classes"]["YELLOW_SMALL"]
            lines.append(
                f"| {case_name} | "
                f"{fmt_pct(tiny['precision'])}/{fmt_pct(tiny['recall'])} | "
                f"{fmt_pct(blue['precision'])}/{fmt_pct(blue['recall'])} | "
                f"{fmt_pct(red['precision'])}/{fmt_pct(red['recall'])} | "
                f"{fmt_pct(ys['precision'])}/{fmt_pct(ys['recall'])} |"
            )
    lines.append("")
    lines.append("## Compare Reports")
    lines.append("")
    for case_name in CASES:
        if case_name == "baseline":
            continue
        lines.append(f"- {case_name}: `{out_dir / (case_name + '_vs_baseline.md')}`")
    (out_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[run_roi_ab_eval] wrote summary: {out_dir / 'summary.md'}")


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir) if args.out_dir else ROOT / "runs" / f"roi_ab_eval_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    out_dir.mkdir(parents=True, exist_ok=True)

    case_reports: dict[str, dict[str, Any]] = {}
    for case_name, case in CASES.items():
        case_dir = out_dir / case_name
        case_dir.mkdir(parents=True, exist_ok=True)
        case_reports[case_name] = {}
        for mode in (["raw"] if args.skip_overcast else ["raw", "overcast_sim"]):
            out_json = case_dir / f"eval_{mode}.json"
            cmd = roi_eval_cmd(args, out_json, case_name, case, mode)
            rc = run_cmd(cmd, case_dir / f"{mode}.log", args.dry_run)
            if rc != 0:
                raise SystemExit(f"case={case_name} mode={mode} failed, see {case_dir / f'{mode}.log'}")
            if not args.dry_run:
                case_reports[case_name][mode] = read_json(out_json)

    if args.dry_run:
        print(f"[run_roi_ab_eval] dry_run out_dir={out_dir}")
        return

    baseline_raw = out_dir / "baseline" / "eval_raw.json"
    for case_name in CASES:
        if case_name == "baseline":
            continue
        candidate_raw = out_dir / case_name / "eval_raw.json"
        cmd = compare_cmd(baseline_raw, candidate_raw, out_dir / f"{case_name}_vs_baseline")
        rc = run_cmd(cmd, out_dir / f"{case_name}_vs_baseline.log", args.dry_run)
        if rc != 0:
            raise SystemExit(f"compare failed for {case_name}")

    write_summary(out_dir, case_reports, args.skip_overcast)


if __name__ == "__main__":
    main()
