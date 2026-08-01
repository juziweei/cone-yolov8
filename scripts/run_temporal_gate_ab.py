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
    "roi_030": {
        "roi": True,
        "imgsz": 960,
        "infer_conf": 0.25,
        "gate": False,
        "candidate_min_conf": 0.25,
        "min_area_px": 0.0,
        "stable_frames": 1,
        "match_dist_px": 40.0,
    },
    "roi_030_lowconf_s1": {
        "roi": True,
        "imgsz": 960,
        "infer_conf": 0.15,
        "gate": True,
        "candidate_min_conf": 0.15,
        "min_area_px": 50.0,
        "stable_frames": 1,
        "match_dist_px": 40.0,
    },
    "roi_030_lowconf_s2": {
        "roi": True,
        "imgsz": 960,
        "infer_conf": 0.15,
        "gate": True,
        "candidate_min_conf": 0.15,
        "min_area_px": 50.0,
        "stable_frames": 2,
        "match_dist_px": 40.0,
    },
    "roi_030_lowconf_s3": {
        "roi": True,
        "imgsz": 960,
        "infer_conf": 0.15,
        "gate": True,
        "candidate_min_conf": 0.15,
        "min_area_px": 50.0,
        "stable_frames": 3,
        "match_dist_px": 40.0,
        "rescue_class_names": [],
    },
    "roi_030_lowconf_s2_blue_red": {
        "roi": True,
        "imgsz": 960,
        "infer_conf": 0.15,
        "gate": True,
        "candidate_min_conf": 0.15,
        "min_area_px": 50.0,
        "stable_frames": 2,
        "match_dist_px": 40.0,
        "rescue_class_names": ["BLUE", "RED"],
    },
    "roi_030_lowconf_s3_blue_red": {
        "roi": True,
        "imgsz": 960,
        "infer_conf": 0.15,
        "gate": True,
        "candidate_min_conf": 0.15,
        "min_area_px": 50.0,
        "stable_frames": 3,
        "match_dist_px": 40.0,
        "rescue_class_names": ["BLUE", "RED"],
    },
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Run temporal low-confidence gate A/B on the de-duplicated, sequence-ordered validation split."
    )
    p.add_argument("--model", default=str(DEFAULT_MODEL))
    p.add_argument("--dataset-root", default=str(DEFAULT_DATASET))
    p.add_argument("--split", choices=["train", "val", "test"], default="val")
    p.add_argument("--conf", type=float, default=0.25)
    p.add_argument("--iou", type=float, default=0.5)
    p.add_argument("--max-images", type=int, default=0)
    p.add_argument("--max-frame-gap", type=int, default=8)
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


def eval_cmd(args: argparse.Namespace, out_json: Path, case: dict[str, Any]) -> list[str]:
    cmd = [
        sys.executable,
        str(ROOT / "scripts/eval_temporal_low_conf.py"),
        "--model",
        str(args.model),
        "--dataset-root",
        str(args.dataset_root),
        "--split",
        args.split,
        "--conf",
        str(args.conf),
        "--infer-conf",
        str(case["infer_conf"]),
        "--iou",
        str(args.iou),
        "--imgsz",
        str(case["imgsz"]),
        "--mode",
        "raw",
        "--dedupe-base-frames",
        "--max-frame-gap",
        str(args.max_frame_gap),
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
                "0.30",
                "--roi-y-max-ratio",
                "1.0",
            ]
        )
    if case["gate"]:
        cmd.extend(
            [
                "--low-conf-gate-enabled",
                "--low-conf-candidate-min-conf",
                str(case["candidate_min_conf"]),
                "--low-conf-min-area-px",
                str(case["min_area_px"]),
                "--low-conf-stable-frames",
                str(case["stable_frames"]),
                "--low-conf-match-dist-px",
                str(case["match_dist_px"]),
            ]
        )
        if case.get("rescue_class_names"):
            cmd.append("--rescue-class-names")
            cmd.extend(case["rescue_class_names"])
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


def fmt_pct(value: float | None) -> str:
    if value is None:
        return "N/A"
    return f"{value * 100.0:.2f}%"


def write_summary(out_dir: Path, reports: dict[str, dict[str, Any]], max_frame_gap: int) -> None:
    lines: list[str] = []
    lines.append("# Temporal Low-Confidence Gate Summary")
    lines.append("")
    lines.append("This experiment de-duplicates the validation split by base frame before evaluation.")
    lines.append("Reason: every source frame appears 3 times with different `rf` hashes; keeping all duplicates would falsely make temporal matching trivial.")
    lines.append(f"History resets when ordered frames in the same bag have a gap larger than `{max_frame_gap}`.")
    lines.append("")
    lines.append("| case | infer conf | gate | stable frames | rescued low-conf | raw tiny P/R | raw BLUE P/R | raw RED P/R | raw YELLOW_SMALL P/R |")
    lines.append("| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |")
    for case_name, case in CASES.items():
        report = reports[case_name]
        tiny = report["sizes"]["tiny"]
        blue = report["classes"]["BLUE"]
        red = report["classes"]["RED"]
        ys = report["classes"]["YELLOW_SMALL"]
        gate = report["temporal_gate"]
        lines.append(
            f"| {case_name} | {report['infer_conf']:.2f} | {'on' if gate['enabled'] else 'off'} | "
            f"{gate['stable_frames']} | {gate['rescued_low_conf_total']} | "
            f"{fmt_pct(tiny['precision'])}/{fmt_pct(tiny['recall'])} | "
            f"{fmt_pct(blue['precision'])}/{fmt_pct(blue['recall'])} | "
            f"{fmt_pct(red['precision'])}/{fmt_pct(red['recall'])} | "
            f"{fmt_pct(ys['precision'])}/{fmt_pct(ys['recall'])} |"
        )

    lines.append("")
    lines.append("## Sequence Eval Metadata")
    lines.append("")
    base_meta = reports["roi_030"]["sequence_eval"]
    lines.append(f"- unique_frames_evaluated: `{reports['roi_030']['evaluated_images']}`")
    lines.append(f"- sequences: `{base_meta['sequences']}`")
    lines.append(f"- duplicate_skips: `{base_meta['duplicate_skips']}`")
    lines.append(f"- resets_due_sequence: `{base_meta['resets_due_sequence']}`")
    lines.append(f"- resets_due_gap: `{base_meta['resets_due_gap']}`")
    lines.append("")
    lines.append("## Compare Reports vs roi_030")
    lines.append("")
    for case_name in CASES:
        if case_name == "roi_030":
            continue
        lines.append(f"- {case_name}: `{out_dir / (case_name + '_vs_roi_030.md')}`")
    (out_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[run_temporal_gate_ab] wrote summary: {out_dir / 'summary.md'}")


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir) if args.out_dir else ROOT / "runs" / f"temporal_gate_ab_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    out_dir.mkdir(parents=True, exist_ok=True)

    reports: dict[str, dict[str, Any]] = {}
    for case_name, case in CASES.items():
        case_dir = out_dir / case_name
        case_dir.mkdir(parents=True, exist_ok=True)
        out_json = case_dir / "eval_raw.json"
        run_cmd(eval_cmd(args, out_json, case), case_dir / "raw.log", args.dry_run)
        if not args.dry_run:
            reports[case_name] = read_json(out_json)

    metadata = {
        "model": str(args.model),
        "dataset_root": str(args.dataset_root),
        "split": args.split,
        "conf": args.conf,
        "iou": args.iou,
        "max_images": args.max_images,
        "max_frame_gap": args.max_frame_gap,
        "cases": CASES,
        "dry_run": args.dry_run,
    }
    (out_dir / "metadata.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    if args.dry_run:
        print(f"[run_temporal_gate_ab] dry run output: {out_dir}")
        return

    baseline_json = out_dir / "roi_030" / "eval_raw.json"
    for case_name in CASES:
        if case_name == "roi_030":
            continue
        run_cmd(
            compare_cmd(baseline_json, out_dir / case_name / "eval_raw.json", out_dir / f"{case_name}_vs_roi_030"),
            out_dir / f"{case_name}_vs_roi_030.log",
            args.dry_run,
        )

    write_summary(out_dir, reports, args.max_frame_gap)


if __name__ == "__main__":
    main()
