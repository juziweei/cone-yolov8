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


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Run the stage-1 improvement baseline: raw/overcast per-class metrics and an evidence report."
    )
    p.add_argument("--model", default=str(DEFAULT_MODEL), help="YOLO .pt model path")
    p.add_argument("--dataset-root", default=str(DEFAULT_DATASET), help="Dataset root containing cone.yaml")
    p.add_argument("--split", choices=["train", "val", "test"], default="val")
    p.add_argument("--conf", type=float, default=0.25)
    p.add_argument("--iou", type=float, default=0.5)
    p.add_argument("--imgsz", type=int, default=960)
    p.add_argument("--max-images", type=int, default=0)
    p.add_argument("--out-dir", default="", help="Output directory. Default: runs/improvement_baseline_<timestamp>")
    p.add_argument("--sat-scale", type=float, default=0.55)
    p.add_argument("--val-scale", type=float, default=0.90)
    p.add_argument("--gamma", type=float, default=1.15)
    p.add_argument("--skip-overcast", action="store_true", help="Only run raw evaluation")
    p.add_argument("--dry-run", action="store_true", help="Print commands without running them")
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
        raise SystemExit(f"Command failed with exit code {proc.returncode}; see {log_path}")


def read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def fmt_pct(value: float | None) -> str:
    if value is None:
        return "N/A"
    return f"{value * 100.0:.2f}%"


def class_rows(raw: dict[str, Any], overcast: dict[str, Any] | None) -> list[str]:
    raw_classes = raw.get("classes", {})
    over_classes = {} if overcast is None else overcast.get("classes", {})
    names = sorted(set(raw_classes.keys()) | set(over_classes.keys()))
    rows = [
        "| class | raw precision | raw recall | overcast precision | overcast recall | recall delta |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name in names:
        r = raw_classes.get(name, {})
        o = over_classes.get(name, {})
        raw_p = r.get("precision")
        raw_r = r.get("recall")
        over_p = o.get("precision")
        over_r = o.get("recall")
        delta = None
        if raw_r is not None and over_r is not None:
            delta = over_r - raw_r
        rows.append(
            f"| {name} | {fmt_pct(raw_p)} | {fmt_pct(raw_r)} | "
            f"{fmt_pct(over_p)} | {fmt_pct(over_r)} | {fmt_pct(delta)} |"
        )
    return rows


def write_report(args: argparse.Namespace, out_dir: Path, raw_json: Path, overcast_json: Path | None) -> None:
    raw = read_json(raw_json)
    overcast = None if overcast_json is None else read_json(overcast_json)
    report = out_dir / "baseline_report.md"

    lines: list[str] = []
    lines.append("# Improvement Baseline Report")
    lines.append("")
    lines.append("## Inputs")
    lines.append("")
    lines.append(f"- model: `{args.model}`")
    lines.append(f"- dataset_root: `{args.dataset_root}`")
    lines.append(f"- split: `{args.split}`")
    lines.append(f"- conf: `{args.conf}`")
    lines.append(f"- iou: `{args.iou}`")
    lines.append(f"- imgsz: `{args.imgsz}`")
    if args.max_images > 0:
        lines.append(f"- max_images: `{args.max_images}`")
    lines.append("")
    lines.append("## Per-Class Metrics")
    lines.append("")
    lines.extend(class_rows(raw, overcast))
    lines.append("")
    lines.append("## Evidence Files")
    lines.append("")
    lines.append(f"- raw_json: `{raw_json}`")
    if overcast_json is not None:
        lines.append(f"- overcast_json: `{overcast_json}`")
    lines.append(f"- raw_log: `{out_dir / 'raw_eval.log'}`")
    if overcast_json is not None:
        lines.append(f"- overcast_log: `{out_dir / 'overcast_eval.log'}`")
    lines.append("")
    lines.append("## Required Human Confirmation")
    lines.append("")
    lines.append("- Confirm this dataset is representative of the real deployment scenes.")
    lines.append("- Confirm which classes/scenes should be optimized first: BLUE, RED, YELLOW_SMALL, or far tiny cones.")
    lines.append("- Confirm acceptable tradeoff: how much precision drop is tolerable for higher recall.")
    lines.append("- Select 2-4 rosbag files for online A/B validation.")
    lines.append("")
    lines.append("## Recommended Next Experiments")
    lines.append("")
    lines.append("1. ROI A/B: baseline vs `roi_y_min_ratio=0.30` and `0.35`.")
    lines.append("2. Hard-case mining: rank low-confidence/tiny/low-saturation frames for manual spot check.")
    lines.append("3. SAHI pseudo-label pass on far/tiny-cone images.")
    lines.append("4. Color-head prototype if BLUE/RED precision remains the main blocker.")
    report.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[baseline] wrote report: {report}")


def main() -> None:
    args = parse_args()
    model = Path(args.model)
    dataset = Path(args.dataset_root)
    if not model.exists():
        raise SystemExit(f"model not found: {model}")
    if not dataset.exists():
        raise SystemExit(f"dataset root not found: {dataset}")

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = Path(args.out_dir) if args.out_dir else ROOT / "runs" / f"improvement_baseline_{stamp}"
    out_dir.mkdir(parents=True, exist_ok=True)

    raw_json = out_dir / "eval_raw.json"
    raw_cmd = [
        sys.executable,
        str(ROOT / "scripts/eval_detection_by_class.py"),
        "--model",
        str(model),
        "--dataset-root",
        str(dataset),
        "--split",
        args.split,
        "--conf",
        str(args.conf),
        "--iou",
        str(args.iou),
        "--imgsz",
        str(args.imgsz),
        "--mode",
        "raw",
        "--out-json",
        str(raw_json),
    ]
    if args.max_images > 0:
        raw_cmd.extend(["--max-images", str(args.max_images)])
    run_cmd(raw_cmd, out_dir / "raw_eval.log", args.dry_run)

    overcast_json: Path | None = None
    if not args.skip_overcast:
        overcast_json = out_dir / "eval_overcast.json"
        over_cmd = [
            sys.executable,
            str(ROOT / "scripts/eval_detection_by_class.py"),
            "--model",
            str(model),
            "--dataset-root",
            str(dataset),
            "--split",
            args.split,
            "--conf",
            str(args.conf),
            "--iou",
            str(args.iou),
            "--imgsz",
            str(args.imgsz),
            "--mode",
            "overcast_sim",
            "--sat-scale",
            str(args.sat_scale),
            "--val-scale",
            str(args.val_scale),
            "--gamma",
            str(args.gamma),
            "--out-json",
            str(overcast_json),
        ]
        if args.max_images > 0:
            over_cmd.extend(["--max-images", str(args.max_images)])
        run_cmd(over_cmd, out_dir / "overcast_eval.log", args.dry_run)

    metadata = {
        "model": str(model),
        "dataset_root": str(dataset),
        "split": args.split,
        "conf": args.conf,
        "iou": args.iou,
        "imgsz": args.imgsz,
        "max_images": args.max_images,
        "raw_json": str(raw_json),
        "overcast_json": "" if overcast_json is None else str(overcast_json),
        "dry_run": args.dry_run,
    }
    (out_dir / "metadata.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    if not args.dry_run:
        write_report(args, out_dir, raw_json, overcast_json)
    else:
        print(f"[baseline] dry run output: {out_dir}")


if __name__ == "__main__":
    main()
