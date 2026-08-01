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
DEFAULT_BASELINE_MODEL = ROOT / "runs/cone_round2_r2_gpu_20260401_e80_continue_1002/weights/best.pt"
DEFAULT_FIXED_VAL = ROOT / "data/cone_round2_v2_controlled_20260401_090142"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=(
            "Prepare a manually labeled Roboflow YOLOv8 export for local training/evaluation. "
            "This does not pseudo-label data."
        )
    )
    p.add_argument("--src", required=True, help="Roboflow export dataset root")
    p.add_argument("--dataset-name", default="cone_roboflow_manual_resplit")
    p.add_argument("--out-root", default="", help="Exact output dataset root; default goes under data/")
    p.add_argument("--val-ratio", type=float, default=0.2)
    p.add_argument("--split-mode", choices=["hash", "random"], default="hash")
    p.add_argument("--group-chunk-size", type=int, default=50)
    p.add_argument("--link-mode", choices=["copy", "hardlink", "symlink"], default="copy")
    p.add_argument("--large-box", type=float, default=0.12)
    p.add_argument("--max-review-print", type=int, default=80)
    p.add_argument("--baseline-model", default=str(DEFAULT_BASELINE_MODEL))
    p.add_argument("--fixed-val-dataset", default=str(DEFAULT_FIXED_VAL))
    p.add_argument("--train-epochs", type=int, default=40)
    p.add_argument("--train-imgsz", type=int, default=960)
    p.add_argument("--train-batch", type=int, default=16)
    p.add_argument("--run-name", default="", help="Explicit future training run name")
    p.add_argument("--run-prefix", default="cone_manual_roboflow_ab")
    p.add_argument("--dry-run", action="store_true")
    return p.parse_args()


def timestamped_name(prefix: str) -> str:
    cleaned = "_".join(str(prefix).strip().split()) or "cone_roboflow_manual_resplit"
    return f"{cleaned}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"


def run_cmd(cmd: list[str], log_path: Path, dry_run: bool) -> int:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    print("+ " + " ".join(cmd))
    if dry_run:
        log_path.write_text("DRY RUN\n" + " ".join(cmd) + "\n", encoding="utf-8")
        return 0
    with log_path.open("w", encoding="utf-8") as f:
        proc = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, text=True)
    if proc.returncode != 0:
        print(f"[prepare_roboflow_export] command failed ({proc.returncode}); see {log_path}")
    return proc.returncode


def parse_key_values(log_path: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    if not log_path.exists():
        return out
    for raw in log_path.read_text(encoding="utf-8", errors="replace").splitlines():
        if ":" not in raw:
            continue
        key, value = raw.split(":", 1)
        out[key.strip()] = value.strip()
    return out


def read_validation_stats(log_path: Path) -> dict[str, Any]:
    parsed = parse_key_values(log_path)
    stats: dict[str, Any] = {}
    for key in ("Labels", "Empty labels", "Missing images", "Bad lines", "Bad class ids", "Out-of-bounds bboxes"):
        if key not in parsed:
            continue
        stats[key] = parsed[key]
    return stats


def read_review_stats(log_path: Path) -> dict[str, Any]:
    parsed = parse_key_values(log_path)
    stats: dict[str, Any] = {}
    for key in ("Total boxes reviewed", "Suspicious entries"):
        if key in parsed:
            stats[key] = parsed[key]
    return stats


def command_text(cmd: list[str]) -> str:
    return " \\\n+  ".join(cmd).replace("\n+  ", "\n  ")


def write_report(
    *,
    args: argparse.Namespace,
    src: Path,
    out_root: Path,
    report_dir: Path,
    split_log: Path,
    validate_log: Path,
    review_log: Path,
    train_cmd: list[str],
    eval_cmd: list[str],
    compare_cmd: list[str],
    dry_run: bool,
) -> None:
    split_stats = parse_key_values(split_log)
    validation_stats = read_validation_stats(validate_log)
    review_stats = read_review_stats(review_log)
    cone_yaml = out_root / "cone.yaml"

    lines: list[str] = []
    lines.append("# Roboflow Export Preparation Report")
    lines.append("")
    lines.append("## Inputs")
    lines.append("")
    lines.append(f"- source_export: `{src}`")
    lines.append(f"- output_dataset: `{out_root}`")
    lines.append(f"- dry_run: `{dry_run}`")
    lines.append(f"- val_ratio: `{args.val_ratio}`")
    lines.append(f"- split_mode: `{args.split_mode}`")
    lines.append(f"- group_chunk_size: `{args.group_chunk_size}`")
    lines.append("")
    lines.append("## Generated Dataset")
    lines.append("")
    if split_stats:
        for key in ("Train samples", "Val samples", "Group count", "Boxes written", "Empty labels after filtering", "Dataset yaml"):
            if key in split_stats:
                lines.append(f"- {key}: `{split_stats[key]}`")
    else:
        lines.append("- Split stats are unavailable. Check split log.")
    lines.append("")
    lines.append("## Validation")
    lines.append("")
    if validation_stats:
        for key, value in validation_stats.items():
            lines.append(f"- {key}: `{value}`")
    else:
        lines.append("- Validation stats are unavailable. Check validation log.")
    if review_stats:
        lines.append("")
        lines.append("Review summary:")
        for key, value in review_stats.items():
            lines.append(f"- {key}: `{value}`")
    lines.append("")
    lines.append("## Evidence Files")
    lines.append("")
    lines.append(f"- split_log: `{split_log}`")
    lines.append(f"- validate_log: `{validate_log}`")
    lines.append(f"- review_log: `{review_log}`")
    lines.append(f"- cone_yaml: `{cone_yaml}`")
    lines.append("")
    lines.append("## Human Acceptance Gate")
    lines.append("")
    lines.append("Accept this export for training only if:")
    lines.append("")
    lines.append("1. `Bad lines`, `Bad class ids`, `Missing images`, and `Out-of-bounds bboxes` are zero or explained.")
    lines.append("2. `BLUE`, `RED`, and `YELLOW_SMALL` are represented in train and val.")
    lines.append("3. A manual review of about 50 images confirms class names and boxes are consistent.")
    lines.append("4. The val split contains real hard cases, not only adjacent near-duplicate frames.")
    lines.append("5. The source images are color images, not grayscale compressed frames.")
    lines.append("")
    lines.append("## Next Training Command")
    lines.append("")
    lines.append("```bash")
    lines.append(command_text(train_cmd))
    lines.append("```")
    lines.append("")
    lines.append("## Fixed Validation A/B Command")
    lines.append("")
    lines.append("After training, replace `<new_best_pt>` with the new run's `weights/best.pt` and run:")
    lines.append("")
    lines.append("```bash")
    lines.append(command_text(eval_cmd))
    lines.append("```")
    lines.append("")
    lines.append("## A/B Gate Command")
    lines.append("")
    lines.append("After the fixed validation command finishes, run:")
    lines.append("")
    lines.append("```bash")
    lines.append(command_text(compare_cmd))
    lines.append("```")
    lines.append("")
    lines.append("A model should not be accepted just because training mAP improves. Compare against the fixed baseline report and require at least:")
    lines.append("")
    lines.append("- tiny recall improves without a large precision collapse;")
    lines.append("- `BLUE` / `RED` precision does not degrade materially;")
    lines.append("- `YELLOW_SMALL` recall improves or stays stable;")
    lines.append("- the same fixed validation set and confidence threshold are used.")
    report_path = report_dir / "roboflow_export_preparation_report.md"
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[prepare_roboflow_export] wrote report: {report_path}")

    machine = {
        "source_export": str(src),
        "output_dataset": str(out_root),
        "dry_run": dry_run,
        "split_stats": split_stats,
        "validation_stats": validation_stats,
        "review_stats": review_stats,
        "train_command": train_cmd,
        "fixed_val_eval_command": eval_cmd,
        "ab_compare_command": compare_cmd,
        "report": str(report_path),
    }
    (report_dir / "metadata.json").write_text(json.dumps(machine, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    src = Path(args.src)
    if not args.dry_run and not src.exists():
        raise SystemExit(f"source export not found: {src}")
    out_root = Path(args.out_root) if args.out_root else ROOT / "data" / timestamped_name(args.dataset_name)
    report_dir = ROOT / "runs" / f"roboflow_export_prepare_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    report_dir.mkdir(parents=True, exist_ok=True)

    split_log = report_dir / "split_dataset.log"
    validate_log = report_dir / "validate_dataset.log"
    review_log = report_dir / "review_dataset.log"

    split_cmd = [
        sys.executable,
        str(ROOT / "scripts/split_dataset.py"),
        "--src",
        str(src),
        "--out-root",
        str(out_root),
        "--dataset-name",
        args.dataset_name,
        "--val-ratio",
        str(args.val_ratio),
        "--split-mode",
        args.split_mode,
        "--group-chunk-size",
        str(args.group_chunk_size),
        "--link-mode",
        args.link_mode,
    ]
    rc = run_cmd(split_cmd, split_log, args.dry_run)
    if rc != 0:
        raise SystemExit(rc)

    validate_cmd = [
        sys.executable,
        str(ROOT / "scripts/validate_dataset.py"),
        "--dataset-root",
        str(out_root),
    ]
    rc = run_cmd(validate_cmd, validate_log, args.dry_run)
    if rc != 0:
        raise SystemExit(rc)

    review_cmd = [
        sys.executable,
        str(ROOT / "scripts/review_dataset.py"),
        "--dataset-root",
        str(out_root),
        "--large-box",
        str(args.large_box),
        "--max-print",
        str(args.max_review_print),
    ]
    rc = run_cmd(review_cmd, review_log, args.dry_run)
    if rc != 0:
        raise SystemExit(rc)

    run_name = args.run_name or f"{args.run_prefix}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    train_cmd = [
        "python3",
        str(ROOT / "scripts/train_yolov8n.py"),
        "--data",
        str(out_root / "cone.yaml"),
        "--model",
        str(args.baseline_model),
        "--run-name",
        run_name,
        "--epochs",
        str(args.train_epochs),
        "--imgsz",
        str(args.train_imgsz),
        "--batch",
        str(args.train_batch),
        "--hsv-s",
        "0.65",
        "--hsv-v",
        "0.40",
        "--mosaic",
        "0.35",
        "--close-mosaic",
        "10",
    ]
    eval_cmd = [
        "python3",
        str(ROOT / "scripts/run_improvement_baseline.py"),
        "--model",
        "<new_best_pt>",
        "--dataset-root",
        str(args.fixed_val_dataset),
        "--out-dir",
        str(ROOT / "runs" / f"{run_name}_fixed_val_ab"),
    ]
    compare_cmd = [
        "python3",
        str(ROOT / "scripts/compare_eval_reports.py"),
        "--baseline-json",
        str(ROOT / "runs/improvement_baseline_current/eval_raw.json"),
        "--candidate-json",
        str(ROOT / "runs" / f"{run_name}_fixed_val_ab/eval_raw.json"),
        "--out-md",
        str(ROOT / "runs" / f"{run_name}_fixed_val_ab/ab_compare.md"),
        "--out-json",
        str(ROOT / "runs" / f"{run_name}_fixed_val_ab/ab_compare.json"),
    ]

    write_report(
        args=args,
        src=src,
        out_root=out_root,
        report_dir=report_dir,
        split_log=split_log,
        validate_log=validate_log,
        review_log=review_log,
        train_cmd=train_cmd,
        eval_cmd=eval_cmd,
        compare_cmd=compare_cmd,
        dry_run=args.dry_run,
    )


if __name__ == "__main__":
    main()
