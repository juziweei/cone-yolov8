#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


DEFAULT_WATCH_CLASSES = ("BLUE", "RED", "YELLOW_SMALL")
DEFAULT_WATCH_SIZES = ("tiny", "small")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Compare two eval_detection_by_class.py JSON reports.")
    p.add_argument("--baseline-json", required=True)
    p.add_argument("--candidate-json", required=True)
    p.add_argument("--out-md", default="")
    p.add_argument("--out-json", default="")
    p.add_argument("--min-tiny-recall-delta", type=float, default=0.0)
    p.add_argument("--max-tiny-precision-drop", type=float, default=0.03)
    p.add_argument("--max-watch-class-precision-drop", type=float, default=0.03)
    p.add_argument("--max-watch-class-recall-drop", type=float, default=0.02)
    p.add_argument("--watch-classes", nargs="*", default=list(DEFAULT_WATCH_CLASSES))
    p.add_argument("--watch-sizes", nargs="*", default=list(DEFAULT_WATCH_SIZES))
    return p.parse_args()


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def pct(value: float | None) -> str:
    if value is None:
        return "N/A"
    return f"{value * 100.0:.2f}%"


def signed_pct(value: float | None) -> str:
    if value is None:
        return "N/A"
    return f"{value * 100.0:+.2f}%"


def metric_delta(base: dict[str, Any], cand: dict[str, Any]) -> dict[str, Any]:
    bp = float(base.get("precision", 0.0))
    br = float(base.get("recall", 0.0))
    cp = float(cand.get("precision", 0.0))
    cr = float(cand.get("recall", 0.0))
    return {
        "baseline_tp": int(base.get("tp", 0)),
        "baseline_fp": int(base.get("fp", 0)),
        "baseline_fn": int(base.get("fn", 0)),
        "candidate_tp": int(cand.get("tp", 0)),
        "candidate_fp": int(cand.get("fp", 0)),
        "candidate_fn": int(cand.get("fn", 0)),
        "baseline_precision": bp,
        "baseline_recall": br,
        "candidate_precision": cp,
        "candidate_recall": cr,
        "precision_delta": cp - bp,
        "recall_delta": cr - br,
    }


def compare_section(base: dict[str, Any], cand: dict[str, Any], key: str) -> dict[str, dict[str, Any]]:
    base_items = base.get(key, {}) or {}
    cand_items = cand.get(key, {}) or {}
    names = sorted(set(base_items.keys()) | set(cand_items.keys()))
    return {
        name: metric_delta(base_items.get(name, {}), cand_items.get(name, {}))
        for name in names
    }


def pass_fail(report: dict[str, Any], args: argparse.Namespace) -> tuple[bool, list[str]]:
    failures: list[str] = []
    sizes = report.get("sizes", {})
    tiny = sizes.get("tiny")
    if tiny is not None:
        if tiny["recall_delta"] < args.min_tiny_recall_delta:
            failures.append(
                f"tiny recall delta {signed_pct(tiny['recall_delta'])} < required {signed_pct(args.min_tiny_recall_delta)}"
            )
        if tiny["precision_delta"] < -args.max_tiny_precision_drop:
            failures.append(
                f"tiny precision drop {signed_pct(tiny['precision_delta'])} exceeds {pct(args.max_tiny_precision_drop)}"
            )

    classes = report.get("classes", {})
    for class_name in args.watch_classes:
        row = classes.get(class_name)
        if row is None:
            failures.append(f"watch class missing: {class_name}")
            continue
        if row["precision_delta"] < -args.max_watch_class_precision_drop:
            failures.append(
                f"{class_name} precision drop {signed_pct(row['precision_delta'])} exceeds {pct(args.max_watch_class_precision_drop)}"
            )
        if row["recall_delta"] < -args.max_watch_class_recall_drop:
            failures.append(
                f"{class_name} recall drop {signed_pct(row['recall_delta'])} exceeds {pct(args.max_watch_class_recall_drop)}"
            )
    return not failures, failures


def table_rows(title: str, rows: dict[str, dict[str, Any]], names: list[str] | None = None) -> list[str]:
    out = [f"## {title}", ""]
    out.append("| item | base P | cand P | ΔP | base R | cand R | ΔR | base TP/FP/FN | cand TP/FP/FN |")
    out.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    selected_names = names if names is not None else sorted(rows.keys())
    for name in selected_names:
        if name not in rows:
            continue
        row = rows[name]
        out.append(
            f"| {name} | {pct(row['baseline_precision'])} | {pct(row['candidate_precision'])} | "
            f"{signed_pct(row['precision_delta'])} | {pct(row['baseline_recall'])} | "
            f"{pct(row['candidate_recall'])} | {signed_pct(row['recall_delta'])} | "
            f"{row['baseline_tp']}/{row['baseline_fp']}/{row['baseline_fn']} | "
            f"{row['candidate_tp']}/{row['candidate_fp']}/{row['candidate_fn']} |"
        )
    out.append("")
    return out


def write_md(report: dict[str, Any], out_path: Path, args: argparse.Namespace) -> None:
    ok = bool(report["pass"])
    lines: list[str] = []
    lines.append("# Eval A/B Comparison")
    lines.append("")
    lines.append(f"- baseline_json: `{args.baseline_json}`")
    lines.append(f"- candidate_json: `{args.candidate_json}`")
    lines.append(f"- decision: `{'PASS' if ok else 'FAIL'}`")
    lines.append("")
    if report["failures"]:
        lines.append("## Failures")
        lines.append("")
        for failure in report["failures"]:
            lines.append(f"- {failure}")
        lines.append("")
    else:
        lines.append("No gate failures under the configured thresholds.")
        lines.append("")

    lines.extend(table_rows("Watch Classes", report["classes"], args.watch_classes))
    lines.extend(table_rows("Size Buckets", report["sizes"], args.watch_sizes))
    lines.extend(table_rows("All Classes", report["classes"]))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[compare_eval_reports] wrote markdown: {out_path}")


def main() -> None:
    args = parse_args()
    baseline_path = Path(args.baseline_json)
    candidate_path = Path(args.candidate_json)
    baseline = load_json(baseline_path)
    candidate = load_json(candidate_path)

    report = {
        "baseline_json": str(baseline_path),
        "candidate_json": str(candidate_path),
        "classes": compare_section(baseline, candidate, "classes"),
        "sizes": compare_section(baseline, candidate, "sizes"),
        "thresholds": {
            "min_tiny_recall_delta": args.min_tiny_recall_delta,
            "max_tiny_precision_drop": args.max_tiny_precision_drop,
            "max_watch_class_precision_drop": args.max_watch_class_precision_drop,
            "max_watch_class_recall_drop": args.max_watch_class_recall_drop,
            "watch_classes": args.watch_classes,
        },
    }
    ok, failures = pass_fail(report, args)
    report["pass"] = ok
    report["failures"] = failures

    if args.out_json:
        out_json = Path(args.out_json)
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"[compare_eval_reports] wrote json: {out_json}")
    if args.out_md:
        write_md(report, Path(args.out_md), args)

    print(f"[compare_eval_reports] decision={'PASS' if ok else 'FAIL'}")
    if failures:
        for failure in failures:
            print(f"  - {failure}")


if __name__ == "__main__":
    main()
