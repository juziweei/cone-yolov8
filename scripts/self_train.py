#!/usr/bin/env python3
import argparse
import re
import subprocess
from datetime import datetime
from pathlib import Path

from dataset_utils import canonical_yaml_text

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
BAG_DIR = ROOT / "rosbag"
RUNS_DIR = ROOT / "runs"


def latest_run(prefix: str) -> Path | None:
    pattern = re.compile(rf"^{re.escape(prefix)}(\d+)$")
    max_idx = -1
    best = None
    if not RUNS_DIR.exists():
        return None
    for p in RUNS_DIR.iterdir():
        if not p.is_dir():
            continue
        m = pattern.match(p.name)
        if not m:
            continue
        idx = int(m.group(1))
        if idx > max_idx:
            max_idx = idx
            best = p
    if best is None:
        return None
    weight = best / "weights/best.pt"
    return weight if weight.exists() else None


def write_dataset_yaml(dataset_root: Path) -> Path:
    yaml_path = dataset_root / "cone.yaml"
    text = canonical_yaml_text(root=dataset_root, train="images/train", val="images/val")
    yaml_path.write_text(text)
    return yaml_path


def run_cmd(cmd: list[str]) -> int:
    print("+", " ".join(cmd))
    return subprocess.call(cmd)


def build_dataset_name(prefix: str, session_stamp: str, round_idx: int) -> str:
    cleaned = "_".join(str(prefix).strip().split()) or "PL_round"
    return f"{cleaned}_{session_stamp}_r{round_idx}"


def main():
    parser = argparse.ArgumentParser(description="Self-training pipeline (pseudo labels only)")
    parser.add_argument("--bag-name", required=True, help="rosbag folder name under rosbag/")
    parser.add_argument("--rounds", type=int, default=2, help="number of self-training rounds")
    parser.add_argument("--start-model", default="", help="initial model path (optional)")
    parser.add_argument("--prefix", default="cone_yolov8n", help="run name prefix")
    parser.add_argument("--dataset-prefix", default="PL_round", help="dataset name prefix")
    parser.add_argument("--conf-start", type=float, default=0.7, help="start confidence")
    parser.add_argument("--conf-step", type=float, default=0.1, help="confidence step down per round")
    parser.add_argument("--every-n", type=int, default=6, help="sample every N frames")
    parser.add_argument("--val-ratio", type=float, default=0.2, help="val ratio")
    parser.add_argument("--image-topic", default="/camera1/image_raw", help="image topic")
    parser.add_argument("--hsv-aug", type=int, default=0)
    parser.add_argument("--h-gain", type=float, default=5.0)
    parser.add_argument("--s-gain", type=float, default=0.3)
    parser.add_argument("--v-gain", type=float, default=0.2)
    parser.add_argument("--bag-rate", type=float, default=1.0, help="rosbag play rate")
    args = parser.parse_args()

    bag_path = BAG_DIR / args.bag_name
    if not bag_path.exists():
        raise SystemExit(f"bag not found: {bag_path}")

    model_path = Path(args.start_model) if args.start_model else latest_run(args.prefix)
    if model_path is None or not model_path.exists():
        raise SystemExit("No start model found. Use --start-model to specify a .pt")

    session_stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    for i in range(1, args.rounds + 1):
        conf = max(0.05, args.conf_start - args.conf_step * (i - 1))
        dataset_name = build_dataset_name(args.dataset_prefix, session_stamp, i)
        dataset_root = DATA_DIR / dataset_name
        dataset_root.mkdir(parents=True, exist_ok=True)

        bag_play = [
            "ros2",
            "bag",
            "play",
            str(bag_path),
            "--clock",
            "--topics",
            args.image_topic,
            "--rate",
            str(args.bag_rate),
        ]

        bag_to_yolo = [
            "python3",
            str(ROOT / "scripts/bag_to_yolo.py"),
            "--model-path",
            str(model_path),
            "--dataset-name",
            dataset_name,
            "--image-topic",
            args.image_topic,
            "--conf",
            str(conf),
            "--val-ratio",
            str(args.val_ratio),
            "--split-mode",
            "hash",
            "--every-n",
            str(args.every_n),
        ]

        if args.hsv_aug > 0:
            bag_to_yolo += [
                "--hsv-aug",
                str(args.hsv_aug),
                "--h-gain",
                str(args.h_gain),
                "--s-gain",
                str(args.s_gain),
                "--v-gain",
                str(args.v_gain),
            ]

        print(f"\n=== Round {i}/{args.rounds}: conf={conf:.2f} dataset={dataset_name} ===")
        bag_proc = subprocess.Popen(bag_play)
        try:
            rc = run_cmd(bag_to_yolo)
            if rc != 0:
                raise SystemExit(f"bag_to_yolo failed with code {rc}")
        finally:
            bag_proc.terminate()
            bag_proc.wait()

        data_yaml = write_dataset_yaml(dataset_root)

        train_cmd = [
            "python3",
            str(ROOT / "scripts/train_yolov8n.py"),
            "--data",
            str(data_yaml),
            "--run-prefix",
            args.prefix,
        ]
        rc = run_cmd(train_cmd)
        if rc != 0:
            raise SystemExit(f"train failed with code {rc}")

        model_path = latest_run(args.prefix)
        if model_path is None:
            raise SystemExit("training finished but no model found in runs/")


if __name__ == "__main__":
    main()
