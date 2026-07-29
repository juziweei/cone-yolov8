#!/usr/bin/env python3
import argparse
from pathlib import Path

from dataset_utils import canonical_yaml_text, detect_dataset_splits, find_datasets


ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description="Generate a combined YOLO dataset YAML from /data")
    parser.add_argument("--data-root", default=str(ROOT / "data"), help="Root containing dataset folders")
    parser.add_argument("--out", default=str(ROOT / "configs" / "cone_all.yaml"), help="Output YAML path")
    args = parser.parse_args()

    data_root = Path(args.data_root)
    datasets = find_datasets(data_root)
    if not datasets:
        raise SystemExit(f"No datasets found under {data_root}")

    train_list = []
    val_list = []
    for dataset_root in datasets:
        splits = detect_dataset_splits(dataset_root)
        train_list.append(str(splits["train"][0]))
        if "val" in splits:
            val_list.append(str(splits["val"][0]))

    yaml_text = canonical_yaml_text(
        train=train_list,
        val=val_list if val_list else None,
    )

    Path(args.out).write_text(yaml_text)
    print(f"Wrote {args.out} with {len(datasets)} datasets")


if __name__ == "__main__":
    main()
