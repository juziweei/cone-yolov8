import argparse
import os
import re
import shutil
import tempfile
from pathlib import Path

import torch
import ultralytics.data.dataset as dataset
import yaml
from ultralytics import YOLO

from dataset_utils import (
    CANONICAL_CLASS_NAMES,
    canonical_yaml_text,
    class_name_to_id,
    detect_dataset_splits,
    find_datasets,
    label_line_to_bbox,
)

# 项目根目录
ROOT = Path(__file__).resolve().parents[1]
REQUIRED_TORCH_VERSION = "2.0.1"


def _validate_torch_version():
    installed = torch.__version__.split("+", 1)[0]
    if installed != REQUIRED_TORCH_VERSION:
        print(
            f"[train_yolov8n] 警告: 需要 PyTorch {REQUIRED_TORCH_VERSION}，当前为 {torch.__version__}。"
            "将继续训练，但结果可能与固定环境略有差异。"
        )


def _next_run_name(prefix: str, runs_dir: Path) -> str:
    runs_dir.mkdir(parents=True, exist_ok=True)
    pattern = re.compile(rf"^{re.escape(prefix)}(\\d+)$")
    max_idx = 0
    for p in runs_dir.iterdir():
        if not p.is_dir():
            continue
        m = pattern.match(p.name)
        if not m:
            continue
        try:
            idx = int(m.group(1))
        except ValueError:
            continue
        if idx > max_idx:
            max_idx = idx
    return f"{prefix}{max_idx + 1}"


def parse_args():
    parser = argparse.ArgumentParser(description="Train YOLOv8 for cone detection")
    parser.add_argument("--data", default=str(ROOT / "configs/cone.yaml"), help="Dataset YAML path")
    parser.add_argument("--data-root", default="", help="Use all datasets under this root to build a temp YAML")
    parser.add_argument("--merge-root", default="", help="Merge datasets under data-root into one dataset")
    parser.add_argument(
        "--merge-mode",
        choices=["symlink", "hardlink", "copy"],
        default="symlink",
        help="How to merge files when using --merge-root",
    )
    parser.add_argument("--run-prefix", default="cone_yolov8n", help="Run name prefix under runs/")
    parser.add_argument("--run-name", default="", help="Explicit run name (overrides auto)")
    parser.add_argument("--project", default=str(ROOT / "runs"), help="Training output directory")
    parser.add_argument("--epochs", type=int, default=80, help="Epochs")
    parser.add_argument("--imgsz", type=int, default=960, help="Image size")
    parser.add_argument("--batch", type=int, default=16, help="Batch size")
    parser.add_argument("--model", default=str(ROOT / "models" / "yolov8n.pt"), help="Base model or checkpoint path")
    parser.add_argument("--mosaic", type=float, default=0.5, help="Mosaic augmentation ratio")
    parser.add_argument("--mixup", type=float, default=0.0, help="Mixup augmentation ratio")
    parser.add_argument("--flipud", type=float, default=0.0, help="Vertical flip probability")
    parser.add_argument("--fliplr", type=float, default=0.5, help="Horizontal flip probability")
    parser.add_argument("--degrees", type=float, default=5.0, help="Random rotation degrees")
    parser.add_argument("--translate", type=float, default=0.05, help="Random translation ratio")
    parser.add_argument("--scale", type=float, default=0.1, help="Random scaling ratio")
    parser.add_argument("--hsv-s", type=float, default=0.5, help="HSV saturation gain")
    parser.add_argument("--hsv-v", type=float, default=0.3, help="HSV value gain")
    parser.add_argument("--hsv-h", type=float, default=0.015, help="HSV hue gain")
    parser.add_argument("--close-mosaic", type=int, default=15, help="Disable mosaic in the last N epochs")
    parser.add_argument("--workers", type=int, default=4, help="Dataloader workers")
    parser.add_argument("--optimizer", default="AdamW", help="Ultralytics optimizer name")
    parser.add_argument("--lr0", type=float, default=0.002, help="Initial learning rate")
    parser.add_argument("--lrf", type=float, default=0.01, help="Final learning-rate factor")
    parser.add_argument("--weight-decay", type=float, default=5e-4, help="Optimizer weight decay")
    parser.add_argument("--patience", type=int, default=20, help="Early-stopping patience")
    parser.add_argument("--device", default="auto", help="Ultralytics device, e.g. auto, cpu, 0")
    parser.add_argument("--seed", type=int, default=42, help="Training random seed")
    parser.add_argument(
        "--cache",
        choices=["false", "ram", "disk"],
        default="false",
        help="Dataset image cache mode",
    )
    parser.add_argument(
        "--single-thread-scan",
        action="store_true",
        help="Use the restricted-environment single-thread dataset scanner",
    )
    return parser.parse_args()


def _link_file(src: Path, dst: Path, mode: str):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        return
    src = src.resolve()
    if mode == "symlink":
        os.symlink(src, dst)
    elif mode == "hardlink":
        os.link(src, dst)
    else:
        shutil.copy2(src, dst)


def _load_name_map(dataset_root: Path) -> dict[int, int]:
    yaml_path = dataset_root / "data.yaml"
    if not yaml_path.exists():
        return {idx: idx for idx in range(len(CANONICAL_CLASS_NAMES))}

    with yaml_path.open() as f:
        data = yaml.safe_load(f) or {}

    names = data.get("names", {})
    if isinstance(names, list):
        source_names = {idx: name for idx, name in enumerate(names)}
    elif isinstance(names, dict):
        source_names = {int(idx): name for idx, name in names.items()}
    else:
        source_names = {}

    name_map: dict[int, int] = {}
    for src_id, src_name in source_names.items():
        dst_id = class_name_to_id(src_name)
        if dst_id is not None:
            name_map[int(src_id)] = dst_id
    return name_map or {idx: idx for idx in range(len(CANONICAL_CLASS_NAMES))}


def _rewrite_label(src: Path, dst: Path, class_id_map: dict[int, int]):
    lines_out = []
    with src.open() as f:
        for raw_line in f:
            line = raw_line.strip()
            if not line:
                continue
            parts = line.split()
            if len(parts) < 5:
                continue
            try:
                src_class_id = int(parts[0])
            except ValueError:
                continue
            dst_class_id = class_id_map.get(src_class_id)
            if dst_class_id is None:
                continue
            bbox = label_line_to_bbox(parts)
            if bbox is None:
                continue
            x, y, w, h = bbox
            lines_out.append(f"{dst_class_id} {x:.6f} {y:.6f} {w:.6f} {h:.6f}")
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text("\n".join(lines_out) + ("\n" if lines_out else ""))


def _merge_datasets(datasets: list[Path], merged_root: Path, mode: str):
    img_exts = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
    splits_present = set()
    for split in ("train", "val"):
        (merged_root / "images" / split).mkdir(parents=True, exist_ok=True)
        (merged_root / "labels" / split).mkdir(parents=True, exist_ok=True)

    for ds in datasets:
        prefix = ds.name.replace(" ", "_")
        split_dirs = detect_dataset_splits(ds)
        class_id_map = _load_name_map(ds)
        for split in ("train", "val"):
            dirs = split_dirs.get(split)
            if dirs is None:
                continue
            img_dir, lbl_dir = dirs
            splits_present.add(split)
            for img_path in sorted(img_dir.iterdir()):
                if img_path.suffix.lower() not in img_exts:
                    continue
                new_stem = f"{prefix}__{img_path.stem}"
                dst_img = merged_root / "images" / split / f"{new_stem}{img_path.suffix.lower()}"
                _link_file(img_path, dst_img, mode)
                label_path = lbl_dir / f"{img_path.stem}.txt"
                if label_path.exists():
                    dst_lbl = merged_root / "labels" / split / f"{new_stem}.txt"
                    _rewrite_label(label_path, dst_lbl, class_id_map)
    return splits_present


class _NoMPThreadPool:
    """Avoid multiprocessing locks in restricted environments."""

    def __init__(self, *args, **kwargs):
        pass

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False

    def imap(self, func, iterable):
        for item in iterable:
            yield func(item)


def main():
    args = parse_args()
    _validate_torch_version()

    if args.data_root:
        data_root = Path(args.data_root)
        datasets = find_datasets(data_root)
        if not datasets:
            raise FileNotFoundError(f"未找到可用数据集: {data_root}")
        merged_root = (
            Path(args.merge_root)
            if args.merge_root
            else Path(tempfile.gettempdir()) / f"cone_ws_merged_dataset_{os.getpid()}"
        )
        if merged_root.exists() and any(merged_root.iterdir()):
            raise FileExistsError(f"merge-root 已存在且非空: {merged_root}")
        splits_present = _merge_datasets(datasets, merged_root, args.merge_mode)
        merged_yaml = merged_root / "cone.yaml"
        merged_yaml.write_text(
            canonical_yaml_text(
                root=merged_root,
                train="images/train",
                val="images/val" if "val" in splits_present else None,
            ),
            encoding="utf-8",
        )
        args.data = str(merged_yaml)

    data_path = Path(args.data)
    if not data_path.exists():
        raise FileNotFoundError(f"缺少数据集配置: {data_path}")

    model = YOLO(str(args.model))
    project_dir = Path(args.project)
    run_name = args.run_name or _next_run_name(args.run_prefix, project_dir)

    if args.single_thread_scan:
        dataset.ThreadPool = _NoMPThreadPool
        dataset.NUM_THREADS = 1
    device = (0 if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    cache = False if args.cache == "false" else args.cache
    with data_path.open(encoding="utf-8") as stream:
        train_data_cfg = yaml.safe_load(stream) or {}
    has_val_split = bool(train_data_cfg.get("val"))

    model.train(
        data=str(data_path),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=device,
        project=str(project_dir),
        name=run_name,
        augment=True,
        mosaic=args.mosaic,
        mixup=args.mixup,
        flipud=args.flipud,
        fliplr=args.fliplr,
        degrees=args.degrees,
        translate=args.translate,
        scale=args.scale,
        hsv_h=args.hsv_h,
        hsv_s=args.hsv_s,
        hsv_v=args.hsv_v,
        patience=args.patience,
        weight_decay=args.weight_decay,
        optimizer=args.optimizer,
        lr0=args.lr0,
        lrf=args.lrf,
        cos_lr=True,
        val=has_val_split,
        save=True,
        save_period=10,
        close_mosaic=args.close_mosaic,
        seed=args.seed,
        cache=cache,
        verbose=True,
        workers=args.workers,
    )

    print("\n✓ 训练完成！")
    print(f"最佳模型位置: runs/{run_name}/weights/best.pt")
    print(f"最后检查点: runs/{run_name}/weights/last.pt")
    print("\n训练配置说明：")
    print(f"- 数据集配置：{data_path}")
    print(f"- 类别数：{len(CANONICAL_CLASS_NAMES)} ({', '.join(CANONICAL_CLASS_NAMES)})")
    print(f"- 轮数：{args.epochs}")
    print(f"- 图像大小：{args.imgsz}")
    print(f"- Batch：{args.batch}")
    print(f"- 验证：{'开启' if has_val_split else '关闭（未找到验证集）'}")
    print("- 早停：20 (有验证集时生效)")
    print(
        f"- 增强：mosaic={args.mosaic}, mixup={args.mixup}, "
        f"flipud={args.flipud}, fliplr={args.fliplr}"
    )


if __name__ == "__main__":
    main()
