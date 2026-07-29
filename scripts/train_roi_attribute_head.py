#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import random
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from dataset_utils import CANONICAL_CLASS_NAMES, detect_dataset_splits, label_line_to_bbox


IMG_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")
ROOT = Path(__file__).resolve().parents[1]


COLOR_NAMES = ["BLUE", "RED", "YELLOW"]
SIZE_NAMES = ["BIG", "SMALL"]
CLASS_TO_COLOR = {
    0: 0,  # BLUE
    1: 1,  # RED
    2: 2,  # YELLOW_BIG
    3: 2,  # YELLOW_SMALL
}
CLASS_TO_SIZE = {
    0: -1,
    1: -1,
    2: 0,
    3: 1,
}


@dataclass(frozen=True)
class RoiSample:
    image_path: Path
    label_path: Path
    split: str
    cls_id: int
    color_id: int
    size_id: int
    x: float
    y: float
    w: float
    h: float
    area_px: float


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Train/evaluate a lightweight ROI color/attribute head from existing YOLO labels."
    )
    p.add_argument("--dataset-root", default=str(ROOT / "data/cone_round2_v2_controlled_20260401_090142"))
    p.add_argument("--out-dir", default="")
    p.add_argument("--epochs", type=int, default=8)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--roi-size", type=int, default=48)
    p.add_argument("--pad-ratio", type=float, default=0.18)
    p.add_argument("--max-train-rois", type=int, default=0)
    p.add_argument("--max-val-rois", type=int, default=0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--workers", type=int, default=0)
    p.add_argument("--device", default="", help="Default: cuda if available else cpu")
    p.add_argument("--sat-scale", type=float, default=0.55)
    p.add_argument("--val-scale", type=float, default=0.90)
    p.add_argument("--gamma", type=float, default=1.15)
    p.add_argument("--train-overcast-prob", type=float, default=0.0)
    p.add_argument("--train-hsv-jitter", type=float, default=0.0, help="Random HSV jitter strength for training ROIs")
    p.add_argument("--dry-run", action="store_true")
    return p.parse_args()


def find_image(img_dir: Path, stem: str) -> Path | None:
    for ext in IMG_EXTS:
        cand = img_dir / f"{stem}{ext}"
        if cand.exists():
            return cand
    return None


def yolo_to_xyxy(x: float, y: float, w: float, h: float, img_w: int, img_h: int, pad_ratio: float) -> tuple[int, int, int, int]:
    cx = x * img_w
    cy = y * img_h
    bw = w * img_w
    bh = h * img_h
    pad_x = bw * pad_ratio
    pad_y = bh * pad_ratio
    x1 = max(0, int(round(cx - bw / 2.0 - pad_x)))
    y1 = max(0, int(round(cy - bh / 2.0 - pad_y)))
    x2 = min(img_w, int(round(cx + bw / 2.0 + pad_x)))
    y2 = min(img_h, int(round(cy + bh / 2.0 + pad_y)))
    return x1, y1, x2, y2


def apply_overcast_sim(image: np.ndarray, sat_scale: float, val_scale: float, gamma: float) -> np.ndarray:
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[:, :, 1] *= sat_scale
    hsv[:, :, 2] *= val_scale
    hsv[:, :, 1] = np.clip(hsv[:, :, 1], 0, 255)
    hsv[:, :, 2] = np.clip(hsv[:, :, 2], 0, 255)
    out = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)
    lut = np.array([((i / 255.0) ** gamma) * 255.0 for i in range(256)], dtype=np.uint8)
    return cv2.LUT(out, lut)


def apply_hsv_jitter(image: np.ndarray, strength: float) -> np.ndarray:
    if strength <= 0:
        return image
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV).astype(np.float32)
    h_shift = random.uniform(-8.0, 8.0) * strength
    s_scale = random.uniform(max(0.1, 1.0 - 0.45 * strength), 1.0 + 0.45 * strength)
    v_scale = random.uniform(max(0.1, 1.0 - 0.35 * strength), 1.0 + 0.35 * strength)
    hsv[:, :, 0] = (hsv[:, :, 0] + h_shift) % 180.0
    hsv[:, :, 1] = np.clip(hsv[:, :, 1] * s_scale, 0, 255)
    hsv[:, :, 2] = np.clip(hsv[:, :, 2] * v_scale, 0, 255)
    return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)


def collect_samples(dataset_root: Path, pad_ratio: float, seed: int, max_train: int, max_val: int) -> dict[str, list[RoiSample]]:
    split_dirs = detect_dataset_splits(dataset_root)
    if not split_dirs:
        raise SystemExit(f"Unsupported dataset layout: {dataset_root}")

    samples: dict[str, list[RoiSample]] = {"train": [], "val": []}
    for split in ("train", "val"):
        dirs = split_dirs.get(split)
        if dirs is None:
            continue
        img_dir, lbl_dir = dirs
        for label_path in sorted(lbl_dir.glob("*.txt")):
            image_path = find_image(img_dir, label_path.stem)
            if image_path is None:
                continue
            image = cv2.imread(str(image_path))
            if image is None:
                continue
            img_h, img_w = image.shape[:2]
            for raw in label_path.read_text().splitlines():
                parts = raw.strip().split()
                if len(parts) < 5:
                    continue
                try:
                    cls_id = int(parts[0])
                except ValueError:
                    continue
                bbox = label_line_to_bbox(parts)
                if bbox is None or cls_id not in CLASS_TO_COLOR:
                    continue
                x, y, w, h = bbox
                area_px = max(0.0, w * img_w) * max(0.0, h * img_h)
                if area_px < 16.0:
                    continue
                samples[split].append(
                    RoiSample(
                        image_path=image_path,
                        label_path=label_path,
                        split=split,
                        cls_id=cls_id,
                        color_id=CLASS_TO_COLOR[cls_id],
                        size_id=CLASS_TO_SIZE[cls_id],
                        x=x,
                        y=y,
                        w=w,
                        h=h,
                        area_px=area_px,
                    )
                )

    rng = random.Random(seed)
    for split, limit in (("train", max_train), ("val", max_val)):
        rng.shuffle(samples[split])
        if limit > 0:
            samples[split] = samples[split][:limit]
    return samples


class RoiDataset(Dataset):
    def __init__(
        self,
        samples: list[RoiSample],
        roi_size: int,
        pad_ratio: float,
        mode: str,
        sat_scale: float,
        val_scale: float,
        gamma: float,
        train_overcast_prob: float = 0.0,
        train_hsv_jitter: float = 0.0,
    ):
        self.samples = samples
        self.roi_size = roi_size
        self.pad_ratio = pad_ratio
        self.mode = mode
        self.sat_scale = sat_scale
        self.val_scale = val_scale
        self.gamma = gamma
        self.train_overcast_prob = train_overcast_prob
        self.train_hsv_jitter = train_hsv_jitter

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        sample = self.samples[idx]
        image = cv2.imread(str(sample.image_path))
        if image is None:
            raise RuntimeError(f"failed to read image: {sample.image_path}")
        if self.mode == "overcast_sim":
            image = apply_overcast_sim(image, self.sat_scale, self.val_scale, self.gamma)
        img_h, img_w = image.shape[:2]
        x1, y1, x2, y2 = yolo_to_xyxy(sample.x, sample.y, sample.w, sample.h, img_w, img_h, self.pad_ratio)
        roi = image[y1:y2, x1:x2]
        if roi.size == 0:
            roi = np.zeros((self.roi_size, self.roi_size, 3), dtype=np.uint8)
        if self.mode == "train":
            if self.train_overcast_prob > 0 and random.random() < self.train_overcast_prob:
                roi = apply_overcast_sim(roi, self.sat_scale, self.val_scale, self.gamma)
            if self.train_hsv_jitter > 0:
                roi = apply_hsv_jitter(roi, self.train_hsv_jitter)
        roi = cv2.resize(roi, (self.roi_size, self.roi_size), interpolation=cv2.INTER_LINEAR)
        roi = cv2.cvtColor(roi, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        roi = (roi - np.array([0.485, 0.456, 0.406], dtype=np.float32)) / np.array([0.229, 0.224, 0.225], dtype=np.float32)
        tensor = torch.from_numpy(roi.transpose(2, 0, 1))
        return tensor, torch.tensor(sample.color_id, dtype=torch.long), torch.tensor(sample.size_id, dtype=torch.long), torch.tensor(sample.cls_id, dtype=torch.long)


class TinyAttributeHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 16, 3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),
        )
        self.color = nn.Linear(64, len(COLOR_NAMES))
        self.size = nn.Linear(64, len(SIZE_NAMES))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        feat = self.features(x).flatten(1)
        return self.color(feat), self.size(feat)


def class_weights(samples: list[RoiSample], num_classes: int, attr: str) -> torch.Tensor:
    counts = np.ones(num_classes, dtype=np.float32)
    for sample in samples:
        value = getattr(sample, attr)
        if value >= 0:
            counts[value] += 1.0
    inv = counts.sum() / counts
    inv = inv / inv.mean()
    return torch.tensor(inv, dtype=torch.float32)


def train_one_epoch(model, loader, optimizer, color_loss_fn, size_loss_fn, device) -> float:
    model.train()
    total_loss = 0.0
    total = 0
    for images, color_targets, size_targets, _ in loader:
        images = images.to(device)
        color_targets = color_targets.to(device)
        size_targets = size_targets.to(device)
        optimizer.zero_grad(set_to_none=True)
        color_logits, size_logits = model(images)
        loss = color_loss_fn(color_logits, color_targets)
        size_mask = size_targets >= 0
        if size_mask.any():
            loss = loss + 0.35 * size_loss_fn(size_logits[size_mask], size_targets[size_mask])
        loss.backward()
        optimizer.step()
        bs = int(images.shape[0])
        total_loss += float(loss.detach().cpu()) * bs
        total += bs
    return total_loss / max(total, 1)


def confusion_matrix(num_classes: int) -> list[list[int]]:
    return [[0 for _ in range(num_classes)] for _ in range(num_classes)]


def evaluate(model, loader, device) -> dict[str, Any]:
    model.eval()
    color_cm = confusion_matrix(len(COLOR_NAMES))
    size_cm = confusion_matrix(len(SIZE_NAMES))
    class_color_cm = confusion_matrix(len(CANONICAL_CLASS_NAMES))

    with torch.no_grad():
        for images, color_targets, size_targets, cls_targets in loader:
            images = images.to(device)
            color_targets = color_targets.to(device)
            size_targets = size_targets.to(device)
            cls_targets = cls_targets.to(device)
            color_logits, size_logits = model(images)
            color_pred = color_logits.argmax(dim=1)
            size_pred = size_logits.argmax(dim=1)
            for gt, pred in zip(color_targets.cpu().tolist(), color_pred.cpu().tolist(), strict=False):
                color_cm[int(gt)][int(pred)] += 1
            for gt, pred in zip(size_targets.cpu().tolist(), size_pred.cpu().tolist(), strict=False):
                if int(gt) >= 0:
                    size_cm[int(gt)][int(pred)] += 1
            for cls_id, pred_color in zip(cls_targets.cpu().tolist(), color_pred.cpu().tolist(), strict=False):
                class_color_cm[int(cls_id)][int(pred_color)] += 1

    return {
        "color": metrics_from_cm(color_cm, COLOR_NAMES),
        "size": metrics_from_cm(size_cm, SIZE_NAMES),
        "class_color_confusion": class_color_confusion_report(class_color_cm),
    }


def metrics_from_cm(cm: list[list[int]], names: list[str]) -> dict[str, Any]:
    total = sum(sum(row) for row in cm)
    correct = sum(cm[i][i] for i in range(len(names)))
    per_class: dict[str, Any] = {}
    for idx, name in enumerate(names):
        tp = cm[idx][idx]
        fp = sum(cm[row][idx] for row in range(len(names)) if row != idx)
        fn = sum(cm[idx][col] for col in range(len(names)) if col != idx)
        p = tp / (tp + fp) if tp + fp > 0 else 0.0
        r = tp / (tp + fn) if tp + fn > 0 else 0.0
        per_class[name] = {"tp": tp, "fp": fp, "fn": fn, "precision": p, "recall": r}
    return {"accuracy": correct / total if total > 0 else 0.0, "total": total, "confusion": cm, "per_class": per_class}


def class_color_confusion_report(cm: list[list[int]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for cls_id, cls_name in enumerate(CANONICAL_CLASS_NAMES):
        row = cm[cls_id]
        total = sum(row)
        expected_color = CLASS_TO_COLOR[cls_id]
        correct = row[expected_color] if expected_color >= 0 else 0
        out[cls_name] = {
            "total": total,
            "expected_color": COLOR_NAMES[expected_color],
            "accuracy": correct / total if total > 0 else 0.0,
            "predicted_color_counts": {COLOR_NAMES[i]: row[i] for i in range(len(COLOR_NAMES))},
        }
    return out


def write_samples_csv(path: Path, samples: list[RoiSample]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["split", "image_path", "label_path", "class", "color", "size", "x", "y", "w", "h", "area_px"],
        )
        writer.writeheader()
        for s in samples:
            writer.writerow(
                {
                    "split": s.split,
                    "image_path": str(s.image_path),
                    "label_path": str(s.label_path),
                    "class": CANONICAL_CLASS_NAMES[s.cls_id],
                    "color": COLOR_NAMES[s.color_id],
                    "size": "" if s.size_id < 0 else SIZE_NAMES[s.size_id],
                    "x": f"{s.x:.6f}",
                    "y": f"{s.y:.6f}",
                    "w": f"{s.w:.6f}",
                    "h": f"{s.h:.6f}",
                    "area_px": f"{s.area_px:.2f}",
                }
            )


def fmt_pct(value: float) -> str:
    return f"{value * 100.0:.2f}%"


def write_report(out_dir: Path, args: argparse.Namespace, history: list[dict[str, Any]], raw_eval: dict[str, Any], overcast_eval: dict[str, Any], sample_counts: dict[str, Any]) -> None:
    lines: list[str] = []
    lines.append("# ROI Attribute Head Report")
    lines.append("")
    lines.append("Purpose: prototype detection/color decoupling using existing YOLO labels. No new rosbag pseudo-labels were used.")
    lines.append("")
    lines.append("## Inputs")
    lines.append("")
    lines.append(f"- dataset_root: `{args.dataset_root}`")
    lines.append(f"- roi_size: `{args.roi_size}`")
    lines.append(f"- pad_ratio: `{args.pad_ratio}`")
    lines.append(f"- epochs: `{args.epochs}`")
    lines.append(f"- batch: `{args.batch}`")
    lines.append("")
    lines.append("## ROI Counts")
    lines.append("")
    for split, counts in sample_counts.items():
        lines.append(f"- {split}: total `{counts['total']}`, by_class `{counts['by_class']}`")
    lines.append("")
    lines.append("## Color Metrics")
    lines.append("")
    lines.append("| mode | accuracy | BLUE P/R | RED P/R | YELLOW P/R |")
    lines.append("| --- | ---: | ---: | ---: | ---: |")
    for mode, data in (("raw", raw_eval), ("overcast_sim", overcast_eval)):
        color = data["color"]
        pc = color["per_class"]
        lines.append(
            f"| {mode} | {fmt_pct(color['accuracy'])} | "
            f"{fmt_pct(pc['BLUE']['precision'])}/{fmt_pct(pc['BLUE']['recall'])} | "
            f"{fmt_pct(pc['RED']['precision'])}/{fmt_pct(pc['RED']['recall'])} | "
            f"{fmt_pct(pc['YELLOW']['precision'])}/{fmt_pct(pc['YELLOW']['recall'])} |"
        )
    lines.append("")
    lines.append("## Class-To-Color Accuracy")
    lines.append("")
    lines.append("| mode | BLUE | RED | YELLOW_BIG | YELLOW_SMALL |")
    lines.append("| --- | ---: | ---: | ---: | ---: |")
    for mode, data in (("raw", raw_eval), ("overcast_sim", overcast_eval)):
        c = data["class_color_confusion"]
        lines.append(
            f"| {mode} | {fmt_pct(c['BLUE']['accuracy'])} | {fmt_pct(c['RED']['accuracy'])} | "
            f"{fmt_pct(c['YELLOW_BIG']['accuracy'])} | {fmt_pct(c['YELLOW_SMALL']['accuracy'])} |"
        )
    lines.append("")
    lines.append("## Evidence Files")
    lines.append("")
    lines.append(f"- metrics_json: `{out_dir / 'metrics.json'}`")
    lines.append(f"- model: `{out_dir / 'roi_attribute_head.pt'}`")
    lines.append(f"- train_roi_manifest: `{out_dir / 'train_rois.csv'}`")
    lines.append(f"- val_roi_manifest: `{out_dir / 'val_rois.csv'}`")
    lines.append("")
    lines.append("## Interpretation")
    lines.append("")
    lines.append("- If color accuracy stays high under `overcast_sim`, a separate ROI color head is a credible structural upgrade.")
    lines.append("- If it collapses on RED/BLUE, the next step is better color augmentation or HSV/gray-world normalization inside the head.")
    lines.append("- This prototype evaluates color/attribute classification on ground-truth boxes; final integration must test predicted YOLO boxes.")
    (out_dir / "roi_attribute_head_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def sample_count_summary(samples: list[RoiSample]) -> dict[str, Any]:
    counts = {name: 0 for name in CANONICAL_CLASS_NAMES}
    color_counts = {name: 0 for name in COLOR_NAMES}
    for s in samples:
        counts[CANONICAL_CLASS_NAMES[s.cls_id]] += 1
        color_counts[COLOR_NAMES[s.color_id]] += 1
    return {"total": len(samples), "by_class": counts, "by_color": color_counts}


def main() -> None:
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    dataset_root = Path(args.dataset_root)
    out_dir = Path(args.out_dir) if args.out_dir else ROOT / "runs" / f"roi_attribute_head_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    out_dir.mkdir(parents=True, exist_ok=True)

    samples = collect_samples(dataset_root, args.pad_ratio, args.seed, args.max_train_rois, args.max_val_rois)
    if not samples["train"] or not samples["val"]:
        raise SystemExit("Need non-empty train and val ROI samples")

    write_samples_csv(out_dir / "train_rois.csv", samples["train"])
    write_samples_csv(out_dir / "val_rois.csv", samples["val"])
    sample_counts = {split: sample_count_summary(rows) for split, rows in samples.items()}

    if args.dry_run:
        metrics = {"sample_counts": sample_counts, "dry_run": True}
        (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"[roi_attribute_head] dry_run out_dir={out_dir}")
        return

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    device_t = torch.device(device)
    train_ds = RoiDataset(
        samples["train"],
        args.roi_size,
        args.pad_ratio,
        "train",
        args.sat_scale,
        args.val_scale,
        args.gamma,
        args.train_overcast_prob,
        args.train_hsv_jitter,
    )
    val_raw_ds = RoiDataset(samples["val"], args.roi_size, args.pad_ratio, "raw", args.sat_scale, args.val_scale, args.gamma)
    val_over_ds = RoiDataset(samples["val"], args.roi_size, args.pad_ratio, "overcast_sim", args.sat_scale, args.val_scale, args.gamma)
    train_loader = DataLoader(train_ds, batch_size=args.batch, shuffle=True, num_workers=args.workers)
    val_raw_loader = DataLoader(val_raw_ds, batch_size=args.batch, shuffle=False, num_workers=args.workers)
    val_over_loader = DataLoader(val_over_ds, batch_size=args.batch, shuffle=False, num_workers=args.workers)

    model = TinyAttributeHead().to(device_t)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    color_loss_fn = nn.CrossEntropyLoss(weight=class_weights(samples["train"], len(COLOR_NAMES), "color_id").to(device_t))
    size_loss_fn = nn.CrossEntropyLoss(weight=class_weights(samples["train"], len(SIZE_NAMES), "size_id").to(device_t))

    history: list[dict[str, Any]] = []
    best_state = None
    best_acc = -1.0
    for epoch in range(1, args.epochs + 1):
        loss = train_one_epoch(model, train_loader, optimizer, color_loss_fn, size_loss_fn, device_t)
        raw_eval = evaluate(model, val_raw_loader, device_t)
        acc = float(raw_eval["color"]["accuracy"])
        history.append({"epoch": epoch, "loss": loss, "raw_color_accuracy": acc})
        print(f"[roi_attribute_head] epoch={epoch} loss={loss:.4f} raw_color_acc={acc*100:.2f}%")
        if acc > best_acc:
            best_acc = acc
            best_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    raw_eval = evaluate(model, val_raw_loader, device_t)
    overcast_eval = evaluate(model, val_over_loader, device_t)

    metrics = {
        "dataset_root": str(dataset_root),
        "sample_counts": sample_counts,
        "history": history,
        "raw": raw_eval,
        "overcast_sim": overcast_eval,
        "args": vars(args),
    }
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    torch.save({"model_state": model.state_dict(), "args": vars(args), "color_names": COLOR_NAMES, "size_names": SIZE_NAMES}, out_dir / "roi_attribute_head.pt")
    write_report(out_dir, args, history, raw_eval, overcast_eval, sample_counts)
    print(f"[roi_attribute_head] wrote report: {out_dir / 'roi_attribute_head_report.md'}")


if __name__ == "__main__":
    main()
