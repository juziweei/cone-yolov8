#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GROUNDED_SAM_ROOT = ROOT / "external/Grounded-Segment-Anything"
SEGMENT_ANYTHING_ROOT = GROUNDED_SAM_ROOT / "segment_anything"
GROUNDING_DINO_ROOT = GROUNDED_SAM_ROOT / "GroundingDINO"
for extra_path in (str(GROUNDED_SAM_ROOT), str(SEGMENT_ANYTHING_ROOT), str(GROUNDING_DINO_ROOT)):
    if extra_path not in sys.path:
        sys.path.insert(0, extra_path)

import cv2
import numpy as np
import torch
import torchvision
from PIL import Image
from segment_anything import SamPredictor, build_sam

from GroundingDINO.groundingdino.util.inference import Model
from dataset_utils import CANONICAL_CLASS_NAMES, class_name_to_id

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}

PROMPT_TO_CLASS = {
    "blue cone": "BLUE",
    "red cone": "RED",
    "yellow big cone": "YELLOW_BIG",
    "yellow small cone": "YELLOW_SMALL",
    "big yellow cone": "YELLOW_BIG",
    "small yellow cone": "YELLOW_SMALL",
    "traffic cone": None,
    "cone": None,
}

DEFAULT_TEXT_PROMPT = "blue cone . red cone . yellow big cone . yellow small cone . traffic cone . cone ."


def normalize_phrase(text: str) -> str:
    return " ".join(str(text).strip().lower().replace("_", " ").split())


def phrase_to_class_id(phrase: str) -> int | None:
    p = normalize_phrase(phrase)
    p = p.split("(", 1)[0].strip()
    mapped = PROMPT_TO_CLASS.get(p)
    if mapped is not None:
        return class_name_to_id(mapped)
    if p in {"traffic cone", "cone"}:
        return None
    return class_name_to_id(p)


def bbox_to_yolo_line(cls_id: int, x1: float, y1: float, x2: float, y2: float, w: int, h: int) -> str | None:
    x1 = max(0.0, min(float(x1), w - 1))
    y1 = max(0.0, min(float(y1), h - 1))
    x2 = max(0.0, min(float(x2), w - 1))
    y2 = max(0.0, min(float(y2), h - 1))
    bw = max(0.0, x2 - x1)
    bh = max(0.0, y2 - y1)
    if bw <= 1.0 or bh <= 1.0:
        return None
    cx = (x1 + x2) / 2.0 / w
    cy = (y1 + y2) / 2.0 / h
    bw_n = bw / w
    bh_n = bh / h
    return f"{cls_id} {cx:.6f} {cy:.6f} {bw_n:.6f} {bh_n:.6f}"


def assign_split(stem: str, val_ratio: float, seed: int) -> str:
    key = f"{stem}_{seed}".encode("utf-8")
    value = int(hashlib.md5(key).hexdigest()[:8], 16) / 0xFFFFFFFF
    return "val" if value < val_ratio else "train"


def draw_boxes(image_bgr: np.ndarray, boxes_xyxy: np.ndarray, labels: list[str], scores: np.ndarray) -> np.ndarray:
    out = image_bgr.copy()
    for box, label, score in zip(boxes_xyxy, labels, scores, strict=False):
        x1, y1, x2, y2 = box.astype(int).tolist()
        cv2.rectangle(out, (x1, y1), (x2, y2), (0, 255, 0), 2)
        text = f"{label} {float(score):.2f}"
        cv2.putText(out, text, (x1, max(0, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Auto-label images to YOLO format with Grounded-SAM / GroundingDINO.")
    parser.add_argument("--images", required=True, help="Image file or directory")
    parser.add_argument("--out-root", required=True, help="Output dataset root")
    parser.add_argument("--text-prompt", default=DEFAULT_TEXT_PROMPT, help="GroundingDINO prompt text")
    parser.add_argument("--gdino-config", default=str(ROOT / "external/Grounded-Segment-Anything/GroundingDINO/groundingdino/config/GroundingDINO_SwinT_OGC.py"))
    parser.add_argument("--gdino-checkpoint", default=str(ROOT / "groundingdino_swint_ogc.pth"))
    parser.add_argument("--sam-checkpoint", default=str(ROOT / "sam_vit_h_4b8939.pth"))
    parser.add_argument("--box-threshold", type=float, default=0.25)
    parser.add_argument("--text-threshold", type=float, default=0.2)
    parser.add_argument("--iou-threshold", type=float, default=0.5)
    parser.add_argument("--min-box-area", type=float, default=16.0, help="Minimum bbox area in pixels")
    parser.add_argument("--val-ratio", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--save-vis", action="store_true", help="Save annotated previews")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    image_root = Path(args.images)
    out_root = Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)
    _ = rng  # keep deterministic signature for future extension

    if image_root.is_file():
        image_paths = [image_root]
    else:
        image_paths = sorted([p for p in image_root.rglob("*") if p.suffix.lower() in IMG_EXTS])
    if not image_paths:
        raise SystemExit(f"No images found under {image_root}")

    for split in ("train", "val"):
        (out_root / "images" / split).mkdir(parents=True, exist_ok=True)
        (out_root / "labels" / split).mkdir(parents=True, exist_ok=True)
    if args.save_vis:
        (out_root / "vis").mkdir(parents=True, exist_ok=True)

    gdino = Model(
        model_config_path=args.gdino_config,
        model_checkpoint_path=args.gdino_checkpoint,
        device=args.device,
    )
    sam_predictor = SamPredictor(build_sam(checkpoint=args.sam_checkpoint).to(args.device))
    _ = sam_predictor  # instantiated so checkpoints are validated; masks reserved for later extension

    saved = 0
    skipped = 0
    unknown_phrase = 0

    for idx, image_path in enumerate(image_paths, start=1):
        image_bgr = cv2.imread(str(image_path))
        if image_bgr is None:
            skipped += 1
            continue
        h, w = image_bgr.shape[:2]
        detections, phrases = gdino.predict_with_caption(
            image=image_bgr,
            caption=args.text_prompt,
            box_threshold=args.box_threshold,
            text_threshold=args.text_threshold,
        )

        if len(detections.xyxy) > 0:
            nms_idx = torchvision.ops.nms(
                torch.from_numpy(detections.xyxy),
                torch.from_numpy(detections.confidence),
                args.iou_threshold,
            ).numpy().tolist()
            detections.xyxy = detections.xyxy[nms_idx]
            detections.confidence = detections.confidence[nms_idx]
            if detections.class_id is not None:
                detections.class_id = detections.class_id[nms_idx]
            phrases = [phrases[i] for i in nms_idx]
        else:
            phrases = []

        lines: list[str] = []
        kept_boxes: list[np.ndarray] = []
        kept_labels: list[str] = []
        kept_scores: list[float] = []
        for box, phrase, score in zip(detections.xyxy, phrases, detections.confidence, strict=False):
            cls_id = phrase_to_class_id(phrase)
            if cls_id is None:
                unknown_phrase += 1
                continue
            x1, y1, x2, y2 = box.tolist()
            area = max(0.0, x2 - x1) * max(0.0, y2 - y1)
            if area < args.min_box_area:
                continue
            line = bbox_to_yolo_line(cls_id, x1, y1, x2, y2, w, h)
            if line is None:
                continue
            lines.append(line)
            kept_boxes.append(box)
            kept_labels.append(CANONICAL_CLASS_NAMES[cls_id])
            kept_scores.append(float(score))

        split = assign_split(image_path.stem, args.val_ratio, args.seed)
        img_dst = out_root / "images" / split / image_path.name
        lbl_dst = out_root / "labels" / split / f"{image_path.stem}.txt"
        cv2.imwrite(str(img_dst), image_bgr)
        lbl_dst.write_text("\n".join(lines) + ("\n" if lines else ""))
        if args.save_vis and kept_boxes:
            vis = draw_boxes(image_bgr, np.asarray(kept_boxes), kept_labels, np.asarray(kept_scores, dtype=np.float32))
            cv2.imwrite(str(out_root / "vis" / image_path.name), vis)
        saved += 1
        if idx % 20 == 0:
            print(f"[grounded_auto_label] processed={idx} saved={saved} skipped={skipped}")

    cone_yaml = out_root / "cone.yaml"
    cone_yaml.write_text(
        "\n".join([
            f"path: {out_root}",
            "train: images/train",
            "val: images/val",
            "",
            f"nc: {len(CANONICAL_CLASS_NAMES)}",
            "names:",
            *[f"  {i}: {name}" for i, name in enumerate(CANONICAL_CLASS_NAMES)],
            "",
        ])
    )
    print(f"[grounded_auto_label] done saved={saved} skipped={skipped} unknown_phrase={unknown_phrase}")
    print(f"[grounded_auto_label] dataset={out_root}")
    print(f"[grounded_auto_label] yaml={cone_yaml}")


if __name__ == "__main__":
    main()
