#!/usr/bin/env python3
"""
从 Roboflow 项目直接下载原始标注（不需要生成版本），转为 YOLO TXT 格式。

Usage:
    python3 download_roboflow_raw.py \
        --api-key "$ROBOFLOW_API_KEY" \
        --workspace <roboflow-workspace> \
        --project <roboflow-project> \
        --out-dir data/cone_roboflow_raw
"""
import argparse
import time
import urllib.request
from pathlib import Path

from roboflow import Roboflow

from dataset_utils import CANONICAL_CLASS_NAMES, class_name_to_id

IMG_EXTS = {".jpg", ".jpeg", ".png"}


def bbox_to_yolo(x_px, y_px, w_px, h_px, img_w, img_h):
    """像素坐标 bbox → YOLO 归一化 cx cy w h"""
    cx = x_px / img_w
    cy = y_px / img_h
    w = w_px / img_w
    h = h_px / img_h
    return cx, cy, w, h


def download_image(url: str, dst: Path) -> bool:
    try:
        urllib.request.urlretrieve(url, dst)
        return True
    except Exception as e:
        print(f"  [WARN] 下载失败 {url}: {e}")
        return False


def process_project(api_key, workspace, project_name, out_dir: Path, batch_size=50, sleep=0.2):
    rf = Roboflow(api_key=api_key)
    project = rf.workspace(workspace).project(project_name)

    img_dir = out_dir / "images"
    lbl_dir = out_dir / "labels"
    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)

    print(f"项目: {workspace}/{project_name}")
    print(f"输出目录: {out_dir}")

    # 分页拉取所有图像
    all_images = list(project.search_all(batch_size=batch_size))
    print(f"共找到 {len(all_images)} 张图像，开始下载...")

    total = len(all_images)
    downloaded = 0
    skipped = 0
    no_ann = 0

    for i, img_meta in enumerate(all_images):
        img_id = img_meta["id"]
        img_name = img_meta.get("name", img_id)
        stem = Path(img_name).stem

        img_dst = img_dir / f"{stem}.jpg"
        lbl_dst = lbl_dir / f"{stem}.txt"

        if img_dst.exists() and lbl_dst.exists():
            skipped += 1
            if (i + 1) % 100 == 0:
                print(f"  [{i+1}/{total}] 跳过（已存在）")
            continue

        # 获取完整标注信息
        try:
            detail = project.image(img_id)
        except Exception as e:
            print(f"  [{i+1}/{total}] 获取标注失败 {img_id}: {e}")
            no_ann += 1
            continue

        annotation = detail.get("annotation")
        if not annotation:
            no_ann += 1
            lbl_dst.write_text("")
            continue

        img_w = annotation.get("width", 640)
        img_h = annotation.get("height", 480)
        boxes = annotation.get("boxes", [])

        # 转换标注
        yolo_lines = []
        for box in boxes:
            label = box.get("label", "")
            cls_id = class_name_to_id(label)
            if cls_id is None:
                continue
            try:
                x_px = float(box["x"])
                y_px = float(box["y"])
                w_px = float(box["width"])
                h_px = float(box["height"])
            except (KeyError, ValueError):
                continue
            cx, cy, w, h = bbox_to_yolo(x_px, y_px, w_px, h_px, img_w, img_h)
            # 过滤越界和太小的框
            if not (0 <= cx <= 1 and 0 <= cy <= 1):
                continue
            if w < 0.005 or h < 0.005:
                continue
            yolo_lines.append(f"{cls_id} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")

        lbl_dst.write_text("\n".join(yolo_lines) + ("\n" if yolo_lines else ""))

        # 下载图像
        urls = detail.get("urls", {})
        img_url = urls.get("original") or urls.get("thumb")
        if img_url:
            download_image(img_url, img_dst)

        downloaded += 1
        if (i + 1) % 50 == 0 or (i + 1) == total:
            print(f"  [{i+1}/{total}] 已处理 {downloaded} 张，跳过 {skipped} 张，无标注 {no_ann} 张")

        time.sleep(sleep)

    print(f"\n完成！共 {total} 张，下载 {downloaded}，跳过 {skipped}，无标注 {no_ann}")
    print(f"图像: {img_dir}")
    print(f"标注: {lbl_dir}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--api-key", required=True)
    parser.add_argument("--workspace", required=True)
    parser.add_argument("--project", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--batch-size", type=int, default=50)
    parser.add_argument("--sleep", type=float, default=0.1, help="每张图请求间隔(秒)")
    args = parser.parse_args()

    process_project(
        api_key=args.api_key,
        workspace=args.workspace,
        project_name=args.project,
        out_dir=Path(args.out_dir),
        batch_size=args.batch_size,
        sleep=args.sleep,
    )


if __name__ == "__main__":
    main()
