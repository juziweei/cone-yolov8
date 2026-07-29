#!/usr/bin/env python3
import argparse
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO


def expected_color(cls_name):
    if not cls_name:
        return None
    name = cls_name.lower()
    if "yellow" in name:
        return "yellow"
    if "red" in name or "orange" in name:
        return "red"
    if "blue" in name:
        return "blue"
    return None


def is_red_h(h, cfg):
    return (cfg["red_h1_low"] <= h <= cfg["red_h1_high"]) or (cfg["red_h2_low"] <= h <= cfg["red_h2_high"])


def is_yellow_h(h, cfg):
    return cfg["yellow_low"] <= h <= cfg["yellow_high"]


def is_blue_h(h, cfg):
    return cfg["blue_low"] <= h <= cfg["blue_high"]


def classify_hsv_color(bgr_roi, cfg):
    hsv = cv2.cvtColor(bgr_roi, cv2.COLOR_BGR2HSV)
    h = hsv[:, :, 0]
    s = hsv[:, :, 1]
    v = hsv[:, :, 2]

    mask = (s >= cfg["s_min"]) & (v >= cfg["v_min"])
    if np.any(mask):
        h_med = int(np.median(h[mask]))
    else:
        h_med = int(np.median(h))

    if is_red_h(h_med, cfg):
        return "red"
    if is_yellow_h(h_med, cfg):
        return "yellow"
    if is_blue_h(h_med, cfg):
        return "blue"
    return None


def draw_box(img, x1, y1, x2, y2, label, color):
    cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
    cv2.putText(
        img,
        label,
        (x1, max(0, y1 - 10)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        color,
        2,
    )


def plot_stats(out_dir, color_order, conf_mat, per_class_acc, overall_acc):
    import matplotlib.pyplot as plt

    labels = color_order
    mat = conf_mat.astype(np.int32)

    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(mat, cmap="Blues")
    ax.set_title("HSV Color Confusion (expected vs HSV)")
    ax.set_xlabel("HSV")
    ax.set_ylabel("Expected")
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels)
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels)
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(j, i, mat[i, j], ha="center", va="center", color="black")
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    fig.savefig(out_dir / "hsv_confusion.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 4))
    vals = [per_class_acc.get(c, 0.0) for c in labels]
    ax.bar(labels, vals, color=["#f2c94c", "#eb5757", "#2d9cdb"])
    ax.set_ylim(0, 100)
    ax.set_ylabel("Accuracy (%)")
    ax.set_title(f"HSV Color Accuracy (overall {overall_acc:.1f}%)")
    fig.tight_layout()
    fig.savefig(out_dir / "hsv_accuracy.png", dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model",
        required=True,
        help="Path to YOLO .pt model",
    )
    parser.add_argument(
        "--images",
        required=True,
        help="Directory with images",
    )
    parser.add_argument(
        "--out",
        default="outputs/hsv_eval",
        help="Output directory",
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=0.5,
        help="Confidence threshold",
    )
    parser.add_argument(
        "--max-images",
        type=int,
        default=0,
        help="Limit number of images (0 = no limit)",
    )
    parser.add_argument("--hsv-s-min", type=int, default=60, help="HSV S min threshold")
    parser.add_argument("--hsv-v-min", type=int, default=50, help="HSV V min threshold")
    parser.add_argument("--red-h1-low", type=int, default=0, help="Red hue range 1 low")
    parser.add_argument("--red-h1-high", type=int, default=10, help="Red hue range 1 high")
    parser.add_argument("--red-h2-low", type=int, default=160, help="Red hue range 2 low")
    parser.add_argument("--red-h2-high", type=int, default=179, help="Red hue range 2 high")
    parser.add_argument("--yellow-low", type=int, default=18, help="Yellow hue low")
    parser.add_argument("--yellow-high", type=int, default=38, help="Yellow hue high")
    parser.add_argument("--blue-low", type=int, default=100, help="Blue hue low")
    parser.add_argument("--blue-high", type=int, default=130, help="Blue hue high")
    args = parser.parse_args()

    hsv_cfg = {
        "s_min": args.hsv_s_min,
        "v_min": args.hsv_v_min,
        "red_h1_low": args.red_h1_low,
        "red_h1_high": args.red_h1_high,
        "red_h2_low": args.red_h2_low,
        "red_h2_high": args.red_h2_high,
        "yellow_low": args.yellow_low,
        "yellow_high": args.yellow_high,
        "blue_low": args.blue_low,
        "blue_high": args.blue_high,
    }

    model_path = Path(args.model)
    image_dir = Path(args.images)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    model = YOLO(str(model_path))

    image_paths = sorted(
        [p for p in image_dir.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png")]
    )
    if args.max_images > 0:
        image_paths = image_paths[: args.max_images]

    colors = ["yellow", "red", "blue"]
    color_to_idx = {c: i for i, c in enumerate(colors)}
    conf_mat = np.zeros((len(colors), len(colors)), dtype=np.int64)
    per_class = {c: {"total": 0, "match": 0} for c in colors}
    total = 0
    match = 0

    for img_path in image_paths:
        image = cv2.imread(str(img_path))
        if image is None:
            continue

        results = model(image, conf=args.conf, verbose=False)
        debug = image.copy()

        if len(results[0].boxes) > 0:
            for box in results[0].boxes:
                bbox = box.xyxy[0].cpu().numpy().astype(int)
                cls_id = int(box.cls[0])
                cls_name = model.names[cls_id]
                conf = float(box.conf[0])

                x1, y1, x2, y2 = bbox
                roi = image[y1:y2, x1:x2]
                hsv_color = None
                if roi.size > 0:
                    hsv_color = classify_hsv_color(roi, hsv_cfg)

                exp_color = expected_color(cls_name)
                label = f"{cls_name} {conf:.2f}"
                if hsv_color is not None:
                    label += f" hsv:{hsv_color}"

                box_color = (0, 255, 0)
                if exp_color in colors and hsv_color in colors:
                    total += 1
                    per_class[exp_color]["total"] += 1
                    if hsv_color == exp_color:
                        match += 1
                        per_class[exp_color]["match"] += 1
                    else:
                        box_color = (0, 0, 255)
                    conf_mat[color_to_idx[exp_color], color_to_idx[hsv_color]] += 1
                elif exp_color in colors:
                    total += 1
                    per_class[exp_color]["total"] += 1
                    box_color = (0, 0, 255)

                draw_box(debug, x1, y1, x2, y2, label, box_color)

        out_path = out_dir / img_path.name
        cv2.imwrite(str(out_path), debug)

    per_class_acc = {}
    for c, stat in per_class.items():
        if stat["total"] > 0:
            per_class_acc[c] = 100.0 * stat["match"] / stat["total"]
        else:
            per_class_acc[c] = 0.0
    overall_acc = 100.0 * match / total if total > 0 else 0.0

    if total > 0:
        plot_stats(out_dir, colors, conf_mat, per_class_acc, overall_acc)

    print(f"Images: {len(image_paths)}")
    print(f"Detections with HSV check: {total}")
    print(f"Overall HSV match: {overall_acc:.1f}%")
    print("Per-class HSV match:")
    for c in colors:
        print(f"  {c}: {per_class_acc[c]:.1f}%")
    print(f"Outputs in: {out_dir}")


if __name__ == "__main__":
    main()
