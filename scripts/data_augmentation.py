import argparse
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description="Inspect a YOLO dataset and show augmentation guidance")
    parser.add_argument("--dataset-root", type=Path, default=Path.cwd())
    args = parser.parse_args()
    dataset_root = args.dataset_root.resolve()
    image_dir = dataset_root / "images" / "train"
    label_dir = dataset_root / "labels" / "train"

    if not image_dir.is_dir() or not label_dir.is_dir():
        raise FileNotFoundError(
            "未找到 images/train 和 labels/train；请在数据集根目录运行此脚本，"
            "或直接使用 train_yolov8n.py 的增强参数。"
        )

    print("✓ 数据增强脚本已准备就绪")
    print("\n方案：实时增强（推荐）")
    print("- 在训练时动态增强数据")
    print("- 节省磁盘空间")
    print("- 提供更多样化的训练数据")

    print("\n当前数据集统计：")
    all_images = sum(
        1 for path in image_dir.iterdir() if path.suffix.lower() in (".jpg", ".jpeg", ".png")
    )
    all_labels = sum(1 for path in label_dir.iterdir() if path.suffix.lower() == ".txt")
    print(f"- 图像数量：{all_images}")
    print(f"- 标签数量：{all_labels}")

    print("\n推荐在训练脚本中使用以下增强：")
    print("""
from ultralytics import YOLO

model = YOLO("models/yolov8n.pt")
model.train(
    data=str(ROOT / "configs/cone.yaml"),
    epochs=100,
    imgsz=640,
    batch=16,
    device=0,
    augment=True,  # 启用内置数据增强
    project="runs",
    name="cone_yolov8n",
    patience=20,
    mosaic=1.0,    # 启用mosaic增强
    flipud=0.5,    # 垂直翻转
    fliplr=0.5,    # 水平翻转
    degrees=10,    # 随机旋转
    translate=0.1, # 随机平移
    scale=0.1,     # 随机缩放
)
""")


if __name__ == "__main__":
    main()
