# 代码导读：从数据到 ROS2 部署

本文面向第一次接触项目的开发者，按实际工作流解释每一块代码负责什么、读取什么、产出什么，以及推荐从哪里开始阅读。

## 1. 一条主线看懂项目

```text
rosbag / 相机图像
        │
        ▼
数据提取与人工标注准备
        │  scripts/bag_to_yolo.py
        │  scripts/prepare_roboflow_export.py
        ▼
数据集划分与质量检查
        │  scripts/split_dataset.py
        │  scripts/validate_dataset.py
        │  scripts/review_dataset.py
        ▼
YOLOv8 训练
        │  scripts/train_yolov8n.py
        │  scripts/train_h20_finetune.sh
        ▼
离线评估与 A/B
        │  scripts/eval_detection_by_class.py
        │  scripts/compare_eval_reports.py
        ▼
模型导出与 ROS2 推理
        │  scripts/export_onnx.py
        │  src/cone_detector/cone_detector/yolo_detector.py
        ▼
rosbag / Orin 验收
           scripts/orin_validate.sh
           scripts/run_detector_ab_bag.sh
```

正式主线只需要理解上图中的脚本。其余脚本主要用于专项实验、诊断或历史兼容，详见 [`scripts/README.md`](../scripts/README.md)。

## 2. 仓库分区

| 目录 | 主要职责 | 输入 | 输出 |
| --- | --- | --- | --- |
| `configs/` | 数据集和 ROS2 推理参数 | 相对路径、阈值、ROI、话题名 | 训练或节点读取的 YAML |
| `scripts/` | 数据、训练、评估、导出和验收工具 | 数据集、模型、rosbag、配置 | 新数据集、训练目录、JSON/Markdown 报告 |
| `src/cone_detector/` | ROS2 Python 检测包 | 图像话题、YOLO 模型、ROS 参数 | `/yolo/cones` 和可选 debug 图 |
| `src/cone_interfaces/` | ROS2 自定义消息 | 检测框与类别 | `Cone`、`ConeArray` 消息类型 |
| `tests/` | 数据契约和公共函数测试 | 仓库源码与配置 | unittest 通过/失败结果 |
| `docs/` | 项目状态、训练规范和代码导读 | 项目结论 | 面向开发者的说明 |
| `data/` | 本地数据集，Git 忽略 | 图片、YOLO 标签 | train/val/test 数据 |
| `models/` | 本地模型，Git 忽略 | `.pt`、`.onnx`、`.engine` | 训练或部署权重 |
| `runs/` | 生成结果，Git 忽略 | 训练/评估任务 | 权重、指标、日志和报告 |

## 3. 区块 A：数据接入

### 目标

把 rosbag、实时图像或人工标注平台导出的数据，整理成项目统一的 YOLO 数据结构。

### 核心代码

- `scripts/check_rosbag_image_topics.py`：检查 rosbag 中有哪些图像话题，以及图像是否保留颜色。
- `scripts/plan_rosbag_extraction.py`：批量扫描 rosbag，推荐抽帧话题并打印提取命令。
- `scripts/bag_to_yolo.py`：从单个 rosbag、rosbag 目录或实时 ROS2 图像话题保存图片；可只抽图，也可用已有模型生成初始标签。
- `scripts/prepare_roboflow_export.py`：把人工标注平台导出的 YOLOv8 数据重新划分、校验并生成准备报告，不生成伪标签。
- `scripts/dataset_utils.py`：这一区块和后续数据脚本共用的类别映射、标签解析、目录发现、连续帧分组逻辑。

### 统一数据格式

```text
data/dataset_name/
├─ images/
│  ├─ train/
│  └─ val/
├─ labels/
│  ├─ train/
│  └─ val/
└─ cone.yaml
```

每个标签行使用 YOLO 格式：

```text
class_id center_x center_y width height
```

坐标均归一化到 `[0, 1]`。类别编号固定为：

| ID | 类别 |
| ---: | --- |
| 0 | `BLUE` |
| 1 | `RED` |
| 2 | `YELLOW_BIG` |
| 3 | `YELLOW_SMALL` |

### 典型命令

```bash
# 先检查 rosbag 图像话题
python3 scripts/check_rosbag_image_topics.py --help

# 只从 rosbag 抽图，留给人工标注
python3 scripts/bag_to_yolo.py \
  --bag-path rosbag/sample_bag \
  --image-topic /camera/image_raw \
  --extract-only \
  --dataset-name cone_manual

# 准备人工标注平台导出的数据
python3 scripts/prepare_roboflow_export.py \
  --src data/roboflow_export \
  --dataset-name cone_manual_resplit
```

## 4. 区块 B：数据集划分与质量检查

### 为什么不能随机逐图划分

rosbag 中相邻帧高度相似。如果逐图随机划分，同一连续片段可能同时进入 train 和 val，导致验证指标虚高。项目默认按“来源序列 + 帧号区间”组成帧组，再把整个帧组分配到一个 split。

### 核心代码

- `scripts/split_dataset.py`
  - 收集图片和标签；
  - 统一类别名称和类别 ID；
  - 过滤损坏、越界或异常大框；
  - 按连续帧组划分；
  - `balanced` 模式同时近似平衡样本数和各类别框数；
  - 生成新的 `images/`、`labels/` 和可迁移的 `cone.yaml`。
- `scripts/validate_dataset.py`
  - 检查缺图、坏行、错误类别、越界框、空标签；
  - 可以检查一个数据集，也可以递归检查多个数据集。
- `scripts/review_dataset.py`
  - 找出可疑标注，供人工抽查；
  - 不自动修改原始标签。
- `tests/test_dataset_utils.py`
  - 验证类别别名、框合法性、连续帧分组和划分确定性。

### 推荐顺序

```bash
python3 scripts/split_dataset.py \
  --src data/raw_labeled \
  --out-root data/cone_split \
  --split-mode balanced \
  --val-ratio 0.2 \
  --link-mode copy

python3 scripts/validate_dataset.py \
  --dataset-root data/cone_split

python3 scripts/review_dataset.py \
  --dataset-root data/cone_split
```

成功后，训练入口读取 `configs/cone.yaml`；如果数据集目录不同，只修改这个配置中的相对路径。

## 5. 区块 C：训练

### 主训练入口

`scripts/train_yolov8n.py` 是统一训练入口，负责：

- 读取 `configs/cone.yaml` 或命令行指定的数据 YAML；
- 选择基础模型或断点权重；
- 固定训练随机种子；
- 设置输入尺寸、batch、优化器和增强参数；
- 把训练结果写入 `runs/run_name/`；
- 支持把多个数据集合并后再训练。

典型输出由 Ultralytics 生成：

```text
runs/run_name/
├─ weights/
│  ├─ best.pt
│  └─ last.pt
├─ results.csv
├─ results.png
└─ args.yaml
```

### 基础训练示例

```bash
python3 scripts/train_yolov8n.py \
  --data configs/cone.yaml \
  --model models/yolov8n.pt \
  --run-name cone_baseline \
  --device 0 \
  --epochs 80 \
  --imgsz 960 \
  --batch 16
```

### H20 续训

`scripts/train_h20_finetune.sh` 是服务器安全包装层：检查 GPU 是否空闲，设置独立缓存和日志目录，再调用 `train_yolov8n.py`。详细参数和验收门槛见 [`TRAINING_V4_CN.md`](TRAINING_V4_CN.md)。

```bash
bash scripts/train_h20_finetune.sh \
  --gpu 0 \
  --model models/best.pt \
  --run-name cone_finetune
```

## 6. 区块 D：离线评估与实验对比

### 正式基线评估

`scripts/eval_detection_by_class.py` 在固定数据 split 上执行推理，并按 IoU 匹配统计 TP、FP、FN、precision 和 recall。它还按目标尺寸分桶，便于观察远处小目标。

```bash
python3 scripts/eval_detection_by_class.py \
  --model runs/cone_baseline/weights/best.pt \
  --dataset-root data/cone_split \
  --split val \
  --conf 0.25 \
  --iou 0.5 \
  --imgsz 960 \
  --out-json runs/cone_baseline/eval_val.json
```

`scripts/compare_eval_reports.py` 比较两个评估 JSON，避免只凭训练曲线决定是否升级模型。

### 专项 A/B

- ROI：`eval_detection_with_roi.py`、`run_roi_ab_eval.py`、`run_roi_runtime_ab.py`
- 低置信时序门：`eval_temporal_low_conf.py`、`run_temporal_gate_ab.py`
- 延迟：`benchmark_roi_latency.py`
- 天气/原始基线：`run_improvement_baseline.py`
- 属性头：`eval_yolo_roi_attribute_pipeline.py`

这些脚本用于隔离单一变量。比较时必须保持数据、模型、阈值和输入尺寸一致，只修改被测试的因素。

## 7. 区块 E：ROS2 检测节点

### `cone_interfaces`

- `Cone.msg`：一个检测框的中心、宽高、置信度和颜色类别。
- `ConeArray.msg`：同一帧的多个 `Cone`，并携带原始消息头。

### `cone_detector`

核心文件是 `src/cone_detector/cone_detector/yolo_detector.py`：

1. 读取 ROS 参数；
2. 订阅原始或压缩图像；
3. 根据配置裁剪 ROI；
4. 调用 Ultralytics YOLO 推理；
5. 可选执行低置信时序救援和 HSV 颜色检查；
6. 发布检测结果和 debug 图。

| 方向 | 话题 | 类型 | 说明 |
| --- | --- | --- | --- |
| 输入 | 配置中的 `image_topic` | `sensor_msgs/Image` 或 `CompressedImage` | 相机图像 |
| 输出 | `/yolo/cones` | `cone_interfaces/ConeArray` | 检测框、类别、置信度 |
| 输出 | `/yolo/debug_image` | `sensor_msgs/Image` | 可选可视化结果 |

生产参数统一由 `configs/yolo_detector.yaml` 管理，不建议直接修改 Python 中的默认值。

```bash
source /opt/ros/humble/setup.bash
colcon build --symlink-install
source install/setup.bash

ros2 run cone_detector yolo_detector --ros-args \
  --params-file configs/yolo_detector.yaml
```

`src/image_publisher.py` 用本地图片模拟相机话题；`src/test_image.py` 是无需 ROS2 的单图模型测试工具，二者都属于调试辅助入口。

## 8. 区块 F：导出、Orin 和 rosbag 验收

- `scripts/export_onnx.py`：把 `.pt` 导出为不含 NMS 的 ONNX。
- `scripts/orin_env_check_no_torch.sh`：检查 Orin 上已有环境，不主动覆盖 JetPack 自带组件。
- `scripts/orin_validate.sh`：构建工作区、播放指定 rosbag、检查话题频率和节点错误。
- `scripts/orin_rviz_demo.sh`：启动检测、rosbag 和 RViz 的演示流程。
- `scripts/run_detector_ab_bag.sh`：在同一 rosbag 上比较 baseline 与 candidate。
- `scripts/run_detector_ab_suite.py`：跨多个 rosbag 汇总 A/B 结论。
- `scripts/run_raw_vs_compressed_benchmark.sh`：比较原始图和压缩图输入的输出、频率和延迟。

TensorRT `.engine` 必须在目标 Orin 和目标 TensorRT/JetPack 环境中生成，不提交 Git。

## 9. 配置之间的关系

| 文件 | 谁读取 | 作用 |
| --- | --- | --- |
| `configs/cone.yaml` | `train_yolov8n.py` / Ultralytics | 当前训练集和验证集位置、类别顺序 |
| `configs/yolo_detector.yaml` | ROS2 检测节点 | 当前生产模型、阈值、ROI、话题和时序策略 |
| `configs/yolo_detector_candidate_*.yaml` | A/B 脚本 | 候选参数，不直接视为生产配置 |
| `configs/yolo_detector_preview_more_boxes.yaml` | 人工预览 | 更激进地显示候选框，不用于正式指标 |
| `configs/cone_all.yaml`、`cone_bag_2026.yaml` | 历史脚本 | legacy，不用于当前 v4 主线 |

## 10. 新开发者推荐阅读顺序

1. 根目录 `README.md`：确认项目目标和当前主线。
2. 本文：理解端到端数据流。
3. `configs/cone.yaml` 与 `configs/yolo_detector.yaml`：理解数据和部署参数。
4. `scripts/dataset_utils.py`、`split_dataset.py`：理解数据契约和防泄漏划分。
5. `scripts/train_yolov8n.py`：理解训练参数如何进入 Ultralytics。
6. `scripts/eval_detection_by_class.py`：理解项目如何判断模型好坏。
7. `src/cone_detector/cone_detector/yolo_detector.py`：理解在线推理和 ROS 输出。

## 11. 修改代码时的边界

- 改类别顺序时，必须同步数据 YAML、`dataset_utils.py`、ROS 消息消费者和测试。
- 改训练数据时，必须重新运行划分、校验和固定验证集评估。
- 改推理阈值、ROI、HSV 或时序策略时，一次只改一个变量并做 A/B。
- 不把 `data/`、`models/`、`runs/`、rosbag 或设备专用 TensorRT engine 提交到 Git。
- 新增正式入口时，同时更新根 README、本代码导读和 `scripts/README.md`。
