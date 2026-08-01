# Driverless Cone Detection

基于 ROS2 Humble 与 YOLOv8n 的四类锥桶视觉检测项目。当前职责是输出锥桶的二维框、颜色/大小类别和置信度，供后续雷达融合使用；本仓库不实现雷达与融合算法。

## 当前主线

- 类别顺序固定为：`BLUE`、`RED`、`YELLOW_BIG`、`YELLOW_SMALL`。
- 当前数据集：`data/cone_detection_last_v4_balanced/`。
- 当前训练入口：`scripts/train_yolov8n.py`。
- H20 续训入口：`scripts/train_h20_finetune.sh`。
- 当前部署配置：`configs/yolo_detector.yaml`。
- ROS2 节点入口：`ros2 run cone_detector yolo_detector`。

不要从文件名猜测主线。项目状态、训练方案和历史文件用途统一以 `docs/` 下的文档为准。

## 代码功能总览

| 工作区块 | 主要代码 | 解决的问题 | 主要产出 |
| --- | --- | --- | --- |
| 数据接入 | `bag_to_yolo.py`、`prepare_roboflow_export.py` | 从 rosbag/人工标注结果生成 YOLO 数据 | 图片、标签、准备报告 |
| 数据划分与检查 | `split_dataset.py`、`validate_dataset.py` | 防止连续帧泄漏并检查标签质量 | train/val 数据集、`cone.yaml` |
| 模型训练 | `train_yolov8n.py`、`train_h20_finetune.sh` | 训练或续训 YOLOv8 | `runs/.../weights/best.pt` |
| 离线评估 | `eval_detection_by_class.py`、`compare_eval_reports.py` | 按类别和尺寸比较模型 | JSON 指标与 A/B 结论 |
| ROS2 在线推理 | `src/cone_detector/` | 从相机图像生成锥桶检测消息 | `/yolo/cones`、debug 图 |
| Orin/rosbag 验收 | `orin_validate.sh`、`run_detector_ab_bag.sh` | 检查设备性能和真实序列效果 | 频率、延迟、错误和对比报告 |

第一次阅读建议先看 [`docs/CODE_GUIDE_CN.md`](docs/CODE_GUIDE_CN.md)，其中按“数据 → 划分 → 训练 → 评估 → ROS2 → Orin”解释了每块代码的输入、输出和推荐命令。逐个脚本反查用途时看 [`scripts/README.md`](scripts/README.md)。

## 目录

```text
cone_ws/
├─ configs/                 # 当前配置及历史 A/B 配置
├─ data/                    # 数据集；大文件不进入 Git
├─ docs/                    # 权威项目状态、训练与文档索引
├─ scripts/                 # 数据、训练、评估和设备验收工具
├─ src/
│  ├─ cone_detector/        # ROS2 Python 检测节点
│  └─ cone_interfaces/      # Cone / ConeArray 消息
├─ tests/                   # 可在非 ROS 环境运行的静态/单元测试
├─ models/                  # best.pt；不进入 Git
└─ runs/                    # 训练与评估输出；不进入 Git
```

## 数据集现状

`cone_detection_last_v4_balanced` 共 1,948 张图、12,786 个框：

| split | images | BLUE | RED | YELLOW_BIG | YELLOW_SMALL |
| --- | ---: | ---: | ---: | ---: | ---: |
| train | 1,560 | 3,882 | 4,170 | 375 | 1,763 |
| val | 388 | 985 | 1,085 | 95 | 431 |

连续帧组没有跨 train/val，坏框、越界框和缺图均为 0。10 张空标签图是有效负样本。

## 快速校验

```bash
python3 scripts/validate_dataset.py \
  --dataset-root data/cone_detection_last_v4_balanced

python3 -m unittest discover -s tests -v
```

## H20 续训

先把旧模型放到项目上一级的 `models/best.pt`，再显式选择空闲 GPU：

```bash
cd cone-yolov8
bash scripts/train_h20_finetune.sh --gpu 1
```

脚本会拒绝使用显存占用超过 1GB 的 GPU，除非人工显式覆盖。完整说明见 `docs/TRAINING_V4_CN.md`。

## ROS2 部署

把待部署模型放到工作区的 `models/best.pt`，从工作区根目录执行：

```bash
source /opt/ros/humble/setup.bash
colcon build --symlink-install
source install/setup.bash

ros2 run cone_detector yolo_detector --ros-args \
  --params-file configs/yolo_detector.yaml
```

当前生产配置默认：ROI `y>=0.30`、发布阈值 `0.25`、蓝/红低置信候选 `0.15`、连续 2 帧、HSV 关闭、debug 图关闭、推理输入 640。

## 项目规则

1. 数据集和模型文件不提交 Git。
2. 新训练必须记录：数据 YAML、起始权重、完整参数、代码版本、GPU、输出目录和评估结果。
3. 不直接使用 Roboflow 的随机 split；必须在本地按连续帧组重新划分。
4. 不用同一验证集反复调参后再宣称最终泛化效果；最终效果由独立 rosbag/实车序列验收。
5. 历史脚本和配置暂不删除，但不得作为默认入口。

## 公开仓库安全边界

- 仓库不包含数据集、模型权重、TensorRT engine、rosbag、评测图片或训练输出。
- API Key 和其他凭据只通过环境变量或命令行传入，不写入代码、配置或文档。
- 设备账号、IP、Xauthority 和站点专用远程自动化脚本不进入公开仓库。
- 项目路径默认从脚本位置推导；`models/`、`data/`、`runs/` 等均使用相对路径。

## 文档入口

- `docs/CODE_GUIDE_CN.md`：按端到端流程解释各代码区块、数据契约和阅读顺序。
- `docs/PROJECT_STATUS_CN.md`：当前状态、审查结论与技术方案。
- `docs/TRAINING_V4_CN.md`：H20 续训、评估和验收步骤。
- `docs/README.md`：当前与历史文档索引。
- `configs/README.md`：配置文件主次说明。
- `scripts/README.md`：脚本分类与推荐入口。
