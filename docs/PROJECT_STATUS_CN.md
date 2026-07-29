# 项目状态与技术方案

更新时间：2026-07-23

## 1. 审查结论

项目不是“代码完全不可用”，而是“有效能力很多，但缺少主线管理”。数据处理、训练、离线评估、ROS 推理和 Orin 验收工具都已存在；混乱主要来自：

1. 约 48 个实验脚本平铺在 `scripts/`，生产入口和一次性实验没有分层。
2. 多份配置同时存在，之前的 `yolo_detector.yaml` 并不是已经验证过的最佳候选。
3. 根目录文档重复、编码显示不稳定，旧路径和旧数据版本较多。
4. 多个 Python 脚本曾写死本机工作区路径，难以迁移到训练服务器。
5. 训练脚本原来固定使用 CUDA 设备 0，会在共享服务器上带来资源冲突风险。
6. 项目元数据声称实现 LiDAR fusion，但代码实际只输出供融合使用的二维视觉结果。

本轮整理没有删除历史资产，而是建立权威入口、标注文件状态，并修复主流程的可移植性和 GPU 选择能力。

## 2. 当前目标和边界

目标：

- 尽量多地召回远处小锥桶。
- 改善 BLUE，兼顾 RED 和 YELLOW_SMALL。
- 维持足够实时的 `/yolo/cones` 输出频率。
- 为雷达融合提供颜色、大小、二维框和置信度。

不在本项目范围：雷达点云处理、相机雷达外参、三维定位和最终融合器。

## 3. 当前数据证据

最终数据集为 `data/cone_detection_last_v4_balanced`：

- 1,948 张图，train/val 为 1,560/388。
- 12,786 个有效目标。
- BLUE 4,867；RED 5,255；YELLOW_BIG 470；YELLOW_SMALL 2,194。
- 连续帧组交叉为 0。
- 10 张负样本图，占比仅约 0.5%。
- 10,829/12,786（约 84.7%）目标面积不超过 1,024 px²。
- BLUE、RED、YELLOW_SMALL 的框高中位数分别约 15、17、15 像素。

因此当前数据已经非常偏向远处小目标，使用 `imgsz=960` 续训有明确依据。主要数据缺口不是“小目标数量不够”，而是困难负样本太少、独立场景 holdout 不足。

## 4. 历史模型证据

旧主模型记录：

- mAP50：0.92297
- mAP50-95：0.72778
- precision：0.91593
- recall：0.86287
- BLUE precision/recall：76.96% / 86.64%
- RED precision/recall：79.86% / 86.84%
- YELLOW_BIG precision/recall：97.43% / 98.06%
- YELLOW_SMALL precision/recall：90.48% / 87.80%
- tiny precision/recall：80.33% / 85.68%
- Orin 历史输出约 22.978Hz

这些指标来自旧固定验证集，只能作为历史基线。拿到旧 `best.pt` 后，必须先在当前 v4 val 上重跑 baseline，之后才能公平比较新模型。

## 5. 选定方案

### 模型训练

继续使用 YOLOv8n 四分类，不更换大模型，不启用已经失败的 ROI attribute head 主线：

- 从旧 `best.pt` 低学习率续训 30 epoch。
- `imgsz=960`，batch 16，AdamW，`lr0=0.0008`。
- mosaic 0.30，最后 10 epoch 关闭。
- mixup 0、vertical flip 0、horizontal flip 0.5。
- hue 增强降到 0.005，避免破坏颜色语义。

### 在线推理

采用已验证候选：

- ROI：只推理 `y>=0.30`，符合相机视角并提升频率。
- 正常发布阈值：0.25。
- BLUE/RED 候选阈值：0.15。
- 低置信候选需面积至少 50 px²、连续 2 帧、中心距离不超过 40px。
- 不救援 YELLOW_SMALL，避免其 precision 明显下降。
- HSV 默认关闭。
- debug 图在部署时关闭。
- 先以 inference `imgsz=640` 部署，再只做一次 640/768 A/B。

### 下一轮数据

第一轮 v4 续训完成后，不立即盲目重复训练。先从独立 rosbag 挖掘：

- 100–200 张易误检但无锥桶的困难负样本。
- 真实阴天/低饱和度 BLUE。
- 高速运动模糊和强逆光远距锥桶。

这比继续复制 BLUE 正样本更可能改善 precision 和真实泛化。

## 6. 不采用的方案

- Roboflow Static Crop：视角会随道路变化，固定裁剪会丢目标。
- Grayscale：任务依赖颜色类别。
- 大幅 Hue 变化：会污染 RED/BLUE/YELLOW 语义。
- 全类别低置信放行：历史实验会伤害 YELLOW_SMALL precision。
- 仅靠 HSV 改标签：真实光照下不稳定且增加延迟。
- 直接换 YOLOv8s：当前先验证数据收益；否则会牺牲 Orin 实时性。
- 直接采用二阶段 attribute head：已有端到端实验未通过。

## 7. 当前风险

1. 旧 `best.pt` 尚未到位，不能建立当前 v4 baseline。
2. v4 的 val 虽按时间组隔离，但仍来自有限 bag；最终必须用未参与训练的 rosbag/实车序列。
3. 负样本仅 10 张，BLUE/RED 的误检问题可能仍存在。
4. Windows 只能完成静态检查；ROS2、TensorRT 和 Orin 性能必须在 Linux 验收。
5. 共享 H20 服务器必须显式选择空闲 GPU，禁止默认抢 GPU 0。

## 8. 验收顺序

1. 旧 best 在 v4 val 上跑 baseline。
2. 续训 v4，保存完整 `args.yaml`、`results.csv`、曲线、混淆矩阵和 best.pt。
3. 相同数据、阈值和脚本比较 baseline/candidate。
4. 只有离线指标通过，才拷贝模型到 Orin。
5. Orin 只做最终 640/768 两档和一个固定 rosbag 的验收，不进行大量现场试错。
