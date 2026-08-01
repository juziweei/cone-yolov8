# 脚本功能索引

本目录暂时保持扁平结构，以免破坏历史命令。本文件按工作任务分组；不要按文件名或字母顺序猜用途。

状态说明：

- **主线**：当前正式流程的推荐入口。
- **辅助**：主线的检查、汇总或可视化工具。
- **专项实验**：只在验证某个假设时使用，不默认进入正式训练。
- **兼容/历史**：保留旧格式或旧工作流支持，新任务通常不用。

完整端到端说明见 [`docs/CODE_GUIDE_CN.md`](../docs/CODE_GUIDE_CN.md)。

## 1. 不知道用哪个脚本时

| 你要做什么 | 首选脚本 |
| --- | --- |
| 查看 rosbag 里哪个图像话题可用 | `check_rosbag_image_topics.py` |
| 从 rosbag 抽图或生成初始 YOLO 数据 | `bag_to_yolo.py` |
| 整理人工标注平台导出的数据 | `prepare_roboflow_export.py` |
| 重新划分 train/val，防止连续帧泄漏 | `split_dataset.py` |
| 检查标签是否合法 | `validate_dataset.py` |
| 找出可疑框供人工复核 | `review_dataset.py` |
| 正式训练 YOLOv8 | `train_yolov8n.py` |
| 在 H20 上安全续训 | `train_h20_finetune.sh` |
| 按类别评估 precision/recall | `eval_detection_by_class.py` |
| 比较两个模型评估报告 | `compare_eval_reports.py` |
| 导出 ONNX | `export_onnx.py` |
| 在 Orin 上用 rosbag 验收 | `orin_validate.sh` |
| baseline/candidate 做整条 ROS A/B | `run_detector_ab_bag.sh` |

## 2. 公共数据逻辑

| 脚本 | 状态 | 作用 | 输入 / 输出 |
| --- | --- | --- | --- |
| `dataset_utils.py` | 主线 | 定义固定类别顺序、类别别名、YOLO 框解析、框合法性、数据目录识别和连续帧分组。它是多个数据脚本共用的库，不单独运行。 | 输入：名称、标签行、数据目录；输出：标准类别 ID、合法框、split 映射、帧组键。 |

修改类别或标签格式时，应先改这里并同步更新测试。

## 3. rosbag、图像和标注数据接入

| 脚本 | 状态 | 作用 | 输入 / 输出 |
| --- | --- | --- | --- |
| `check_rosbag_image_topics.py` | 辅助 | 读取 rosbag metadata 和少量帧，列出图像话题、消息类型、数量、尺寸与色彩信息。 | 输入：rosbag；输出：终端检查报告。 |
| `plan_rosbag_extraction.py` | 辅助 | 批量扫描 rosbag，并为每个包选择图像话题、打印建议的抽帧命令。 | 输入：`rosbag/`；输出：计划表和命令，不直接抽图。 |
| `bag_to_yolo.py` | 主线 | 从单个 rosbag、多个 rosbag 或实时 ROS2 话题保存图片；可只抽图，也可调用已有 YOLO 模型生成初始标签。 | 输入：图像话题/rosbag/可选模型；输出：`data/.../images`、`labels`、数据 YAML。 |
| `download_roboflow_raw.py` | 辅助 | 使用显式 API Key、workspace 和 project 参数下载人工标注平台的原始图片与框。 | 输入：平台凭据与项目名；输出：本地图片和 YOLO 标签。凭据不得写入代码。 |
| `select_roboflow_candidates.py` | 辅助 | 按清晰度、亮度、颜色、模型不确定性和多样性筛选值得人工标注的帧。 | 输入：候选图片和可选模型；输出：评分 CSV、入选 CSV、可选图片副本。 |
| `make_candidate_contact_sheets.py` | 辅助 | 把候选 CSV 中的图片拼成接触表，便于快速人工浏览。 | 输入：候选 manifest；输出：联系表图片和索引。 |
| `prepare_roboflow_export.py` | 主线 | 对人工标注平台导出的 YOLOv8 数据重新分组划分、校验、抽查，并生成后续训练命令和报告；不做伪标签。 | 输入：导出数据集；输出：标准数据集、日志和 Markdown 报告。 |
| `make_dataset_yaml.py` | 兼容/历史 | 为多个已有数据目录生成组合数据 YAML。 | 输入：数据根目录；输出：YAML。新主线通常直接使用 `configs/cone.yaml`。 |

## 4. 数据划分、清洗和人工复核

| 脚本 | 状态 | 作用 | 输入 / 输出 |
| --- | --- | --- | --- |
| `split_dataset.py` | 主线 | 按来源序列和帧号分组，再执行 balanced/hash/random 划分；统一类别 ID 并过滤异常框。 | 输入：已标注数据；输出：新的 `images/train|val`、`labels/train|val`、`cone.yaml`。 |
| `validate_dataset.py` | 主线 | 检查缺图、空标签、坏行、错误类别、越界框和尺寸异常。 | 输入：一个或多个数据集；输出：统计和错误样例，默认不改文件。 |
| `review_dataset.py` | 主线 | 按面积、长宽比和边界等规则标出可疑标签，供人工复核。 | 输入：数据集；输出：复核统计和可疑项。 |
| `filter_small_boxes.py` | 专项实验 | 按归一化框尺寸过滤过小标注。 | 输入：YOLO 标签目录；输出：过滤后的标签。会改变训练分布，使用前需保留原数据。 |
| `rank_frames_for_review.py` | 辅助 | 使用当前模型给未标注/待复核图片排序，把最有标注价值的帧排在前面。 | 输入：图片目录、模型；输出：排序 CSV 和可选 top-K 图片。 |
| `extract_red_yellow_hardcases.py` | 专项实验 | 从 `/yolo` 相关输出中提取红/黄类别的困难样本。 | 输入：检测流或记录；输出：hard-case 图片/记录。 |
| `build_blue_boost_dataset.py` | 专项实验 | 复制含 BLUE 的训练样本，构造蓝锥过采样数据集。 | 输入：标准数据集；输出：新数据集。 |
| `build_class_boost_dataset.py` | 专项实验 | 对指定类别做轻量样本复制，实现通用类别过采样。 | 输入：标准数据集和目标类；输出：新数据集。 |

## 5. 训练和模型生成

| 脚本 | 状态 | 作用 | 输入 / 输出 |
| --- | --- | --- | --- |
| `train_yolov8n.py` | 主线 | 统一 YOLOv8 训练入口；管理数据 YAML、基础权重、运行名、设备、优化器、增强、随机种子和输出目录。 | 输入：数据 YAML、`.pt` 权重；输出：`runs/.../weights/best.pt`、曲线和参数记录。 |
| `train_h20_finetune.sh` | 主线 | H20 续训包装器；检查指定 GPU 占用，设置环境和输出位置，再调用主训练脚本。 | 输入：GPU ID、旧权重、数据配置；输出：续训 run。 |
| `self_train.py` | 专项实验 | 多轮伪标签 self-training 编排，只适合有明确实验计划时使用。 | 输入：rosbag、起始模型；输出：多轮伪标签数据和训练 run。 |
| `train_roi_attribute_head.py` | 专项实验 | 从已有 YOLO 框裁剪 ROI，训练轻量颜色/属性分类头并评估。 | 输入：数据集和框；输出：属性头模型与指标。 |
| `data_augmentation.py` | 兼容/历史 | 检查数据目录并打印 Ultralytics 在线增强示例，本身不生成增强图片。 | 输入：数据集；输出：统计和参数建议。 |
| `grounded_auto_label_yolo.py` | 专项实验 | 使用 GroundingDINO/Grounded-SAM 自动生成 YOLO 标签。 | 输入：图片和文本提示；输出：自动标签。必须人工复核。 |
| `sahi_auto_label_yolo.py` | 专项实验 | 使用 SAHI 切片推理为小目标生成 YOLO 标签。 | 输入：图片和 YOLO 模型；输出：自动标签。必须人工复核。 |
| `xml2txt.py` | 兼容/历史 | 把旧 XML 框标注转换为 YOLO TXT。 | 输入：XML；输出：TXT。当前 v4 主线不用。 |

## 6. 离线精度、延迟和策略实验

| 脚本 | 状态 | 作用 | 输入 / 输出 |
| --- | --- | --- | --- |
| `eval_detection_by_class.py` | 主线 | 在固定 split 上按 IoU 匹配统计各类 TP/FP/FN、precision、recall 和目标尺寸分桶结果。 | 输入：模型、数据集；输出：终端指标和可选 JSON。 |
| `compare_eval_reports.py` | 主线 | 比较两份分类别评估 JSON，突出提升、退化和门槛结果。 | 输入：baseline/candidate JSON；输出：对比报告。 |
| `eval_detection_with_roi.py` | 专项实验 | 在推理前裁剪 ROI，再用与基线一致的匹配规则计算精度。 | 输入：模型、数据集、ROI；输出：ROI 评估指标。 |
| `benchmark_roi_latency.py` | 专项实验 | 在固定数据 split 上测量单个 ROI/输入尺寸组合的内存推理延迟。 | 输入：模型和数据；输出：延迟统计。 |
| `run_roi_ab_eval.py` | 专项实验 | 批量运行 ROI 与输入尺寸的精度 A/B。 | 输入：实验矩阵；输出：多组评估及汇总。 |
| `run_roi_runtime_ab.py` | 专项实验 | 比较 baseline 与 ROI 方案的运行时间。 | 输入：模型、数据和 ROI；输出：运行时对比。 |
| `eval_temporal_low_conf.py` | 专项实验 | 在按时间排序且去重的验证子集上评估因果低置信时序门。 | 输入：逐帧预测/数据；输出：时序救援指标。 |
| `run_temporal_gate_ab.py` | 专项实验 | 编排时序门参数 A/B，汇总不同门控设置。 | 输入：参数组合；输出：A/B 报告。 |
| `hsv_eval.py` | 专项实验 | 评估检测框内部 HSV 颜色证据与模型类别的一致性。 | 输入：图片、标签/预测；输出：颜色一致性统计。 |
| `eval_yolo_roi_attribute_pipeline.py` | 专项实验 | 用 ROI 属性头重新分类 YOLO 框并评估完整组合管线。 | 输入：YOLO 模型、属性头、数据；输出：组合指标。 |
| `run_improvement_baseline.py` | 辅助 | 生成阶段性 raw/阴天模拟分类别基线和证据报告。 | 输入：模型和固定数据；输出：JSON 与 Markdown 基线报告。 |

## 7. ROS/rosbag A/B 与结果分析

| 脚本 | 状态 | 作用 | 输入 / 输出 |
| --- | --- | --- | --- |
| `run_detector_ab_bag.sh` | 主线 | 在同一 rosbag 上依次运行 baseline 和 candidate ROS 参数，采集频率、延迟和检测输出。 | 输入：rosbag、两份参数；输出：两组日志和原始证据。 |
| `compare_detector_ab_metrics.py` | 辅助 | 读取上述 A/B 日志，计算输出匹配、相对 FP/recall-like、频率和延迟变化。 | 输入：baseline/candidate 日志；输出：指标 JSON/报告。 |
| `analyze_detector_ab_diff.py` | 辅助 | 定位 baseline-only 和 candidate-only 检测，帮助解释差异来自哪些帧或类别。 | 输入：A/B cone echo 日志；输出：差异明细。 |
| `run_detector_ab_windows.py` | 辅助 | 在同一有效 rosbag 的多个时间窗口重复 A/B，降低单一片段偶然性。 | 输入：rosbag 和窗口设置；输出：分窗口汇总。 |
| `run_detector_ab_suite.py` | 辅助 | 跨多个 rosbag 编排 A/B，并汇总 pass/fail/blocked。 | 输入：bag 列表和参数；输出：总体验收报告。 |
| `run_blue_ab_eval.sh` | 专项实验 | 针对 BLUE 相关策略组合运行设备侧验收。 | 输入：rosbag、模型；输出：实验日志和指标。 |
| `run_raw_vs_compressed_benchmark.sh` | 专项实验 | 比较 raw 与 compressed 图像输入对检测、频率和延迟的影响。 | 输入：同时含两种话题的 rosbag；输出：两组日志。 |
| `compare_raw_compressed_metrics.py` | 辅助 | 解析 raw/compressed 日志并生成误差、频率和延迟汇总。 | 输入：两组日志；输出：对比报告。 |

## 8. 导出和 Orin 验收

| 脚本 | 状态 | 作用 | 输入 / 输出 |
| --- | --- | --- | --- |
| `export_onnx.py` | 主线 | 将 Ultralytics `.pt` 导出成不含 NMS 的 ONNX。 | 输入：`.pt`；输出：`.onnx`。 |
| `orin_env_check_no_torch.sh` | 辅助 | 只读检查 Orin 的 JetPack、Python、CUDA/TensorRT 和已有依赖，避免覆盖设备自带 PyTorch。 | 输入：目标设备环境；输出：环境检查结果。 |
| `orin_validate.sh` | 主线 | 在目标工作区构建并启动检测节点，播放指定 rosbag，检查输出频率、debug 话题和错误。 | 输入：工作区、参数、rosbag；输出：验收日志。 |
| `orin_rviz_demo.sh` | 辅助 | 启动检测节点、rosbag 播放和 RViz，用于人工演示与目视检查。 | 输入：参数、rosbag、显示环境；输出：RViz 会话和日志。 |

TensorRT engine 与目标设备、JetPack 和 TensorRT 版本相关，不应在其他机器生成后直接作为通用产物提交。

## 9. 推荐主流程

```bash
# 1. 划分
python3 scripts/split_dataset.py \
  --src data/raw_labeled \
  --out-root data/cone_split \
  --split-mode balanced

# 2. 校验
python3 scripts/validate_dataset.py \
  --dataset-root data/cone_split

# 3. 训练
python3 scripts/train_yolov8n.py \
  --data data/cone_split/cone.yaml \
  --model models/yolov8n.pt \
  --run-name cone_baseline \
  --device 0

# 4. 固定验证集评估
python3 scripts/eval_detection_by_class.py \
  --model runs/cone_baseline/weights/best.pt \
  --dataset-root data/cone_split \
  --split val \
  --out-json runs/cone_baseline/eval_val.json
```

## 10. 使用规则

1. 数据准备、训练和评估命令都从仓库根目录执行。
2. 正式结果必须记录数据版本、模型起点、代码提交、完整参数、设备和输出目录。
3. 专项实验脚本不能替代固定验证集基线。
4. 自动标注结果必须人工抽查后才能进入训练。
5. `data/`、`models/`、`runs/`、rosbag 和设备生成的 engine 不进入 Git。
