# 脚本索引

脚本暂时不移动，避免破坏历史命令；使用时按下面的主次选择。

## 当前主流程

- `dataset_utils.py`：类别、标签和数据布局公共函数。
- `split_dataset.py`：连续帧分组与类别平衡划分。
- `validate_dataset.py`：格式、范围、缺图和类别校验。
- `review_dataset.py`：可疑框抽查。
- `train_yolov8n.py`：统一训练入口。
- `train_h20_finetune.sh`：共享 H20 上的安全续训入口。
- `export_onnx.py`：模型导出。

## 数据接入

- `check_rosbag_image_topics.py`、`plan_rosbag_extraction.py`
- `bag_to_yolo.py`
- `select_roboflow_candidates.py`、`make_candidate_contact_sheets.py`
- `prepare_roboflow_export.py`

## 评估和 A/B

- `eval_detection_by_class.py`
- `eval_detection_with_roi.py`
- `eval_temporal_low_conf.py`
- `compare_eval_reports.py`
- `benchmark_roi_latency.py`
- `run_roi_ab_eval.py`、`run_roi_runtime_ab.py`、`run_temporal_gate_ab.py`

## Orin/ROS 验收

- `orin_validate.sh`
- `orin_rviz_demo.sh`
- `run_detector_ab_bag.sh`
- `run_raw_vs_compressed_benchmark.sh`

## 实验性工具

蓝色/类别过采样、SAHI/Grounded 自动标注、HSV、attribute head、self-training 和 hardcase 脚本均属于研究工具。除非当前实验计划明确要求，否则不要把它们串入正式训练。

`data_augmentation.py`、`xml2txt.py` 属于早期兼容工具；Roboflow v4 主线不使用它们。
