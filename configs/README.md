# 配置文件状态

| 文件 | 状态 | 用途 |
| --- | --- | --- |
| `yolo_detector.yaml` | 当前生产主配置 | ROI 0.30、BLUE/RED 时序救援、HSV/debug 关闭 |
| `cone.yaml` | 当前数据入口 | 指向 v4 balanced 的相对路径 |
| `yolo_detector_candidate_roi030_blue_red_temporal.yaml` | 已验证参考 | 保留历史候选参数，和主配置对照 |
| `yolo_detector_preview_more_boxes.yaml` | 人工预览 | 非部署配置，阈值激进 |
| `yolo_detector_candidate_roi030.yaml` | 历史 A/B | 只隔离 ROI 变量 |
| `yolo_detector_ab_no_hsv.yaml` | 历史 A/B | HSV 对比 |
| `yolo_detector_ab_hsv_relaxed.yaml` | 历史 A/B | HSV 对比 |
| `cone_all.yaml` | legacy | 旧 v1 合并数据，不用于 v4 |
| `cone_bag_2026.yaml` | legacy | 旧 rosbag 数据配置 |

部署模型统一放在工作区 `models/best.pt`。运行 ROS2 节点前先 `cd` 到工作区根目录，使相对模型路径可解析。
