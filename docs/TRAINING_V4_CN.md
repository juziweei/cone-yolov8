# v4 数据集 H20 续训与验收

## 1. 服务器布局

```text
project-root/
├─ cone-yolov8/   # 项目与 v4 balanced 数据
├─ env -> <python-environment>
├─ models/        # 放旧 best.pt
├─ runs/          # 新训练输出
├─ logs/          # 后台日志
└─ .ultralytics/  # 独立 Ultralytics 设置
```

共享环境已验证为 Python 3.10、PyTorch 2.0.0+cu118、Ultralytics 8.4.41，并能在 H20 上运行。不得对该共享环境执行 pip/conda install。

## 2. 开训前

将旧模型放到：

```text
../models/best.pt
```

检查数据：

```bash
cd cone-yolov8
../env/bin/python scripts/validate_dataset.py \
  --dataset-root data/cone_detection_last_v4_balanced
```

必须先用旧模型在当前 val 上建立 baseline。baseline 与新模型必须使用相同 `imgsz/conf/iou`。

```bash
cd cone-yolov8
mkdir -p ../runs/v4_baseline
CUDA_VISIBLE_DEVICES=1 ../env/bin/python scripts/eval_detection_by_class.py \
  --model ../models/best.pt \
  --dataset-root data/cone_detection_last_v4_balanced \
  --split val \
  --conf 0.25 \
  --iou 0.5 \
  --imgsz 960 \
  --out-json ../runs/v4_baseline/eval_raw.json
```

## 3. 正式续训参数

推荐只使用一张空闲 H20：

```bash
cd cone-yolov8
bash scripts/train_h20_finetune.sh \
  --gpu 1 \
  --model ../models/best.pt \
  --run-name cone_v4_ft_img960_e30
```

后台启动时：

```bash
nohup bash scripts/train_h20_finetune.sh \
  --gpu 1 \
  --model ../models/best.pt \
  --run-name cone_v4_ft_img960_e30 \
  > ../logs/cone_v4_ft_img960_e30.log 2>&1 &
```

参数理由：

| 参数 | 值 | 原因 |
| --- | ---: | --- |
| epochs | 30 | 旧模型续训，不做长时间重训 |
| imgsz | 960 | 84.7% 标注属于小目标 |
| batch | 16 | 单 H20 保守配置，不抢占多卡 |
| lr0 | 0.0008 | 降低遗忘旧能力的风险 |
| mosaic | 0.30 | 保留尺度多样性，避免过强拼接 |
| close_mosaic | 10 | 末期回到真实图像分布 |
| hsv_h | 0.005 | 保护颜色类别语义 |
| mixup/flipud | 0 | 不制造不符合相机视角的样本 |

## 4. 资源规则

- 启动前重新运行 `nvidia-smi`。
- 默认拒绝显存占用超过 1GB 的 GPU。
- 不终止、不暂停、不修改其他人的进程或环境。
- 不使用多卡训练；当前数据规模不需要。
- 训练输出和日志只写项目根目录下的 `runs/` 和 `logs/`。

## 5. 离线验收

相对旧模型在同一 v4 val 上，候选模型至少满足：

1. overall mAP50-95 不下降超过 0.01。
2. overall recall 不下降超过 1 个百分点。
3. BLUE 或 tiny recall 有明确提升，目标至少 +2 个百分点。
4. BLUE/RED precision 各自下降不超过 2 个百分点。
5. YELLOW_BIG recall 下降不超过 1 个百分点。
6. YELLOW_SMALL precision 不得因低置信策略明显下降。

候选模型评估示例：

```bash
CUDA_VISIBLE_DEVICES=1 ../env/bin/python scripts/eval_detection_by_class.py \
  --model ../runs/cone_v4_ft_img960_e30/weights/best.pt \
  --dataset-root data/cone_detection_last_v4_balanced \
  --split val --conf 0.25 --iou 0.5 --imgsz 960 \
  --out-json ../runs/cone_v4_ft_img960_e30/eval_raw.json

../env/bin/python scripts/compare_eval_reports.py \
  --baseline-json ../runs/v4_baseline/eval_raw.json \
  --candidate-json ../runs/cone_v4_ft_img960_e30/eval_raw.json \
  --out-md ../runs/cone_v4_ft_img960_e30/ab_compare.md \
  --out-json ../runs/cone_v4_ft_img960_e30/ab_compare.json
```

若只提升训练/验证指标，但独立 rosbag 没有改善，不升级部署模型。

## 6. Orin 最终验收

只做两档：

1. `inference_imgsz=640`：频率优先基线。
2. `inference_imgsz=768`：远距召回候选。

其他参数保持 `configs/yolo_detector.yaml` 不变。比较：

- 同一 rosbag 的 BLUE/RED/YELLOW_SMALL 漏检数。
- 每帧输出框数量和明显误检。
- `/yolo/cones` 平均频率。
- pipeline latency p95。

如果 768 的小目标收益不明显或频率不可接受，最终仍使用 640。
