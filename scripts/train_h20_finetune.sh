#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORKSPACE="$(cd "$SCRIPT_DIR/.." && pwd)"
SERVER_ROOT="${DRIVERLESS_SERVER_ROOT:-$(dirname "$WORKSPACE")}"
PYTHON_BIN="${YOLO_PYTHON:-$SERVER_ROOT/env/bin/python}"
MODEL_PATH="${MODEL_PATH:-$SERVER_ROOT/models/best.pt}"
DATA_YAML="${DATA_YAML:-$WORKSPACE/data/cone_detection_last_v4_balanced/cone.yaml}"
RUN_NAME="${RUN_NAME:-cone_v4_ft_img960_e30}"
GPU_ID=""

usage() {
  echo "Usage: $0 --gpu <id> [--model <best.pt>] [--run-name <name>]"
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --gpu) GPU_ID="$2"; shift 2 ;;
    --model) MODEL_PATH="$2"; shift 2 ;;
    --run-name) RUN_NAME="$2"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown argument: $1" >&2; usage >&2; exit 2 ;;
  esac
done

[[ -n "$GPU_ID" ]] || { echo "--gpu is required" >&2; exit 2; }
[[ -x "$PYTHON_BIN" ]] || { echo "Python not found: $PYTHON_BIN" >&2; exit 1; }
[[ -f "$MODEL_PATH" ]] || { echo "Checkpoint not found: $MODEL_PATH" >&2; exit 1; }
[[ -f "$DATA_YAML" ]] || { echo "Dataset YAML not found: $DATA_YAML" >&2; exit 1; }

used_mb="$(nvidia-smi -i "$GPU_ID" --query-gpu=memory.used --format=csv,noheader,nounits | tr -d '[:space:]')"
[[ "$used_mb" =~ ^[0-9]+$ ]] || { echo "Cannot read GPU $GPU_ID memory usage" >&2; exit 1; }
if (( used_mb > 1024 )) && [[ "${ALLOW_BUSY_GPU:-0}" != "1" ]]; then
  echo "GPU $GPU_ID already uses ${used_mb} MiB; refusing to interfere with another task." >&2
  exit 1
fi

export CUDA_VISIBLE_DEVICES="$GPU_ID"
export YOLO_CONFIG_DIR="$SERVER_ROOT/.ultralytics"
export PYTHONUNBUFFERED=1

mkdir -p "$SERVER_ROOT/runs" "$SERVER_ROOT/logs" "$YOLO_CONFIG_DIR"
cd "$WORKSPACE"

echo "workspace=$WORKSPACE"
echo "model=$MODEL_PATH"
echo "data=$DATA_YAML"
echo "physical_gpu=$GPU_ID used_mb=$used_mb"
echo "run=$SERVER_ROOT/runs/$RUN_NAME"

exec "$PYTHON_BIN" scripts/train_yolov8n.py \
  --data "$DATA_YAML" \
  --model "$MODEL_PATH" \
  --project "$SERVER_ROOT/runs" \
  --run-name "$RUN_NAME" \
  --device 0 \
  --epochs 30 \
  --imgsz 960 \
  --batch 16 \
  --workers 8 \
  --optimizer AdamW \
  --lr0 0.0008 \
  --lrf 0.01 \
  --weight-decay 0.0005 \
  --patience 15 \
  --mosaic 0.30 \
  --close-mosaic 10 \
  --mixup 0.0 \
  --flipud 0.0 \
  --fliplr 0.5 \
  --degrees 3.0 \
  --translate 0.05 \
  --scale 0.10 \
  --hsv-h 0.005 \
  --hsv-s 0.30 \
  --hsv-v 0.25 \
  --seed 42 \
  --cache ram
