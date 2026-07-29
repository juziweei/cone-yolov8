#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORKSPACE="$(cd "$SCRIPT_DIR/.." && pwd)"
BAG_PATH=""
MODEL_PATH=""
DURATION="20"
BAG_RATE="1.0"
IMAGE_TOPIC=""
LOG_ROOT=""

usage() {
  cat <<'USAGE'
Usage:
  bash scripts/run_blue_ab_eval.sh --bag <rosbag_path> --model <model.pt> [options]

Required:
  --bag <path>            rosbag path
  --model <path>          detector model path

Options:
  --workspace <path>      workspace path (default: project root)
  --duration <sec>        hz sampling seconds (default: 20)
  --bag-rate <float>      bag play rate (default: 1.0)
  --image-topic <topic>   override image topic (default: from params)
  --log-root <path>       output root (default: runs/blue_ab_<timestamp>)
  -h, --help              show help
USAGE
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --bag) BAG_PATH="$2"; shift 2 ;;
    --model) MODEL_PATH="$2"; shift 2 ;;
    --workspace) WORKSPACE="$2"; shift 2 ;;
    --duration) DURATION="$2"; shift 2 ;;
    --bag-rate) BAG_RATE="$2"; shift 2 ;;
    --image-topic) IMAGE_TOPIC="$2"; shift 2 ;;
    --log-root) LOG_ROOT="$2"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown arg: $1" >&2; usage; exit 1 ;;
  esac
done

if [[ -z "$BAG_PATH" || -z "$MODEL_PATH" ]]; then
  echo "Both --bag and --model are required." >&2
  usage
  exit 1
fi

if [[ ! -d "$WORKSPACE" ]]; then
  echo "Workspace not found: $WORKSPACE" >&2
  exit 1
fi
if [[ ! -d "$BAG_PATH" ]]; then
  echo "Bag path not found: $BAG_PATH" >&2
  exit 1
fi
if [[ ! -f "$MODEL_PATH" ]]; then
  echo "Model path not found: $MODEL_PATH" >&2
  exit 1
fi

if [[ -z "$LOG_ROOT" ]]; then
  LOG_ROOT="$WORKSPACE/runs/blue_ab_$(date +%Y%m%d_%H%M%S)"
fi
mkdir -p "$LOG_ROOT"

BASE="$WORKSPACE/configs/yolo_detector.yaml"
NO_HSV="$WORKSPACE/configs/yolo_detector_ab_no_hsv.yaml"
RELAXED="$WORKSPACE/configs/yolo_detector_ab_hsv_relaxed.yaml"

if [[ ! -f "$BASE" || ! -f "$NO_HSV" || ! -f "$RELAXED" ]]; then
  echo "Missing one or more params templates under $WORKSPACE/configs" >&2
  exit 1
fi

prepare_params() {
  local src="$1"
  local dst="$2"
  sed -E "s#^([[:space:]]*model_path:).*#\\1 $MODEL_PATH#g" "$src" > "$dst"
}

run_case() {
  local case_name="$1"
  local params_template="$2"
  local params_file="$LOG_ROOT/${case_name}.yaml"
  local case_log_dir="$LOG_ROOT/${case_name}"

  prepare_params "$params_template" "$params_file"

  local extra_args=()
  if [[ -n "$IMAGE_TOPIC" ]]; then
    extra_args+=(--image-topic "$IMAGE_TOPIC")
  fi

  set +e
  bash "$WORKSPACE/scripts/orin_validate.sh" \
    --workspace "$WORKSPACE" \
    --params-file "$params_file" \
    --bag "$BAG_PATH" \
    --bag-rate "$BAG_RATE" \
    --duration "$DURATION" \
    --check-debug \
    --log-dir "$case_log_dir" \
    "${extra_args[@]}"
  local rc=$?
  set -e

  local result="missing"
  local hz="0"
  local debug_hz="N/A"
  local summary="$case_log_dir/summary.txt"
  if [[ -f "$summary" ]]; then
    result="$(awk -F': ' '/^result:/{print $2}' "$summary" | tail -n1)"
    hz="$(awk -F': ' '/^cones_avg_hz:/{print $2}' "$summary" | tail -n1)"
    debug_hz="$(awk -F': ' '/^debug_avg_hz:/{print $2}' "$summary" | tail -n1)"
    if [[ -z "$debug_hz" ]]; then
      debug_hz="N/A"
    fi
  fi

  echo "$case_name,$rc,$result,$hz,$debug_hz" >> "$LOG_ROOT/table.csv"
}

echo "case,exit_code,result,cones_avg_hz,debug_avg_hz" > "$LOG_ROOT/table.csv"
run_case baseline "$BASE"
run_case no_hsv "$NO_HSV"
run_case hsv_relaxed "$RELAXED"

echo
echo "=== BLUE A/B Summary ==="
cat "$LOG_ROOT/table.csv"
echo "Logs: $LOG_ROOT"
