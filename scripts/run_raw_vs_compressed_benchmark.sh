#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORKSPACE="$(cd "$SCRIPT_DIR/.." && pwd)"
BASE_PARAMS=""
BAG_PATH=""
RAW_TOPIC="/camera1/image_raw"
COMPRESSED_TOPIC="/camera1/image_compressed"
DURATION="45"
BAG_RATE="1.0"
WARMUP_FRAMES="20"
IOU_THRESH="0.5"
STAMP_TOL_MS="20.0"
WITH_RVIZ="true"
DISPLAY_ID="${DISPLAY:-:0}"
XAUTH_FILE="${XAUTHORITY:-}"
RVIZ_CONFIG=""
OUT_DIR=""

usage() {
  cat <<'USAGE'
Usage:
  bash scripts/run_raw_vs_compressed_benchmark.sh [options]

Options:
  --workspace <path>          ROS workspace (default: project root)
  --params-file <path>        Base detector params yaml (default: <workspace>/configs/yolo_detector.yaml)
  --bag <path>                rosbag path containing both raw/compressed topics
  --raw-topic <topic>         raw image topic (default: /camera1/image_raw)
  --compressed-topic <topic>  compressed image topic (default: /camera1/image_compressed)
  --duration <sec>            sample seconds for each mode (default: 45)
  --bag-rate <rate>           rosbag play rate (default: 1.0)
  --warmup-frames <N>         ignore first N latency frames for steady max (default: 20)
  --iou <value>               IoU threshold for box matching (default: 0.5)
  --stamp-tol-ms <ms>         timestamp align tolerance in ms (default: 20.0)
  --display <id>              display id for rviz2 (default: $DISPLAY)
  --xauth <path>              Xauthority path for rviz2 (default: $XAUTHORITY)
  --rviz-config <path>        rviz config file (default: <workspace>/rviz/yolo_debug_image.rviz)
  --no-rviz                   disable rviz2 during benchmark
  --out-dir <path>            output directory (default: <workspace>/runs/raw_vs_compressed_<timestamp>)
  -h, --help                  show help
USAGE
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --workspace) WORKSPACE="$2"; shift 2 ;;
    --params-file) BASE_PARAMS="$2"; shift 2 ;;
    --bag) BAG_PATH="$2"; shift 2 ;;
    --raw-topic) RAW_TOPIC="$2"; shift 2 ;;
    --compressed-topic) COMPRESSED_TOPIC="$2"; shift 2 ;;
    --duration) DURATION="$2"; shift 2 ;;
    --bag-rate) BAG_RATE="$2"; shift 2 ;;
    --warmup-frames) WARMUP_FRAMES="$2"; shift 2 ;;
    --iou) IOU_THRESH="$2"; shift 2 ;;
    --stamp-tol-ms) STAMP_TOL_MS="$2"; shift 2 ;;
    --display) DISPLAY_ID="$2"; shift 2 ;;
    --xauth) XAUTH_FILE="$2"; shift 2 ;;
    --rviz-config) RVIZ_CONFIG="$2"; shift 2 ;;
    --no-rviz) WITH_RVIZ="false"; shift ;;
    --out-dir) OUT_DIR="$2"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown arg: $1" >&2; usage; exit 1 ;;
  esac
done

if [[ -z "$BASE_PARAMS" ]]; then
  BASE_PARAMS="$WORKSPACE/configs/yolo_detector.yaml"
fi
if [[ -z "$RVIZ_CONFIG" ]]; then
  RVIZ_CONFIG="$WORKSPACE/rviz/yolo_debug_image.rviz"
fi
if [[ -z "$OUT_DIR" ]]; then
  OUT_DIR="$WORKSPACE/runs/raw_vs_compressed_$(date +%Y%m%d_%H%M%S)"
fi

[[ -n "$BAG_PATH" ]] || { echo "Missing required --bag <path>" >&2; exit 1; }
[[ -d "$WORKSPACE" ]] || { echo "Workspace not found: $WORKSPACE" >&2; exit 1; }
[[ -f "$BASE_PARAMS" ]] || { echo "Params file not found: $BASE_PARAMS" >&2; exit 1; }
[[ -d "$BAG_PATH" ]] || { echo "Bag not found: $BAG_PATH" >&2; exit 1; }
[[ -f "$RVIZ_CONFIG" ]] || { echo "RViz config not found: $RVIZ_CONFIG" >&2; exit 1; }

mkdir -p "$OUT_DIR/raw" "$OUT_DIR/compressed"

echo "[info] output directory: $OUT_DIR"

set +u
source /opt/ros/humble/setup.bash
source "$WORKSPACE/install/setup.bash"
set -u

run_mode() {
  local mode="$1"
  local image_topic="$2"
  local use_compressed="$3"
  local mode_dir="$OUT_DIR/$mode"
  local params_file="$mode_dir/params.yaml"
  local roslog_dir="$mode_dir/roslog"

  echo "[info][$mode] prepare params"
  cp "$BASE_PARAMS" "$params_file"
  mkdir -p "$roslog_dir"
  export ROS_LOG_DIR="$roslog_dir"

  sed -i "s#^[[:space:]]*image_topic:.*#    image_topic: $image_topic#" "$params_file"
  sed -i "s#^[[:space:]]*use_compressed:.*#    use_compressed: $use_compressed#" "$params_file"
  sed -i "s#^[[:space:]]*latency_log_interval:.*#    latency_log_interval: 1#" "$params_file"

  if [[ "$WITH_RVIZ" == "true" ]]; then
    sed -i "s#^[[:space:]]*publish_debug_image:.*#    publish_debug_image: true#" "$params_file"
    sed -i "s#^[[:space:]]*debug_image_every_n:.*#    debug_image_every_n: 1#" "$params_file"
  else
    sed -i "s#^[[:space:]]*publish_debug_image:.*#    publish_debug_image: false#" "$params_file"
  fi

  local detector_pid=""
  local bag_pid=""
  local rviz_pid=""

  cleanup_mode() {
    set +e
    if [[ -n "$bag_pid" ]]; then kill "$bag_pid" 2>/dev/null || true; wait "$bag_pid" 2>/dev/null || true; fi
    if [[ -n "$detector_pid" ]]; then kill "$detector_pid" 2>/dev/null || true; wait "$detector_pid" 2>/dev/null || true; fi
    if [[ -n "$rviz_pid" ]]; then kill "$rviz_pid" 2>/dev/null || true; wait "$rviz_pid" 2>/dev/null || true; fi
    set -e
  }
  trap cleanup_mode RETURN

  echo "[info][$mode] start detector"
  ros2 run cone_detector yolo_detector --ros-args --params-file "$params_file" \
    > "$mode_dir/detector.log" 2>&1 &
  detector_pid=$!

  sleep 3
  if ! kill -0 "$detector_pid" 2>/dev/null; then
    echo "[error][$mode] detector failed, see $mode_dir/detector.log" >&2
    return 1
  fi

  echo "[info][$mode] start bag play on topic $image_topic"
  ros2 bag play "$BAG_PATH" --clock --topics "$image_topic" -r "$BAG_RATE" \
    > "$mode_dir/bag.log" 2>&1 &
  bag_pid=$!

  timeout 15s bash -lc '
    until env ROS2CLI_NO_DAEMON=1 ros2 topic info /yolo/cones 2>/dev/null | grep -q "Type: cone_interfaces/msg/ConeArray"; do
      sleep 0.2
    done
  ' > "$mode_dir/topic_ready.log" 2>&1 || true

  if [[ "$WITH_RVIZ" == "true" ]]; then
    echo "[info][$mode] launch rviz2"
    export DISPLAY="$DISPLAY_ID"
    if [[ -n "$XAUTH_FILE" ]]; then
      export XAUTHORITY="$XAUTH_FILE"
    fi
    export XDG_RUNTIME_DIR="${XDG_RUNTIME_DIR:-/run/user/$(id -u)}"
    rviz2 -d "$RVIZ_CONFIG" > "$mode_dir/rviz.log" 2>&1 &
    rviz_pid=$!
  fi

  echo "[info][$mode] capture /yolo/cones for ${DURATION}s"
  timeout "${DURATION}s" env ROS2CLI_NO_DAEMON=1 ros2 topic echo /yolo/cones cone_interfaces/msg/ConeArray \
    > "$mode_dir/cones_echo.log" 2>&1 &
  local echo_pid=$!

  timeout "${DURATION}s" env ROS2CLI_NO_DAEMON=1 ros2 topic hz /yolo/cones \
    > "$mode_dir/hz.log" 2>&1 &
  local hz_pid=$!

  wait "$echo_pid" 2>/dev/null || true
  wait "$hz_pid" 2>/dev/null || true

  echo "[info][$mode] completed"
}

run_mode raw "$RAW_TOPIC" false
run_mode compressed "$COMPRESSED_TOPIC" true

REPORT_JSON="$OUT_DIR/compare_report.json"
SUMMARY_TXT="$OUT_DIR/summary.txt"

echo "[info] compare raw vs compressed"
python3 "$WORKSPACE/scripts/compare_raw_compressed_metrics.py" \
  --raw-cones-log "$OUT_DIR/raw/cones_echo.log" \
  --compressed-cones-log "$OUT_DIR/compressed/cones_echo.log" \
  --raw-detector-log "$OUT_DIR/raw/detector.log" \
  --compressed-detector-log "$OUT_DIR/compressed/detector.log" \
  --raw-hz-log "$OUT_DIR/raw/hz.log" \
  --compressed-hz-log "$OUT_DIR/compressed/hz.log" \
  --warmup-frames "$WARMUP_FRAMES" \
  --iou-thresh "$IOU_THRESH" \
  --stamp-tol-ms "$STAMP_TOL_MS" \
  --out-json "$REPORT_JSON" \
  > "$OUT_DIR/compare_report.pretty.json"

python3 - "$REPORT_JSON" <<'PY' | tee "$SUMMARY_TXT"
import json
import sys
from pathlib import Path

p = Path(sys.argv[1])
d = json.loads(p.read_text(encoding='utf-8'))

raw = d['raw']
cmp = d['compressed']
rel = d['relative_error_compressed_vs_raw']

def f(v):
    return 'N/A' if v is None else f"{v:.2f}"

def pct(v):
    return f"{(100.0*v):.2f}%"

print('=== Raw vs Compressed Benchmark Summary ===')
print(f"report_json: {p}")
print(f"raw_topic_hz: {f(raw['topic_hz'])}")
print(f"compressed_topic_hz: {f(cmp['topic_hz'])}")
print('')
print('Latency (ms): steady-state excludes startup warmup frames')
print(f"raw_avg_steady: {f(raw['latency']['avg_ms_steady'])}")
print(f"raw_min_steady: {f(raw['latency']['min_ms_steady'])}")
print(f"raw_max_steady: {f(raw['latency']['max_ms_steady'])}")
print(f"compressed_avg_steady: {f(cmp['latency']['avg_ms_steady'])}")
print(f"compressed_min_steady: {f(cmp['latency']['min_ms_steady'])}")
print(f"compressed_max_steady: {f(cmp['latency']['max_ms_steady'])}")
print('')
print('Relative error (compressed vs raw baseline):')
print(f"aligned_frames: {rel['aligned_frames']}")
print(f"false_positive_rate: {pct(rel['false_positive_rate'])}")
print(f"miss_rate: {pct(rel['miss_rate'])}")
print(f"precision_like: {pct(rel['precision_like'])}")
print(f"recall_like: {pct(rel['recall_like'])}")
print('')
print('Notes: false_positive_rate/miss_rate are relative metrics using raw output as baseline.')
PY

echo "[done] summary: $SUMMARY_TXT"
echo "[done] raw logs: $OUT_DIR/raw"
echo "[done] compressed logs: $OUT_DIR/compressed"
