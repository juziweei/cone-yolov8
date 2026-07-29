#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORKSPACE="$(cd "$SCRIPT_DIR/.." && pwd)"
BASELINE_PARAMS=""
CANDIDATE_PARAMS=""
BAG_PATH=""
IMAGE_TOPIC=""
BAG_RATE="1.0"
DURATION="45"
START_OFFSET="0"
WARMUP_FRAMES="20"
IOU_THRESH="0.5"
STAMP_TOL_MS="20.0"
MIN_RATE_RATIO="0.95"
MAX_LATENCY_RATIO="1.10"
MAX_RELATIVE_FP_RATE="0.20"
MIN_RELATIVE_RECALL_LIKE="0.90"
OUT_DIR=""
BUILD_BEFORE_RUN="false"
COOLDOWN_SEC="3"
ROS_DOMAIN_ID_VALUE="${ROS_DOMAIN_ID:-77}"

usage() {
  cat <<'USAGE'
Usage:
  bash scripts/run_detector_ab_bag.sh --bag <rosbag_path> [options]

Options:
  --workspace <path>              ROS workspace (default: project root)
  --baseline-params <path>        baseline params yaml (default: <workspace>/configs/yolo_detector.yaml)
  --candidate-params <path>       candidate params yaml (default: <workspace>/configs/yolo_detector_candidate_roi030_blue_red_temporal.yaml)
  --bag <path>                    rosbag path
  --image-topic <topic>           bag play topic (default: read from candidate params, fallback /camera1/image_raw)
  --duration <sec>                sample seconds for each case (default: 45)
  --bag-rate <rate>               rosbag play rate (default: 1.0)
  --start-offset <sec>            start this many seconds into the bag (default: 0)
  --warmup-frames <N>             ignore first N latency frames for steady latency (default: 20)
  --iou <value>                   IoU threshold for output matching (default: 0.5)
  --stamp-tol-ms <ms>             timestamp align tolerance in ms (default: 20.0)
  --min-rate-ratio <value>        candidate hz / baseline hz minimum (default: 0.95)
  --max-latency-ratio <value>     candidate steady avg latency / baseline maximum (default: 1.10)
  --max-relative-fp-rate <value>  output FP rate vs baseline maximum (default: 0.20)
  --min-relative-recall-like <v>  output recall-like vs baseline minimum (default: 0.90)
  --out-dir <path>                output directory (default: <workspace>/runs/detector_ab_<timestamp>)
  --cooldown-sec <sec>            sleep after each case cleanup (default: 3)
  --ros-domain-id <id>            isolated ROS_DOMAIN_ID for this A/B run (default: current ROS_DOMAIN_ID or 77)
  --build                         run colcon build --packages-select cone_detector before A/B
  -h, --help                      show help
USAGE
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --workspace) WORKSPACE="$2"; shift 2 ;;
    --baseline-params) BASELINE_PARAMS="$2"; shift 2 ;;
    --candidate-params) CANDIDATE_PARAMS="$2"; shift 2 ;;
    --bag) BAG_PATH="$2"; shift 2 ;;
    --image-topic) IMAGE_TOPIC="$2"; shift 2 ;;
    --duration) DURATION="$2"; shift 2 ;;
    --bag-rate) BAG_RATE="$2"; shift 2 ;;
    --start-offset) START_OFFSET="$2"; shift 2 ;;
    --warmup-frames) WARMUP_FRAMES="$2"; shift 2 ;;
    --iou) IOU_THRESH="$2"; shift 2 ;;
    --stamp-tol-ms) STAMP_TOL_MS="$2"; shift 2 ;;
    --min-rate-ratio) MIN_RATE_RATIO="$2"; shift 2 ;;
    --max-latency-ratio) MAX_LATENCY_RATIO="$2"; shift 2 ;;
    --max-relative-fp-rate) MAX_RELATIVE_FP_RATE="$2"; shift 2 ;;
    --min-relative-recall-like) MIN_RELATIVE_RECALL_LIKE="$2"; shift 2 ;;
    --out-dir) OUT_DIR="$2"; shift 2 ;;
    --cooldown-sec) COOLDOWN_SEC="$2"; shift 2 ;;
    --ros-domain-id) ROS_DOMAIN_ID_VALUE="$2"; shift 2 ;;
    --build) BUILD_BEFORE_RUN="true"; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown arg: $1" >&2; usage; exit 1 ;;
  esac
done

if [[ -z "$BASELINE_PARAMS" ]]; then
  BASELINE_PARAMS="$WORKSPACE/configs/yolo_detector.yaml"
fi
if [[ -z "$CANDIDATE_PARAMS" ]]; then
  CANDIDATE_PARAMS="$WORKSPACE/configs/yolo_detector_candidate_roi030_blue_red_temporal.yaml"
fi
if [[ -z "$OUT_DIR" ]]; then
  OUT_DIR="$WORKSPACE/runs/detector_ab_$(date +%Y%m%d_%H%M%S)"
fi

[[ -d "$WORKSPACE" ]] || { echo "Workspace not found: $WORKSPACE" >&2; exit 1; }
[[ -f "$BASELINE_PARAMS" ]] || { echo "Baseline params not found: $BASELINE_PARAMS" >&2; exit 1; }
[[ -f "$CANDIDATE_PARAMS" ]] || { echo "Candidate params not found: $CANDIDATE_PARAMS" >&2; exit 1; }
[[ -n "$BAG_PATH" ]] || { echo "Missing required --bag <path>" >&2; usage; exit 1; }
[[ -d "$BAG_PATH" ]] || { echo "Bag not found: $BAG_PATH" >&2; exit 1; }

resolve_topic() {
  local params_file="$1"
  awk '
    /^[[:space:]]*#/ {next}
    $1=="image_topic:" {print $2; exit}
  ' "$params_file"
}

if [[ -z "$IMAGE_TOPIC" ]]; then
  IMAGE_TOPIC="$(resolve_topic "$CANDIDATE_PARAMS")"
fi
if [[ -z "$IMAGE_TOPIC" ]]; then
  IMAGE_TOPIC="/camera1/image_raw"
fi

mkdir -p "$OUT_DIR/baseline" "$OUT_DIR/candidate"

echo "[info] output directory: $OUT_DIR"
echo "[info] bag: $BAG_PATH"
echo "[info] image topic: $IMAGE_TOPIC"
echo "[info] start offset: $START_OFFSET"
echo "[info] ROS_DOMAIN_ID: $ROS_DOMAIN_ID_VALUE"

set +u
source /opt/ros/humble/setup.bash
if [[ "$BUILD_BEFORE_RUN" == "true" ]]; then
  echo "[info] build cone_detector"
  (cd "$WORKSPACE" && colcon build --packages-select cone_detector) > "$OUT_DIR/build.log" 2>&1
fi
source "$WORKSPACE/install/setup.bash"
set -u
export ROS_DOMAIN_ID="$ROS_DOMAIN_ID_VALUE"

prepare_params() {
  local src="$1"
  local dst="$2"
  cp "$src" "$dst"
  sed -i "s#^[[:space:]]*image_topic:.*#    image_topic: $IMAGE_TOPIC#" "$dst"
  if grep -q "^[[:space:]]*image_queue_depth:" "$dst"; then
    sed -i "s#^[[:space:]]*image_queue_depth:.*#    image_queue_depth: 1#" "$dst"
  else
    sed -i "/^[[:space:]]*image_topic:/a\\    image_queue_depth: 1" "$dst"
  fi
  sed -i "s#^[[:space:]]*use_compressed:.*#    use_compressed: false#" "$dst"
  sed -i "s#^[[:space:]]*latency_log_interval:.*#    latency_log_interval: 1#" "$dst"
  sed -i "s#^[[:space:]]*publish_debug_image:.*#    publish_debug_image: false#" "$dst"
  sed -i "s#^[[:space:]]*enable_hsv_check:.*#    enable_hsv_check: false#" "$dst"
  sed -i "s#^[[:space:]]*hsv_override_label:.*#    hsv_override_label: false#" "$dst"
  sed -i "s#^[[:space:]]*hsv_override_cone_color:.*#    hsv_override_cone_color: false#" "$dst"
}

run_case() {
  local case_name="$1"
  local src_params="$2"
  local case_dir="$OUT_DIR/$case_name"
  local params_file="$case_dir/params.yaml"
  local roslog_dir="$case_dir/roslog"
  local detector_pid=""
  local bag_pid=""
  local echo_pid=""
  local hz_pid=""

  echo "[info][$case_name] prepare params"
  prepare_params "$src_params" "$params_file"
  mkdir -p "$roslog_dir"
  export ROS_LOG_DIR="$roslog_dir"

  cleanup_case() {
    set +e
    for pid in "$echo_pid" "$hz_pid" "$bag_pid" "$detector_pid"; do
      if [[ -n "$pid" ]]; then
        kill -TERM "-$pid" 2>/dev/null || kill -TERM "$pid" 2>/dev/null || true
      fi
    done
    sleep 0.5
    for pid in "$echo_pid" "$hz_pid" "$bag_pid" "$detector_pid"; do
      if [[ -n "$pid" ]]; then
        kill -KILL "-$pid" 2>/dev/null || kill -KILL "$pid" 2>/dev/null || true
        wait "$pid" 2>/dev/null || true
      fi
    done
    set -e
  }
  trap cleanup_case RETURN

  echo "[info][$case_name] start detector"
  setsid ros2 run cone_detector yolo_detector --ros-args --params-file "$params_file" \
    > "$case_dir/detector.log" 2>&1 &
  detector_pid=$!
  sleep 3
  if ! kill -0 "$detector_pid" 2>/dev/null; then
    echo "[error][$case_name] detector failed, see $case_dir/detector.log" >&2
    return 1
  fi

  echo "[info][$case_name] start bag play"
  setsid ros2 bag play "$BAG_PATH" --clock --topics "$IMAGE_TOPIC" -r "$BAG_RATE" --start-offset "$START_OFFSET" \
    > "$case_dir/bag.log" 2>&1 &
  bag_pid=$!

  timeout 15s bash -lc '
    until ros2 topic info --no-daemon /yolo/cones 2>/dev/null | grep -q "Type: cone_interfaces/msg/ConeArray"; do
      sleep 0.2
    done
  ' > "$case_dir/topic_ready.log" 2>&1 || true

  echo "[info][$case_name] capture /yolo/cones for ${DURATION}s"
  setsid timeout "${DURATION}s" ros2 topic echo --no-daemon /yolo/cones cone_interfaces/msg/ConeArray \
    > "$case_dir/cones_echo.log" 2>&1 &
  echo_pid=$!

  setsid timeout "${DURATION}s" ros2 topic hz /yolo/cones \
    > "$case_dir/hz.log" 2>&1 &
  hz_pid=$!

  wait "$echo_pid" 2>/dev/null || true
  wait "$hz_pid" 2>/dev/null || true
  echo "[info][$case_name] completed"
}

run_case baseline "$BASELINE_PARAMS"
sleep "$COOLDOWN_SEC"
run_case candidate "$CANDIDATE_PARAMS"
sleep "$COOLDOWN_SEC"

cat > "$OUT_DIR/metadata.json" <<EOF
{
  "workspace": "$WORKSPACE",
  "baseline_params": "$BASELINE_PARAMS",
  "candidate_params": "$CANDIDATE_PARAMS",
  "bag_path": "$BAG_PATH",
  "image_topic": "$IMAGE_TOPIC",
  "duration_sec": $DURATION,
  "bag_rate": $BAG_RATE,
  "start_offset_sec": $START_OFFSET,
  "warmup_frames": $WARMUP_FRAMES,
  "ros_domain_id": "$ROS_DOMAIN_ID_VALUE"
}
EOF

echo "[info] compare baseline vs candidate"
python3 "$WORKSPACE/scripts/compare_detector_ab_metrics.py" \
  --baseline-cones-log "$OUT_DIR/baseline/cones_echo.log" \
  --candidate-cones-log "$OUT_DIR/candidate/cones_echo.log" \
  --baseline-detector-log "$OUT_DIR/baseline/detector.log" \
  --candidate-detector-log "$OUT_DIR/candidate/detector.log" \
  --baseline-hz-log "$OUT_DIR/baseline/hz.log" \
  --candidate-hz-log "$OUT_DIR/candidate/hz.log" \
  --warmup-frames "$WARMUP_FRAMES" \
  --iou-thresh "$IOU_THRESH" \
  --stamp-tol-ms "$STAMP_TOL_MS" \
  --min-rate-ratio "$MIN_RATE_RATIO" \
  --max-latency-ratio "$MAX_LATENCY_RATIO" \
  --max-relative-fp-rate "$MAX_RELATIVE_FP_RATE" \
  --min-relative-recall-like "$MIN_RELATIVE_RECALL_LIKE" \
  --out-json "$OUT_DIR/compare_report.json" \
  --out-md "$OUT_DIR/compare_report.md" \
  > "$OUT_DIR/compare_stdout.log"

cat "$OUT_DIR/compare_report.md"
echo "[done] logs: $OUT_DIR"
