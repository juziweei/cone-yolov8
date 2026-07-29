#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORKSPACE="$(cd "$SCRIPT_DIR/.." && pwd)"
PARAMS_FILE=""
BAG_PATH=""
IMAGE_TOPIC=""
DISPLAY_ID=":1"
XAUTH_FILE="${XAUTHORITY:-}"
LOG_DIR=""
BAG_LOOP="true"

usage() {
  cat <<'USAGE'
Usage:
  bash scripts/orin_rviz_demo.sh [options]

Options:
  --workspace <path>     ROS workspace (default: project root)
  --params-file <path>   detector params (default: <workspace>/configs/yolo_detector.yaml)
  --bag <path>           rosbag path (required)
  --image-topic <topic>  bag topic (default: read from params file)
  --display <id>         X display id (default: :1)
  --xauth <path>         Xauthority file (default: current XAUTHORITY)
  --log-dir <path>       custom log directory
  --no-loop              disable rosbag loop play
  -h, --help             show help
USAGE
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --workspace) WORKSPACE="$2"; shift 2 ;;
    --params-file) PARAMS_FILE="$2"; shift 2 ;;
    --bag) BAG_PATH="$2"; shift 2 ;;
    --image-topic) IMAGE_TOPIC="$2"; shift 2 ;;
    --display) DISPLAY_ID="$2"; shift 2 ;;
    --xauth) XAUTH_FILE="$2"; shift 2 ;;
    --log-dir) LOG_DIR="$2"; shift 2 ;;
    --no-loop) BAG_LOOP="false"; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown arg: $1" >&2; usage; exit 1 ;;
  esac
done

if [[ -z "$PARAMS_FILE" ]]; then
  PARAMS_FILE="$WORKSPACE/configs/yolo_detector.yaml"
fi
[[ -n "$BAG_PATH" ]] || { echo "Missing required --bag <path>" >&2; exit 1; }
[[ -d "$WORKSPACE" ]] || { echo "Workspace not found: $WORKSPACE" >&2; exit 1; }
[[ -f "$PARAMS_FILE" ]] || { echo "Params file not found: $PARAMS_FILE" >&2; exit 1; }
[[ -d "$BAG_PATH" ]] || { echo "Bag not found: $BAG_PATH" >&2; exit 1; }

if [[ -z "$IMAGE_TOPIC" ]]; then
  IMAGE_TOPIC="$(
    awk '
      /^[[:space:]]*#/ {next}
      $1=="image_topic:" {print $2; exit}
    ' "$PARAMS_FILE"
  )"
fi
[[ -n "$IMAGE_TOPIC" ]] || { echo "Failed to resolve image_topic" >&2; exit 1; }

if [[ -z "$LOG_DIR" ]]; then
  LOG_DIR="$WORKSPACE/runs/rviz_demo_$(date +%Y%m%d_%H%M%S)"
fi
mkdir -p "$LOG_DIR"

DETECTOR_PID=""
BAG_PID=""

cleanup() {
  set +e
  [[ -n "$BAG_PID" ]] && kill "$BAG_PID" 2>/dev/null || true
  [[ -n "$DETECTOR_PID" ]] && kill "$DETECTOR_PID" 2>/dev/null || true
}
trap cleanup EXIT INT TERM

set +u
source /opt/ros/humble/setup.bash
source "$WORKSPACE/install/setup.bash"
set -u

echo "[1/3] Start detector..."
ros2 run cone_detector yolo_detector --ros-args --params-file "$PARAMS_FILE" \
  > "$LOG_DIR/detector.log" 2>&1 &
DETECTOR_PID=$!
sleep 3
kill -0 "$DETECTOR_PID" 2>/dev/null || { echo "Detector failed: $LOG_DIR/detector.log" >&2; exit 1; }

echo "[2/3] Start rosbag play..."
PLAY_ARGS=(ros2 bag play "$BAG_PATH" --clock --topics "$IMAGE_TOPIC")
if [[ "$BAG_LOOP" == "true" ]]; then
  PLAY_ARGS+=(--loop)
fi
"${PLAY_ARGS[@]}" \
  > "$LOG_DIR/bag.log" 2>&1 &
BAG_PID=$!

echo "[3/3] Launch RViz..."
export DISPLAY="$DISPLAY_ID"
if [[ -n "$XAUTH_FILE" ]]; then
  export XAUTHORITY="$XAUTH_FILE"
fi
export XDG_RUNTIME_DIR="${XDG_RUNTIME_DIR:-/run/user/$(id -u)}"
rviz2 -d "$WORKSPACE/rviz/yolo_debug_image.rviz" > "$LOG_DIR/rviz.log" 2>&1

echo "RViz exited. Logs: $LOG_DIR"
