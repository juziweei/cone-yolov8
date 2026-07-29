#!/usr/bin/env bash
set -eo pipefail

if [ -f /opt/ros/humble/setup.bash ]; then
  # shellcheck disable=SC1091
  source /opt/ros/humble/setup.bash
fi

if [ -f /workspace/install/setup.bash ]; then
  # shellcheck disable=SC1091
  source /workspace/install/setup.bash
fi

exec "$@"
