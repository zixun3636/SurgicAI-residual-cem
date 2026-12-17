#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="${REPO_ROOT:-$(cd "$SCRIPT_DIR/.." && pwd)}"
AMBF_DIR="${AMBF_DIR:-$HOME/ambf}"

source /opt/ros/noetic/setup.bash
source "${AMBF_DIR}/build/devel/setup.bash"
export PYTHONPATH="${REPO_ROOT}/TrainingLab/code:${REPO_ROOT}/RL:${AMBF_DIR}/surgical_robotics_challenge/scripts:${PYTHONPATH:-}"
export LD_LIBRARY_PATH="${AMBF_DIR}/build/devel/lib:${AMBF_DIR}/build:${LD_LIBRARY_PATH:-}"

HEADLESS=0
if [ "${1:-}" = "--headless" ]; then
    HEADLESS=1
fi

if ! rostopic list >/dev/null 2>&1; then
    echo "Starting roscore..."
    roscore > /tmp/roscore.log 2>&1 &
    ROSCORE_PID=$!
    trap 'kill "${ROSCORE_PID:-}" 2>/dev/null || true' EXIT
    for _ in $(seq 1 20); do
        if rostopic list >/dev/null 2>&1; then
            break
        fi
        sleep 0.5
    done
fi

AMBF_CMD=(
    "${AMBF_DIR}/bin/lin-x86_64/ambf_simulator"
    --launch_file "${AMBF_DIR}/surgical_robotics_challenge/launch.yaml"
    -l 0,1,3,4,13,14 -p 200 -t 1 --override_max_comm_freq 120
)

if [ "$HEADLESS" -eq 1 ]; then
    echo "Starting AMBF simulator (headless via xvfb-run)..."
    exec xvfb-run -a -s "-screen 0 640x480x24" "${AMBF_CMD[@]}"
else
    echo "Starting AMBF simulator (GUI via DISPLAY=${DISPLAY:-:0})..."
    exec "${AMBF_CMD[@]}"
fi
