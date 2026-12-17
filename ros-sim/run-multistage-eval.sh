#!/usr/bin/env bash
set -euo pipefail

# Starts roscore + AMBF (headless by default, or GUI with --gui), waits until
# AMBF topics are ready, then runs TrainingLab/eval_multistage_cascade.py.
#
# Runs inside the ROS Noetic Docker container by default, or directly on native
# Ubuntu 20.04 + ROS Noetic when --no-docker is passed (or when already inside
# a ROS Noetic shell).

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
AMBF_DIR="${AMBF_DIR:-$HOME/ambf}"
IMAGE="${ROS_SIM_IMAGE:-surgicai-ros-noetic:latest}"

GUI=0
NO_DOCKER=0
ARGS=()
for arg in "$@"; do
    if [ "$arg" = "--gui" ]; then
        GUI=1
    elif [ "$arg" = "--no-docker" ]; then
        NO_DOCKER=1
    else
        ARGS+=("$arg")
    fi
done

INNER_SCRIPT=$(cat << 'EOF'
set -euo pipefail
GUI_MODE="$1"
REPO_ROOT="$2"
AMBF_DIR="$3"
shift 3

source /opt/ros/noetic/setup.bash
source "${AMBF_DIR}/build/devel/setup.bash"
export AMBF_DIR="${AMBF_DIR}"
export PYTHONPATH="${REPO_ROOT}/TrainingLab/code:${REPO_ROOT}/RL:${AMBF_DIR}/surgical_robotics_challenge/scripts:${PYTHONPATH:-}"
export LD_LIBRARY_PATH="${AMBF_DIR}/build/devel/lib:${AMBF_DIR}/build:${LD_LIBRARY_PATH:-}"

roscore > /tmp/multistage_roscore.log 2>&1 &
ROSCORE_PID=$!
cleanup() {
    kill "${AMBF_PID:-}" 2>/dev/null || true
    kill "${ROSCORE_PID:-}" 2>/dev/null || true
}
trap cleanup EXIT

for _ in $(seq 1 20); do
    if rostopic list >/dev/null 2>&1; then
        break
    fi
    sleep 0.5
done

AMBF_CMD=(
    "${AMBF_DIR}/bin/lin-x86_64/ambf_simulator"
    --launch_file "${AMBF_DIR}/surgical_robotics_challenge/launch.yaml"
    -l 0,1,3,4,13,14 -p 200 -t 1 --override_max_comm_freq 120
)

if [ "$GUI_MODE" = "1" ]; then
    "${AMBF_CMD[@]}" > /tmp/multistage_ambf.log 2>&1 &
else
    xvfb-run -a -s "-screen 0 640x480x24" "${AMBF_CMD[@]}" > /tmp/multistage_ambf.log 2>&1 &
fi
AMBF_PID=$!

for _ in $(seq 1 40); do
    if ! kill -0 "$AMBF_PID" 2>/dev/null; then
        echo "ERROR: ambf_simulator exited early. Log:" >&2
        tail -n 50 /tmp/multistage_ambf.log >&2
        exit 1
    fi
    if rostopic list 2>/dev/null | grep -q "/ambf/env/psm2/baselink/State"; then
        break
    fi
    sleep 0.5
done

exec python3 "${REPO_ROOT}/TrainingLab/eval_multistage_cascade.py" "$@"
EOF
)

if [ "$NO_DOCKER" = "1" ] || [ -f /opt/ros/noetic/setup.bash ]; then
    exec bash -c "$INNER_SCRIPT" _ "$GUI" "$REPO_ROOT" "$AMBF_DIR" "${ARGS[@]}"
fi

DOCKER_ARGS=(
    --rm
    --network host
    -v "${REPO_ROOT}:${REPO_ROOT}"
    -v "${AMBF_DIR}:${AMBF_DIR}"
    -w "${REPO_ROOT}"
    -e "AMBF_DIR=${AMBF_DIR}"
    -e "DISPLAY=${DISPLAY:-:0}"
    -e "QT_X11_NO_MITSHM=1"
)
if [ -d /tmp/.X11-unix ]; then
    DOCKER_ARGS+=(-v /tmp/.X11-unix:/tmp/.X11-unix)
fi
if [ -d /mnt/wslg ]; then
    DOCKER_ARGS+=(-v /mnt/wslg:/mnt/wslg)
    [ -n "${WAYLAND_DISPLAY:-}" ] && DOCKER_ARGS+=(-e "WAYLAND_DISPLAY=${WAYLAND_DISPLAY}")
    [ -n "${XDG_RUNTIME_DIR:-}" ] && DOCKER_ARGS+=(-e "XDG_RUNTIME_DIR=${XDG_RUNTIME_DIR}")
fi

exec docker run -i "${DOCKER_ARGS[@]}" "$IMAGE" bash -c "$INNER_SCRIPT" _ "$GUI" "$REPO_ROOT" "$AMBF_DIR" "${ARGS[@]}"
