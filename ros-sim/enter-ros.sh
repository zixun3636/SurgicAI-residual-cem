#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
AMBF_DIR="${AMBF_DIR:-$HOME/ambf}"
IMAGE="${ROS_SIM_IMAGE:-surgicai-ros-noetic:latest}"

DOCKER_ARGS=(
    --rm
    --network host
    -v "${REPO_ROOT}:${REPO_ROOT}"
    -v "${AMBF_DIR}:${AMBF_DIR}"
    -w "${REPO_ROOT}"
    -e "AMBF_DIR=${AMBF_DIR}"
    -e "REPO_ROOT=${REPO_ROOT}"
    -e "DISPLAY=${DISPLAY:-:0}"
    -e "QT_X11_NO_MITSHM=1"
)

if [ -d /tmp/.X11-unix ]; then
    DOCKER_ARGS+=(-v /tmp/.X11-unix:/tmp/.X11-unix)
fi
if [ -d /mnt/wslg ]; then
    DOCKER_ARGS+=(-v /mnt/wslg:/mnt/wslg)
    if [ -n "${WAYLAND_DISPLAY:-}" ]; then
        DOCKER_ARGS+=(-e "WAYLAND_DISPLAY=${WAYLAND_DISPLAY}")
    fi
    if [ -n "${XDG_RUNTIME_DIR:-}" ]; then
        DOCKER_ARGS+=(-e "XDG_RUNTIME_DIR=${XDG_RUNTIME_DIR}")
    fi
fi

if [ $# -eq 0 ]; then
    exec docker run -it "${DOCKER_ARGS[@]}" "$IMAGE" bash
else
    exec docker run -i "${DOCKER_ARGS[@]}" "$IMAGE" bash -lc \
        "source /opt/ros/noetic/setup.bash && source '${AMBF_DIR}/build/devel/setup.bash' && export PYTHONPATH='${REPO_ROOT}/TrainingLab/code:${REPO_ROOT}/RL:${AMBF_DIR}/surgical_robotics_challenge/scripts':\${PYTHONPATH:-} && export LD_LIBRARY_PATH='${AMBF_DIR}/build/devel/lib:${AMBF_DIR}/build':\${LD_LIBRARY_PATH:-} && $*"
fi
