#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="${REPO_ROOT:-$(cd "$SCRIPT_DIR/.." && pwd)}"
AMBF_DIR="${AMBF_DIR:-$HOME/ambf}"

source /opt/ros/noetic/setup.bash
source "${AMBF_DIR}/build/devel/setup.bash"
export PYTHONPATH="${REPO_ROOT}/TrainingLab/code:${REPO_ROOT}/RL:${AMBF_DIR}/surgical_robotics_challenge/scripts:${PYTHONPATH:-}"
export LD_LIBRARY_PATH="${AMBF_DIR}/build/devel/lib:${AMBF_DIR}/build:${LD_LIBRARY_PATH:-}"

echo "=== 1. Check ldd for ambf_simulator ==="
if ldd "${AMBF_DIR}/bin/lin-x86_64/ambf_simulator" | grep -i "not found"; then
    echo "ERROR: Missing shared libraries!"
    exit 1
else
    echo "OK: All shared libraries resolved."
fi

echo "=== 2. Check Python imports ==="
python3 - << 'PY'
import rospy, PyKDL, torch, stable_baselines3, gymnasium, numpy
import ambf_client
from ambf_msgs.msg import RigidBodyState
from surgical_robotics_challenge.simulation_manager import SimulationManager
from utils.scene_compat import Scene, require_insert_landmarks
from utils.needle_kinematics_old import NeedleKinematics_v2
from RL_algo.td3_BC import TD3_BC
print("OK: Imports succeeded:", {
    "torch": torch.__version__,
    "sb3": stable_baselines3.__version__,
    "numpy": numpy.__version__,
})
PY

echo "=== 3. Start roscore + headless AMBF simulator ==="
roscore > /tmp/roscore.log 2>&1 &
ROSCORE_PID=$!
cleanup() {
    kill "${AMBF_PID:-}" 2>/dev/null || true
    kill "${ROSCORE_PID:-}" 2>/dev/null || true
}
trap cleanup EXIT

for i in $(seq 1 20); do
    if rostopic list >/dev/null 2>&1; then
        echo "OK: roscore is up."
        break
    fi
    sleep 0.5
done

xvfb-run -a -s "-screen 0 640x480x24" \
    "${AMBF_DIR}/bin/lin-x86_64/ambf_simulator" \
    --launch_file "${AMBF_DIR}/surgical_robotics_challenge/launch.yaml" \
    -l 0,1,3,4,13,14 -p 200 -t 1 --override_max_comm_freq 120 \
    > /tmp/ambf.log 2>&1 &
AMBF_PID=$!

FOUND=0
for i in $(seq 1 30); do
    if ! kill -0 "$AMBF_PID" 2>/dev/null; then
        echo "ERROR: ambf_simulator exited early! Log:"
        tail -n 60 /tmp/ambf.log
        exit 1
    fi
    if rostopic list 2>/dev/null | grep -q "/ambf/env/psm2/baselink/State"; then
        FOUND=1
        echo "OK: AMBF ROS topics detected!"
        break
    fi
    sleep 0.5
done

if [ "$FOUND" -ne 1 ]; then
    echo "ERROR: Timed out waiting for AMBF topics."
    exit 1
fi

echo "=== 4. Test SRC SimulationManager + PSM1/PSM2 + Scene (scene_compat) ==="
python3 - << 'PY'
import time
from surgical_robotics_challenge.simulation_manager import SimulationManager
from surgical_robotics_challenge.psm_arm import PSM
from utils.scene_compat import Scene, require_insert_landmarks

sm = SimulationManager("verify_sim")
time.sleep(0.5)
psm1 = PSM(sm, "psm1", add_joint_errors=False)
psm2 = PSM(sm, "psm2", add_joint_errors=False)
scene = Scene(sm)
time.sleep(0.5)
require_insert_landmarks(scene)
pose1 = psm1.measured_cp()
pose2 = psm2.measured_cp()
needle = scene.needle_measured_cp()
entry1 = scene.entry1_measured_cp()
exit1 = scene.exit1_measured_cp()
print("OK: PSM1 measured_cp translation:", [round(float(x), 4) for x in pose1[:3, 3]])
print("OK: PSM2 measured_cp translation:", [round(float(x), 4) for x in pose2[:3, 3]])
print("OK: Needle pos:", [round(float(v), 4) for v in (needle.p.x(), needle.p.y(), needle.p.z())])
print("OK: Entry1 pos:", [round(float(v), 4) for v in (entry1.p.x(), entry1.p.y(), entry1.p.z())])
print("OK: Exit1  pos:", [round(float(v), 4) for v in (exit1.p.x(), exit1.p.y(), exit1.p.z())])
PY

echo "=== ALL VERIFICATION CHECKS PASSED ==="
