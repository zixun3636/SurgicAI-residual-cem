#!/usr/bin/env python3
"""Five-stage SurgicAI suturing error-cascading evaluation (Baseline vs SARC).

Chains all five SurgicAI low-level subtasks in a live AMBF + ROS Noetic + SRC
simulation:
    1. Approach (PSM2 grasps needle)
    2. Place    (PSM2 aligns needle tip to Entry1)
    3. Insert   (PSM2 inserts needle through Entry1 -> Exit1)  <-- Baseline or SARC
    4. Regrasp  (PSM1 grasps needle tip emerging from Exit1, PSM2 releases)
    5. Pullout  (PSM1 extracts needle to target pose)

Supports paired evaluation across methods on identical initial needle poses:
    - official      : All 5 stages use official upstream TD3_HER_BC models
    - base705k      : Stages 1,2,4,5 official; Stage 3 uses base_705000.zip
    - sarc_residual : Stages 1,2,4,5 official; Stage 3 uses base_705000 + gain10 residual
    - sarc          : Stages 1,2,4,5 official; Stage 3 uses full SARC
                      (base_705000 + gain10 residual + 8D-CEM TunedHybridCompensator)

Supports three error-cascading stress regimes:
    - natural            : Pure natural multi-stage cascading (no injected disturbance)
    - handoff_shift      : Amplified Place->Insert handoff error (relaxed Place threshold
                           and/or injected 6D pose shift at Place->Insert boundary)
    - insert_disturbance : Persistent bias or compound disturbance during Insert stage

Intended to be executed inside the ROS Noetic + AMBF environment (native or Docker):
    ./ros-sim/enter-ros.sh python3 TrainingLab/eval_multistage_cascade.py --help
"""
import argparse
from collections import deque
import copy
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import numpy as np


TRAININGLAB_ROOT = Path(__file__).resolve().parent
SURGICAI_ROOT = TRAININGLAB_ROOT.parent
RL_ROOT = SURGICAI_ROOT / "RL"

DEFAULT_CEM_STUDY = (
    TRAININGLAB_ROOT / "assets/cem_candidate1"
    if (TRAININGLAB_ROOT / "assets/cem_candidate1/config.json").exists()
    else TRAININGLAB_ROOT / "cem_studies/20261022T063234Z_compound_2h"
)
DEFAULT_BASE_MODEL = TRAININGLAB_ROOT / "assets/weights/base_705000.zip"
DEFAULT_STEP_SIZE_FILE = RL_ROOT / "Env_info/high_level_step_size.txt"
DEFAULT_THRESHOLD_FILE = RL_ROOT / "Env_info/threshold_high_level_complete.txt"
DEFAULT_OUTPUT_ROOT = TRAININGLAB_ROOT / "multistage_evals"

STAGE_NAMES = {
    1: "Approach",
    2: "Place",
    3: "Insert",
    4: "Regrasp",
    5: "Pullout",
}

OFFICIAL_MODELS = {
    name: RL_ROOT / "Evaluation_model" / name / "TD3_HER_BC" / "final_model.zip"
    for name in STAGE_NAMES.values()
}

# Workspace limits used by Insert_env.py / SARC training
PSM2_ACTION_LIMS_LOW = np.array(
    [-0.1, -0.1, -0.25, np.deg2rad(-270), np.deg2rad(-80), np.deg2rad(-260), 0.0],
    dtype=np.float32,
)
PSM2_ACTION_LIMS_HIGH = np.array(
    [0.1, 0.1, 0.05, np.deg2rad(-90), np.deg2rad(80), np.deg2rad(260), 1.0],
    dtype=np.float32,
)

# Default compound disturbance strength levels from TrainingLab/compound_study.py
COMPOUND_LEVELS = {
    "anchor": dict(translation_mm=0.30, rotation_deg=3.0, jump_mm=3.0, jump_deg=30.0),
    "strong5": dict(translation_mm=0.45, rotation_deg=4.5, jump_mm=5.0, jump_deg=45.0),
    "strong65": dict(translation_mm=0.65, rotation_deg=6.5, jump_mm=7.5, jump_deg=60.0),
    "strong8": dict(translation_mm=0.80, rotation_deg=8.0, jump_mm=10.0, jump_deg=90.0),
}

VALID_METHODS = ("official", "base705k", "sarc_residual", "sarc")

# Canonical RPY centers matching upstream Frame2Vec() and pretrained policy domains:
#   roll in [-2*pi, 0] (center -pi), pitch in [-pi, pi] (center 0), yaw in [-pi, pi] (center 0).
CANONICAL_RPY_CENTERS = (-np.pi, 0.0, 0.0)

# Native Insert step sizes used during each method's training:
#   - official (RL/RL_training_online.py, RL/Model_evaluation.py): 1.0 mm / 3.0 deg / jaw 0.05
#   - base705k, sarc_residual, sarc (TrainingLab / high_level_step_size.txt): 0.2 mm / 2.0 deg / jaw 0.02
OFFICIAL_NATIVE_INSERT_STEP_MM = 1.0
OFFICIAL_NATIVE_INSERT_STEP_DEG = 3.0
OFFICIAL_NATIVE_INSERT_JAW_STEP = 0.05
SARC_REF_INSERT_STEP6 = np.array(
    [0.0002, 0.0002, 0.0002, np.deg2rad(2.0), np.deg2rad(2.0), np.deg2rad(2.0)],
    dtype=np.float64,
)


def _ensure_import_paths():
    ambf_dir = Path(os.environ.get("AMBF_DIR", str(Path.home() / "ambf")))
    # Insert in reverse priority so TRAININGLAB_ROOT/code is always sys.path[0]
    # (preventing RL/utils or RL/RL_algo from shadowing TrainingLab/code versions).
    for p in (
        str(ambf_dir / "surgical_robotics_challenge" / "scripts"),
        str(RL_ROOT),
        str(TRAININGLAB_ROOT / "code"),
    ):
        if p in sys.path:
            sys.path.remove(p)
        sys.path.insert(0, p)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def flatten_obs(obs_dict) -> np.ndarray:
    return np.concatenate(
        [
            np.asarray(obs_dict[k], dtype=np.float32).ravel()
            for k in ("observation", "achieved_goal", "desired_goal")
        ]
    )


def wrap_angle_rad(angle):
    """Wrap scalar or ndarray angle(s) in radians to [-pi, pi)."""
    return (np.asarray(angle, dtype=np.float64) + np.pi) % (2.0 * np.pi) - np.pi


def rpy_to_rotmat(rpy) -> np.ndarray:
    """Convert extrinsic XYZ / intrinsic ZYX (roll, pitch, yaw) to 3x3 rotation matrix.

    Matches PyKDL.Rotation.RPY(roll, pitch, yaw) = Rz(yaw) @ Ry(pitch) @ Rx(roll).
    """
    r, p, y = float(rpy[0]), float(rpy[1]), float(rpy[2])
    cr, sr = np.cos(r), np.sin(r)
    cp, sp = np.cos(p), np.sin(p)
    cy, sy = np.cos(y), np.sin(y)
    return np.array(
        [
            [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
            [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
            [-sp, cp * sr, cp * cr],
        ],
        dtype=np.float64,
    )


def geodesic_angle_deg(rpy_a, rpy_b) -> float:
    """Exact SO(3) geodesic rotation angle (degrees) between two RPY orientations."""
    ra = rpy_to_rotmat(rpy_a)
    rb = rpy_to_rotmat(rpy_b)
    trace = float(np.trace(ra.T @ rb))
    cos_theta = float(np.clip((trace - 1.0) * 0.5, -1.0, 1.0))
    return float(np.rad2deg(np.arccos(cos_theta)))


def rpy_distance_rad(rpy_a, rpy_b, wrap=True, include_dual_branch=True):
    """Return (angle_distance_rad, used_dual_branch) between two RPY triples.

    When wrap=True, wraps axis differences to [-pi, pi).
    When include_dual_branch=True, also checks the exact mathematically identical
    dual Euler representation (r + pi, pi - p, y + pi) of Rotation.RPY(r, p, y).
    """
    a = np.asarray(rpy_a, dtype=np.float64)
    b = np.asarray(rpy_b, dtype=np.float64)
    if not wrap:
        return float(np.linalg.norm(a - b)), False
    d_primary = float(np.linalg.norm(wrap_angle_rad(a - b)))
    if not include_dual_branch:
        return d_primary, False
    b_dual = np.array([b[0] + np.pi, np.pi - b[1], b[2] + np.pi], dtype=np.float64)
    d_dual = float(np.linalg.norm(wrap_angle_rad(a - b_dual)))
    if d_dual + 1e-9 < d_primary:
        return d_dual, True
    return d_primary, False


def canonicalize_rpy(rpy) -> np.ndarray:
    """Shift RPY by 2*pi multiples into canonical domain (roll in [-2pi,0], pitch/yaw in [-pi,pi])."""
    out = np.asarray(rpy, dtype=np.float64).copy()
    for j, center in enumerate(CANONICAL_RPY_CENTERS):
        k = int(np.round((center - out[j]) / (2.0 * np.pi)))
        if k != 0:
            out[j] += 2.0 * np.pi * k
    return out


def unwrap_rpy_near(ref_rpy, target_rpy) -> np.ndarray:
    """Shift target RPY angles by 2*pi multiples to the nearest equivalent angle to ref_rpy."""
    ref = np.asarray(ref_rpy, dtype=np.float64)
    tgt = np.asarray(target_rpy, dtype=np.float64).copy()
    return ref + wrap_angle_rad(tgt - ref)


def reconcile_rpy_pair(
    current_vec: np.ndarray,
    goal_vec: np.ndarray,
    hysteresis_rad: float = 0.0,
    recenter_pair: bool = True,
):
    """Continuously eliminate 2*pi RPY cliffs between (current, goal) without changing 3D rotations.

    1. If any axis error |goal - current| exceeds pi + hysteresis_rad, shift goal[i] by 2*pi*k
       so (goal - current) lies in [-pi, pi).
    2. If recenter_pair=True, shift BOTH current[i] and goal[i] together by the same 2*pi*k so
       their midpoint stays inside the pretrained policy's canonical RPY domain, preventing
       multi-revolution windup (e.g., 360->1567 deg runaway in Pullout) while preserving
       exact Rotation.RPY() orientations and exact (goal - current) differences.

    Returns (new_current_vec, new_goal_vec, goal_unwrapped, pair_recentered).
    """
    cur = np.asarray(current_vec, dtype=np.float64).copy()
    goal = np.asarray(goal_vec, dtype=np.float64).copy()
    goal_unwrapped = False
    pair_recentered = False

    for j, idx in enumerate((3, 4, 5)):
        delta = goal[idx] - cur[idx]
        if abs(delta) > np.pi + float(hysteresis_rad):
            goal[idx] = cur[idx] + float(wrap_angle_rad(delta))
            goal_unwrapped = True

    if recenter_pair:
        for j, idx in enumerate((3, 4, 5)):
            mid = 0.5 * (cur[idx] + goal[idx])
            k = int(np.round((CANONICAL_RPY_CENTERS[j] - mid) / (2.0 * np.pi)))
            if k != 0:
                shift = 2.0 * np.pi * k
                cur[idx] += shift
                goal[idx] += shift
                pair_recentered = True

    return cur.astype(np.float32), goal.astype(np.float32), goal_unwrapped, pair_recentered


def obs_goal_errors(obs_dict, wrap_angle=True, include_dual_branch=True):
    """Return (position_error_mm, orientation_error_deg) from normalized obs."""
    ag = np.asarray(obs_dict["achieved_goal"], dtype=np.float64)
    dg = np.asarray(obs_dict["desired_goal"], dtype=np.float64)
    pos_mm = float(np.linalg.norm((ag - dg)[:3]) * 10.0)
    ang_rad, _ = rpy_distance_rad(
        ag[3:6], dg[3:6], wrap=wrap_angle, include_dual_branch=include_dual_branch
    )
    return pos_mm, float(np.rad2deg(ang_rad))


def frame_to_vec(goal_frame) -> np.ndarray:
    x = goal_frame.p.x()
    y = goal_frame.p.y()
    z = goal_frame.p.z()
    roll, pitch, yaw = goal_frame.M.GetRPY()
    if roll <= np.deg2rad(-360.0):
        roll += 2.0 * np.pi
    elif roll > 0.0:
        roll -= 2.0 * np.pi
    return np.array([x, y, z, roll, pitch, yaw], dtype=np.float32)


def unwrap_goal_rpy(current_vec: np.ndarray, goal_vec: np.ndarray) -> np.ndarray:
    """Shift goal RPY angles by 2*pi multiples to the nearest equivalent angle to current.

    Preserves the exact 3D rotation matrix Rotation.RPY(r, p, y) while ensuring
    each axis error (goal - current) lies in [-pi, pi], preventing 360-degree
    wrong-way wrap-around spins.
    """
    unwrapped = np.asarray(goal_vec, dtype=np.float32).copy()
    unwrapped[3:6] = unwrap_rpy_near(current_vec[3:6], unwrapped[3:6]).astype(np.float32)
    return unwrapped


def resolve_insert_step_profile(method: str, base_insert_step7: np.ndarray, args):
    """Resolve (step_size_7, max_steps, label) for Stage 3 Insert for a given method."""
    base_step = np.asarray(base_insert_step7, dtype=np.float32).copy()
    if args.insert_step_mode == "native" and method == "official":
        trans_m = float(args.official_insert_step_mm) / 1000.0
        ang_rad = float(np.deg2rad(args.official_insert_step_deg))
        jaw = float(OFFICIAL_NATIVE_INSERT_JAW_STEP)
        step7 = np.array(
            [trans_m, trans_m, trans_m, ang_rad, ang_rad, ang_rad, jaw],
            dtype=np.float32,
        )
        max_steps = (
            int(args.official_insert_max_steps)
            if args.official_insert_max_steps is not None
            else int(args.insert_max_steps)
        )
        label = f"native({args.official_insert_step_mm:g}mm/{args.official_insert_step_deg:g}deg)"
        return step7, max_steps, label

    trans_mm = float(base_step[0] * 1000.0)
    ang_deg = float(np.rad2deg(base_step[3]))
    mode_tag = "native" if args.insert_step_mode == "native" else "unified"
    label = f"{mode_tag}({trans_mm:g}mm/{ang_deg:g}deg)"
    return base_step, int(args.insert_max_steps), label


def compute_insert_disturbance_norm(bias_human6: np.ndarray, step_size6: np.ndarray, scaling: str):
    """Convert human-unit Insert bias [mm,mm,mm,deg,deg,deg] into normalized action units."""
    b = np.asarray(bias_human6, dtype=np.float64)
    denom = (
        np.asarray(step_size6, dtype=np.float64)
        if scaling == "physical"
        else SARC_REF_INSERT_STEP6
    )
    return np.r_[(b[:3] / 1000.0) / denom[:3], np.deg2rad(b[3:]) / denom[3:6]]


def make_dummy_env():
    import gymnasium as gym
    from gymnasium import spaces

    class _DummySubtaskEnv(gym.Env):
        def __init__(self):
            super().__init__()
            self.action_space = spaces.Box(-1.0, 1.0, shape=(7,), dtype=np.float32)
            self.observation_space = spaces.Dict(
                {
                    "observation": spaces.Box(-np.inf, np.inf, shape=(21,), dtype=np.float32),
                    "achieved_goal": spaces.Box(-np.inf, np.inf, shape=(7,), dtype=np.float32),
                    "desired_goal": spaces.Box(-np.inf, np.inf, shape=(7,), dtype=np.float32),
                }
            )

        def reset(self, **kwargs):
            return self.observation_space.sample(), {}

        def step(self, action):
            return self.observation_space.sample(), 0.0, False, False, {}

    return _DummySubtaskEnv()


def build_tuned_compensator(params, axis_options, cem_vector, seed=0):
    """Build exact 8D-CEM-tuned HybridCompensator matching compound_cem.py."""
    _ensure_import_paths()
    from adaptive_bias import HybridCompensator

    x = np.asarray(cem_vector, dtype=float)
    if x.shape != (8,):
        raise ValueError(f"Expected 8D CEM vector, got shape {x.shape}")

    class TunedHybridCompensator(HybridCompensator):
        def __init__(self, base_params, base_options, vec, comp_seed):
            p = copy.deepcopy(base_params)
            for sign in ("positive", "negative"):
                theta = np.asarray(p[sign], dtype=float)
                theta[:3] = 1.0 + (theta[:3] - 1.0) * vec[0]
                theta[3:] *= vec[1]
                p[sign] = theta.tolist()
            opts = copy.deepcopy(base_options)
            opts.update(
                fit_window=int(round(vec[4])),
                probe_budget=int(round(vec[5])),
                probe_values=[2.25 * vec[6], 4.25 * vec[6], 5.5 * vec[7]],
            )
            super().__init__(p["positive"], p["negative"], seed=comp_seed, axis_options=opts)
            self.strength = np.r_[np.full(3, vec[2]), np.full(3, vec[3])]

        def transform(self, command, residual, gain):
            out = super().transform(command, residual, gain)
            out[:6] += np.where(self.axis.trusted, (1.0 - self.strength) * self.axis.estimate, 0.0)
            return out

    return TunedHybridCompensator(params, axis_options, x, seed)


class SARCInsertController:
    """Inference wrapper for frozen base + 4-step history residual + 8D-CEM HybridCompensator."""

    def __init__(
        self,
        base_model,
        residual_model,
        cem_params,
        axis_options,
        cem_vector,
        use_compensator=True,
        residual_scale=1.0,
        history_length=4,
    ):
        self.base_model = base_model
        self.residual_model = residual_model
        self.cem_params = copy.deepcopy(cem_params)
        self.axis_options = copy.deepcopy(axis_options)
        self.cem_vector = list(cem_vector)
        self.use_compensator = bool(use_compensator)
        self.residual_scale = float(residual_scale)
        self.history_length = int(history_length)
        self.records = deque(maxlen=self.history_length)
        self.compensator = None

    def reset(self, seed=0):
        self.records.clear()
        if self.use_compensator:
            self.compensator = build_tuned_compensator(
                self.cem_params, self.axis_options, self.cem_vector, seed=seed
            )
            self.compensator.reset()
        else:
            self.compensator = None

    def predict(self, obs_dict):
        base_action = np.asarray(
            self.base_model.predict(obs_dict, deterministic=True)[0], dtype=np.float32
        ).reshape(7).copy()
        base_action[-1] = 0.0

        current = flatten_obs(obs_dict)
        width = current.shape[0]
        history = np.zeros((self.history_length, width + 8), dtype=np.float32)
        if self.records:
            history[-len(self.records) :] = list(self.records)

        res_obs = {
            "current": current,
            "base_action": base_action.copy(),
            "history": history.ravel(),
        }
        residual = np.asarray(
            self.residual_model.predict(res_obs, deterministic=True)[0], dtype=np.float32
        ).reshape(7).copy()
        residual = np.clip(residual, -1.0, 1.0)
        residual[-1] = 0.0

        policy_command = base_action.copy()
        policy_command[:6] += self.residual_scale * residual[:6]
        policy_command[-1] = 0.0

        command = policy_command.copy()
        if self.compensator is not None:
            command = np.asarray(
                self.compensator.transform(command, residual, self.residual_scale), dtype=np.float32
            )
            command[-1] = 0.0

        return command, policy_command, residual, base_action, current

    def observe(
        self,
        before_pose6,
        after_pose6,
        before_obs_flat,
        policy_command,
        sent_command,
        step_size6,
        lower6,
        upper6,
    ):
        if self.compensator is not None:
            self.compensator.observe(
                before_pose6,
                after_pose6,
                sent_command[:6],
                step_size6,
                lower6,
                upper6,
            )
        # Policy history strictly records pre-compensator policy commands (matching six_axis_env.py)
        self.records.append(np.r_[before_obs_flat, policy_command, 1.0].astype(np.float32))

    def diagnostics(self):
        if self.compensator is None:
            return None
        return self.compensator.diagnostics()


class MultiStageSuturingEnv:
    """Clean 5-stage AMBF suturing environment with scene_compat and deterministic seeding."""

    def __init__(
        self,
        step_size_file=DEFAULT_STEP_SIZE_FILE,
        threshold_file=DEFAULT_THRESHOLD_FILE,
        approach_trans_mm=None,
        approach_angle_deg=None,
        place_trans_mm=None,
        place_angle_deg=None,
        insert_trans_mm=None,
        insert_angle_deg=None,
        pullout_trans_mm=None,
        pullout_angle_deg=None,
        uniform_step_mm=None,
        uniform_step_deg=None,
        insert_step_mm=None,
        insert_step_deg=None,
        step_sleep=0.01,
        clip_psm2_insert=True,
        unwrap_goal_rpy_enabled=False,
        fix_angle_cliff=True,
        angle_reunwrap_hysteresis_deg=5.0,
    ):
        _ensure_import_paths()
        from PyKDL import Frame, Rotation, Vector
        from surgical_robotics_challenge.ecm_arm import ECM
        from surgical_robotics_challenge.kinematics.psmFK import convert_mat_to_frame
        from surgical_robotics_challenge.psm_arm import PSM
        from surgical_robotics_challenge.simulation_manager import SimulationManager
        from surgical_robotics_challenge.utils import interpolation
        from surgical_robotics_challenge.utils.task3_init import NeedleInitialization
        from utils.needle_kinematics_old import NeedleKinematics_v2
        from utils.scene_compat import Scene, require_insert_landmarks

        # Apply the same time-interpolation safety patch used in TrainingLab/code/Insert_env.py
        if not getattr(interpolation.Interpolation, "_surgicai_safe_patched", False):
            orig_fn = interpolation.Interpolation.get_interpolated_x

            def _safe_get_interpolated_x(this, t):
                if t < this._t0:
                    t = this._t0
                elif t > this._tf:
                    t = this._tf
                return orig_fn(this, t)

            interpolation.Interpolation.get_interpolated_x = _safe_get_interpolated_x
            interpolation.Interpolation._surgicai_safe_patched = True

        self._Frame = Frame
        self._Rotation = Rotation
        self._Vector = Vector
        self._convert_mat_to_frame = convert_mat_to_frame
        self._require_insert_landmarks = require_insert_landmarks

        self.step_size = np.loadtxt(str(step_size_file), dtype=np.float32)
        if uniform_step_mm is not None or uniform_step_deg is not None:
            for s_idx in range(5):
                base_i = 7 * s_idx
                if uniform_step_mm is not None:
                    self.step_size[base_i : base_i + 3] = float(uniform_step_mm) / 1000.0
                if uniform_step_deg is not None:
                    self.step_size[base_i + 3 : base_i + 6] = float(np.deg2rad(uniform_step_deg))
        if insert_step_mm is not None:
            self.step_size[14:17] = float(insert_step_mm) / 1000.0
        if insert_step_deg is not None:
            self.step_size[17:20] = float(np.deg2rad(insert_step_deg))
        self.base_step_size = self.step_size.copy()
        self.threshold = np.loadtxt(str(threshold_file), dtype=np.float32)
        if approach_trans_mm is not None:
            self.threshold[0] = float(approach_trans_mm) / 10.0
        if approach_angle_deg is not None:
            self.threshold[1] = float(np.deg2rad(approach_angle_deg))
        if place_trans_mm is not None:
            self.threshold[2] = float(place_trans_mm) / 10.0  # normalized cm units
        if place_angle_deg is not None:
            self.threshold[3] = float(np.deg2rad(place_angle_deg))
        if insert_trans_mm is not None:
            self.threshold[4] = float(insert_trans_mm) / 10.0
        if insert_angle_deg is not None:
            self.threshold[5] = float(np.deg2rad(insert_angle_deg))
        if pullout_trans_mm is not None:
            self.threshold[8] = float(pullout_trans_mm) / 10.0
        if pullout_angle_deg is not None:
            self.threshold[9] = float(np.deg2rad(pullout_angle_deg))

        self.step_sleep = float(step_sleep)
        self.clip_psm2_insert = bool(clip_psm2_insert)
        self.fix_angle_cliff = bool(fix_angle_cliff or unwrap_goal_rpy_enabled)
        self.unwrap_goal_rpy_enabled = self.fix_angle_cliff
        self.angle_reunwrap_hysteresis_rad = float(np.deg2rad(angle_reunwrap_hysteresis_deg))
        self.last_raw_goal_obs = None
        self.last_raw_current_rpy = None
        self.stage_angle_events = {}

        self.simulation_manager = SimulationManager("multistage_cascade_eval")
        self.world_handle = self.simulation_manager.get_world_handle()
        self.scene = Scene(self.simulation_manager)
        self.psm1 = PSM(self.simulation_manager, "psm1", add_joint_errors=False)
        self.psm2 = PSM(self.simulation_manager, "psm2", add_joint_errors=False)
        self.psm_list = [self.psm1, self.psm2]
        self.ecm = ECM(self.simulation_manager, "CameraFrame")
        self.needle = NeedleInitialization(self.simulation_manager)
        self.needle_kin = NeedleKinematics_v2()

        self.init_psm1 = np.array(
            [0.04629208, 0.00752399, -0.08173992, -3.598019, -0.05762508, 1.2738742, 0.8],
            dtype=np.float32,
        )
        self.init_psm2 = np.array(
            [-0.03721037, 0.01213105, -0.08036895, -2.7039163, 0.07693613, 2.0361109, 0.8],
            dtype=np.float32,
        )
        self.psm_goal_list = [self.init_psm1.copy(), self.init_psm2.copy()]
        self.task = 1
        self.psm_controller = 2
        self.task_step = 0
        self.goal_obs = np.zeros(7, dtype=np.float32)
        self.obs = None

        self.camera_view_reset()
        self.psm_step(self.init_psm1, 1)
        self.psm_step(self.init_psm2, 2)
        time.sleep(2.0)
        self._require_insert_landmarks(self.scene)

    def camera_view_reset(self):
        rot = self._Rotation(
            -1.0, 0.0, 0.0,
            0.0, -0.766044, 0.642788,
            0.0, 0.642788, 0.766044,
        )
        vec = self._Vector(0.0, 0.1463076, 0.187126)
        self.ecm.servo_cp(self._Frame(rot, vec))

    def psm_step(self, goal_vec, psm_idx=2):
        t_goal = self._Frame(
            self._Rotation.RPY(float(goal_vec[3]), float(goal_vec[4]), float(goal_vec[5])),
            self._Vector(float(goal_vec[0]), float(goal_vec[1]), float(goal_vec[2])),
        )
        self.psm_list[psm_idx - 1].servo_cp(t_goal)
        self.psm_list[psm_idx - 1].set_jaw_angle(float(goal_vec[6]))

    def normalize_observation(self, obs_dict):
        mult21 = np.ones(21, dtype=np.float32)
        mult21[[0, 1, 2, 7, 8, 9, 14, 15, 16]] = 100.0
        mult7 = np.array([100.0, 100.0, 100.0, 1.0, 1.0, 1.0, 1.0], dtype=np.float32)
        return {
            "observation": np.asarray(obs_dict["observation"] * mult21, dtype=np.float32),
            "achieved_goal": np.asarray(obs_dict["achieved_goal"] * mult7, dtype=np.float32),
            "desired_goal": np.asarray(obs_dict["desired_goal"] * mult7, dtype=np.float32),
        }

    def build_observation(self):
        current = np.asarray(self.psm_goal_list[self.psm_controller - 1], dtype=np.float32)
        goal = np.asarray(self.goal_obs, dtype=np.float32)
        obs_array = np.concatenate((current, goal, goal - current), dtype=np.float32)
        self.obs = self.normalize_observation(
            {"observation": obs_array, "achieved_goal": current, "desired_goal": goal}
        )
        return self.obs

    def current_pose_vec(self, psm_idx=2, source="command") -> np.ndarray:
        if source == "command":
            return np.asarray(self.psm_goal_list[psm_idx - 1][:6], dtype=np.float64).copy()
        if source == "measured":
            cp = self._convert_mat_to_frame(self.psm_list[psm_idx - 1].measured_cp())
            return np.asarray(frame_to_vec(cp), dtype=np.float64)
        raise ValueError(f"Unknown feedback source: {source}")

    def needle_landmark_distances_mm(self):
        """Measure physical needle distances (mm) to Entry1 and Exit1."""
        tip_w = self.needle_kin.get_tip_pose()
        front_w = self.needle_kin.get_pose_angle(110)
        entry_w = self.scene.entry1_measured_cp()
        exit_w = self.scene.exit1_measured_cp()

        def _dist_mm(f1, f2):
            if f1 is None or f2 is None:
                return None
            dv = np.array([f1.p.x() - f2.p.x(), f1.p.y() - f2.p.y(), f1.p.z() - f2.p.z()])
            return float(np.linalg.norm(dv) * 1000.0)

        return {
            "needle_tip_to_entry1_mm": _dist_mm(tip_w, entry_w),
            "needle_front110_to_exit1_mm": _dist_mm(front_w, exit_w),
            "needle_tip_to_exit1_mm": _dist_mm(tip_w, exit_w),
        }

    def needle_randomization(self, rng):
        origin_p = self._Vector(-0.0207937, 0.0562045, 0.0711726)
        dx = float(rng.uniform(-0.004, 0.005))
        dy = float(rng.uniform(-0.04, 0.02))
        drz = float(rng.uniform(-np.pi / 4.0, np.pi / 4.0))
        origin_p[0] += dx
        origin_p[1] += dy
        new_rot = self._Rotation(
            np.cos(drz), -np.sin(drz), 0.0,
            np.sin(drz), np.cos(drz), 0.0,
            0.0, 0.0, 1.0,
        )
        self.needle.needle.set_pose(self._Frame(new_rot, origin_p))
        return {"dx_m": dx, "dy_m": dy, "drz_rad": drz}

    def needle_goal_evaluator(self, lift_height=0.010, psm_idx=2, deg_angle=None):
        grasp_w = (
            self.needle_kin.get_bm_pose()
            if deg_angle is None
            else self.needle_kin.get_pose_angle(deg_angle)
        )
        lift = self._Frame(self._Rotation(1, 0, 0, 0, 1, 0, 0, 0, 1), self._Vector(0, 0, lift_height))
        if psm_idx == 2:
            grip_rot = self._Rotation(0, -1, 0, -1, 0, 0, 0, 0, -1)
        else:
            grip_rot = self._Rotation(0, 1, 0, 1, 0, 0, 0, 0, -1)
        grip_in_lift = self._Frame(grip_rot, self._Vector(0.0, 0.0, 0.0))
        grip_w = grasp_w * lift * grip_in_lift
        grip_b = self.psm_list[psm_idx - 1].get_T_w_b() * grip_w
        return np.append(frame_to_vec(grip_b), 0.0).astype(np.float32)

    def entry_goal_evaluator(self, idx=2):
        entry_w = self.scene.entry1_measured_cp()
        entry_b = self.psm_list[idx - 1].get_T_w_b() * entry_w
        rot_entry = self._Rotation(1, 0, 0, 0, 0, 1, 0, -1, 0)
        t_tip_w = self.needle_kin.get_tip_pose()
        t_grip_w = self.psm_list[idx - 1].get_T_b_w() * self._convert_mat_to_frame(
            self.psm_list[idx - 1].measured_cp()
        )
        t_grip_in_tip = t_tip_w.Inverse() * t_grip_w
        t_insert = entry_b
        t_insert.M *= rot_entry
        t_insert = t_insert * t_grip_in_tip
        return np.append(frame_to_vec(t_insert), 0.0).astype(np.float32)

    def insert_goal_evaluator(self, deg=110, dev=(0.001, 0.0, 0.0), idx=2):
        exit_w = self.scene.exit1_measured_cp()
        exit_b = self.psm_list[idx - 1].get_T_w_b() * exit_w
        rot_front = self._Rotation(-1, 0, 0, 0, 0, 1, 0, 1, 0)
        front_in_exit = self._Frame(rot_front, self._Vector(dev[0], dev[1], dev[2]))
        front_w = self.needle_kin.get_pose_angle(deg)
        grip_w = self.psm_list[idx - 1].get_T_b_w() * self._convert_mat_to_frame(
            self.psm_list[idx - 1].measured_cp()
        )
        grip_in_front = front_w.Inverse() * grip_w
        grip_b = exit_b * front_in_exit * grip_in_front
        return np.append(frame_to_vec(grip_b), 0.0).astype(np.float32)

    def pullout_goal_evaluator(self, deg=110, dev=(0.0, 0.0, 0.0), idx=1):
        exit_w = self.scene.exit1_measured_cp()
        rot_dec_y = self._Rotation.RotY(-np.deg2rad(50.0))
        pullout_w = self._Frame(
            exit_w.M * rot_dec_y,
            self._Vector(exit_w.p[0] + 0.03, exit_w.p[1], exit_w.p[2] + 0.03),
        )
        exit_b = self.psm_list[idx - 1].get_T_w_b() * pullout_w
        rot_front = self._Rotation(-1, 0, 0, 0, 0, 1, 0, 1, 0)
        front_in_exit = self._Frame(rot_front, self._Vector(dev[0], dev[1], dev[2]))
        front_w = self.needle_kin.get_pose_angle(deg)
        grip_w = self.psm_list[idx - 1].get_T_b_w() * self._convert_mat_to_frame(
            self.psm_list[idx - 1].measured_cp()
        )
        grip_in_front = front_w.Inverse() * grip_w
        grip_b = exit_b * front_in_exit * grip_in_front
        return np.append(frame_to_vec(grip_b), 0.0).astype(np.float32)

    def reset_episode(self, seed):
        self.reset_step_sizes_to_base()
        self._require_insert_landmarks(self.scene)
        rng = np.random.default_rng(seed)
        self.psm1.actuators[0].deactuate()
        self.psm2.actuators[0].deactuate()
        self.psm_goal_list = [self.init_psm1.copy(), self.init_psm2.copy()]

        self.psm_step(self.psm_goal_list[0], 1)
        self.psm1.set_jaw_angle(0.8)
        time.sleep(0.5)
        self.psm_step(self.psm_goal_list[1], 2)
        self.psm2.set_jaw_angle(0.8)
        time.sleep(0.5)

        self.world_handle.reset()
        self.camera_view_reset()
        time.sleep(0.5)
        needle_init = self.needle_randomization(rng)
        time.sleep(0.5)
        return needle_init

    def start_subtask(self, task_idx):
        self.task = int(task_idx)
        self.psm_controller = 2 if self.task < 4 else 1
        self.task_step = 0

        if self.task == 1:
            self.psm2.set_jaw_angle(0.8)
            self.psm_goal_list[1][-1] = 0.8
            self.goal_obs = self.needle_goal_evaluator(lift_height=0.008, psm_idx=2)
        elif self.task == 2:
            self.goal_obs = self.entry_goal_evaluator(idx=2)
        elif self.task == 3:
            self.goal_obs = self.insert_goal_evaluator(deg=110, dev=(0.001, 0.0, 0.0), idx=2)
        elif self.task == 4:
            self.psm1.set_jaw_angle(0.8)
            self.psm_goal_list[0][-1] = 0.8
            self.goal_obs = self.needle_goal_evaluator(lift_height=0.007, psm_idx=1, deg_angle=105)
        elif self.task == 5:
            self.goal_obs = self.pullout_goal_evaluator(deg=110, dev=(0.0, 0.0, 0.0), idx=1)
        else:
            raise ValueError(f"Invalid task_idx: {task_idx}")

        self.stage_angle_events = {
            "init_goal_unwraps": 0,
            "init_pair_recenters": 0,
            "step_goal_unwraps": 0,
            "step_pair_recenters": 0,
            "dual_branch_criteria_hits": 0,
        }
        idx = self.psm_controller - 1
        self.last_raw_current_rpy = np.asarray(self.psm_goal_list[idx][3:6], dtype=np.float32).copy()
        self.last_raw_goal_obs = np.asarray(self.goal_obs, dtype=np.float32).copy()
        if self.fix_angle_cliff:
            cur_vec = np.asarray(self.psm_goal_list[idx], dtype=np.float32).copy()
            cur_canon = cur_vec.copy()
            cur_canon[3:6] = canonicalize_rpy(cur_vec[3:6]).astype(np.float32)
            new_cur, new_goal, g_unwrapped, p_recentered = reconcile_rpy_pair(
                cur_canon,
                self.goal_obs,
                hysteresis_rad=0.0,
                recenter_pair=True,
            )
            if not np.allclose(cur_canon[3:6], cur_vec[3:6], atol=1e-5):
                p_recentered = True
            self.psm_goal_list[idx] = new_cur
            self.goal_obs = new_goal
            if g_unwrapped:
                self.stage_angle_events["init_goal_unwraps"] += 1
            if p_recentered:
                self.stage_angle_events["init_pair_recenters"] += 1

        return self.build_observation()

    def apply_handoff_shift(self, shift_mm=0.0, shift_deg=0.0, rng=None):
        """Inject controlled 6D pose shift on PSM2 right before Insert starts."""
        if shift_mm == 0.0 and shift_deg == 0.0:
            return np.zeros(6, dtype=float).tolist()
        if rng is None:
            rng = np.random.default_rng(0)
        signs = rng.choice([-1.0, 1.0], size=6)
        delta_native = np.r_[
            signs[:3] * (float(shift_mm) / 1000.0),
            signs[3:] * np.deg2rad(float(shift_deg)),
            0.0,
        ].astype(np.float32)
        prev = self.psm_goal_list[1].copy()
        shifted = np.clip(prev + delta_native, PSM2_ACTION_LIMS_LOW, PSM2_ACTION_LIMS_HIGH)
        self.psm_goal_list[1] = shifted
        self.world_handle.update()
        self.psm_step(self.psm_goal_list[1], 2)
        time.sleep(0.3)
        if self.fix_angle_cliff and self.last_raw_goal_obs is not None:
            self.goal_obs = unwrap_goal_rpy(self.psm_goal_list[1], self.last_raw_goal_obs)
        self.build_observation()
        applied = (shifted - prev)[:6]
        applied_human = np.r_[applied[:3] * 1000.0, np.rad2deg(applied[3:])]
        return applied_human.tolist()

    def criteria_met(self) -> bool:
        ag = self.obs["achieved_goal"]
        dg = self.obs["desired_goal"]
        dist_trans = float(np.linalg.norm(ag[0:3] - dg[0:3]))
        dist_angle, used_dual = rpy_distance_rad(
            ag[3:6],
            dg[3:6],
            wrap=self.fix_angle_cliff,
            include_dual_branch=self.fix_angle_cliff,
        )
        met = (
            dist_trans <= float(self.threshold[2 * (self.task - 1)])
            and dist_angle <= float(self.threshold[2 * self.task - 1])
        )
        if met and used_dual and "dual_branch_criteria_hits" in self.stage_angle_events:
            self.stage_angle_events["dual_branch_criteria_hits"] += 1
        return met

    def set_stage_step_size(self, task_idx: int, step_size7: np.ndarray):
        """Override the 7D step size for a specific stage (1..5)."""
        step7 = np.asarray(step_size7, dtype=np.float32).reshape(7)
        base_i = 7 * (int(task_idx) - 1)
        self.step_size[base_i : base_i + 7] = step7

    def reset_step_sizes_to_base(self):
        """Restore all 5 stages' step sizes back to the unified base configuration."""
        self.step_size = self.base_step_size.copy()

    def current_step_size(self) -> np.ndarray:
        return self.step_size[7 * (self.task - 1) : 7 * self.task].copy()

    def step_subtask(self, command_action, disturbance_norm=None, jump_native=None):
        self.task_step += 1
        step_size = self.current_step_size()
        idx = self.psm_controller - 1

        jump_applied = np.zeros(6, dtype=float)
        if jump_native is not None and np.any(jump_native):
            prev = self.psm_goal_list[idx].copy()
            jn = np.r_[np.asarray(jump_native, dtype=np.float32), 0.0]
            if self.task == 3 and self.clip_psm2_insert:
                shifted = np.clip(prev + jn, PSM2_ACTION_LIMS_LOW, PSM2_ACTION_LIMS_HIGH)
            else:
                shifted = prev + jn
            self.psm_goal_list[idx] = shifted
            jump_applied = (shifted - prev)[:6].astype(float)

        preclip = np.asarray(command_action, dtype=np.float32).reshape(7).copy()
        if disturbance_norm is not None:
            preclip[:6] += np.asarray(disturbance_norm, dtype=np.float32)[:6]
        executed = np.clip(preclip, -1.0, 1.0)
        executed[-1] = 0.0

        next_goal = self.psm_goal_list[idx] + executed * step_size
        if self.task == 3 and self.clip_psm2_insert:
            next_goal = np.clip(next_goal, PSM2_ACTION_LIMS_LOW, PSM2_ACTION_LIMS_HIGH)
        self.psm_goal_list[idx] = next_goal

        if self.fix_angle_cliff:
            # Keep (goal - current) wrapped with hysteresis to prevent 360->1567 deg windup.
            # On non-Insert stages (which lack PSM2_ACTION_LIMS clipping), also recenter the
            # (current, goal) pair together into the policy's canonical RPY window.
            new_cur, new_goal, g_unwrapped, p_recentered = reconcile_rpy_pair(
                self.psm_goal_list[idx],
                self.goal_obs,
                hysteresis_rad=self.angle_reunwrap_hysteresis_rad,
                recenter_pair=(self.task != 3),
            )
            self.psm_goal_list[idx] = new_cur
            self.goal_obs = new_goal
            if g_unwrapped:
                self.stage_angle_events["step_goal_unwraps"] += 1
            if p_recentered:
                self.stage_angle_events["step_pair_recenters"] += 1

        self.world_handle.update()
        self.psm_step(self.psm_goal_list[idx], self.psm_controller)
        self.psm_list[idx].set_jaw_angle(float(self.psm_goal_list[idx][-1]))
        if self.step_sleep > 0:
            time.sleep(self.step_sleep)

        obs = self.build_observation()
        done = bool(self.criteria_met() and self.task_step > 5)
        return obs, done, executed, jump_applied

    def finalize_subtask(self, task_idx):
        if task_idx == 1:
            self.psm2.set_jaw_angle(0.0)
            self.psm_goal_list[1][-1] = 0.0
            time.sleep(2.0)
            self.psm2.actuators[0].actuate("Needle")
            self.needle.needle.set_force([0.0, 0.0, 0.0])
            self.needle.needle.set_torque([0.0, 0.0, 0.0])
        elif task_idx == 2:
            prev_rpy = self.psm_goal_list[1][3:6].copy()
            cp = self._convert_mat_to_frame(self.psm2.measured_cp())
            meas_vec = frame_to_vec(cp)
            if self.fix_angle_cliff:
                meas_vec[3:6] = unwrap_rpy_near(prev_rpy, meas_vec[3:6]).astype(np.float32)
            self.psm_goal_list[1][:] = np.append(meas_vec, 0.0)
        elif task_idx == 3:
            time.sleep(2.0)
        elif task_idx == 4:
            self.psm1.set_jaw_angle(0.0)
            self.psm_goal_list[0][-1] = 0.0
            time.sleep(0.5)
            self.psm1.actuators[0].actuate("Needle")
            self.needle.needle.set_force([0.0, 0.0, 0.0])
            self.needle.needle.set_torque([0.0, 0.0, 0.0])
            time.sleep(1.0)
            self.psm2.set_jaw_angle(0.5)
            self.psm_goal_list[1][-1] = 0.5
        elif task_idx == 5:
            pass


def build_insert_disturbance_schedule(args, episode_seed, horizon):
    """Build per-step (bias_6_human, jump_6_human) schedule for Insert stage."""
    bias = np.zeros((horizon, 6), dtype=float)
    jumps = np.zeros((horizon, 6), dtype=float)
    if args.regime != "insert_disturbance":
        return bias, jumps

    if args.compound_pattern:
        _ensure_import_paths()
        from compound_env import compose

        case = dict(
            kind=args.compound_pattern,
            level=args.compound_level,
            seed=int(episode_seed) + 900000,
        )
        sched = compose(case, COMPOUND_LEVELS, horizon=horizon)
        return np.asarray(sched["bias"], dtype=float), np.asarray(sched["jumps"], dtype=float)

    fixed = np.array(
        [
            args.insert_bias_mm,
            args.insert_bias_mm,
            args.insert_bias_mm,
            args.insert_bias_deg,
            args.insert_bias_deg,
            args.insert_bias_deg,
        ],
        dtype=float,
    )
    if np.any(fixed):
        onset = max(0, min(int(args.insert_bias_onset), horizon - 1))
        bias[onset:] = fixed
    return bias, jumps


def load_models_and_sarc(args):
    _ensure_import_paths()
    import torch
    from stable_baselines3 import TD3
    from RL_algo.td3_BC import TD3_BC

    torch.set_num_threads(1)
    dummy = make_dummy_env()

    official = {}
    for task_idx, name in STAGE_NAMES.items():
        path = OFFICIAL_MODELS[name]
        if not path.exists():
            raise FileNotFoundError(f"Missing official model: {path}")
        official[task_idx] = TD3_BC.load(
            str(path), env=dummy, device="cpu", custom_objects={"demo_data": None}
        )

    need_base = any(m in args.methods for m in ("base705k", "sarc_residual", "sarc"))
    base_model = None
    if need_base:
        base_path = Path(args.base_model)
        if not base_path.exists():
            raise FileNotFoundError(f"Missing base model: {base_path}")
        base_model = TD3_BC.load(
            str(base_path), env=dummy, device="cpu", custom_objects={"demo_data": None}
        )

    sarc_residual_ctrl = None
    sarc_full_ctrl = None
    cem_meta = None
    if any(m in args.methods for m in ("sarc_residual", "sarc")):
        study_dir = Path(args.cem_study)
        cfg = json.loads((study_dir / "config.json").read_text(encoding="utf-8"))
        sel = json.loads((study_dir / "frozen_selection.json").read_text(encoding="utf-8"))
        res_path = Path(cfg["model"])
        if not res_path.is_absolute():
            res_path = TRAININGLAB_ROOT / res_path
        if not res_path.exists():
            raise FileNotFoundError(f"Missing residual model: {res_path}")
        if sha256_file(res_path) != cfg["model_sha256"]:
            raise RuntimeError(f"Residual model SHA256 mismatch: {res_path}")

        residual_model = TD3.load(str(res_path), device="cpu")
        compound_plan = cfg["spec"]["course"]["plan"]["compound"]
        cem_meta = {
            "cem_study": str(study_dir),
            "selected": sel["selected"],
            "vector": sel["vector"],
            "residual_model": str(res_path),
            "residual_model_sha256": cfg["model_sha256"],
        }

        if "sarc_residual" in args.methods:
            sarc_residual_ctrl = SARCInsertController(
                base_model=base_model,
                residual_model=residual_model,
                cem_params=compound_plan["params"],
                axis_options=compound_plan["axis_options"],
                cem_vector=sel["vector"],
                use_compensator=False,
                residual_scale=args.residual_scale,
            )
        if "sarc" in args.methods:
            sarc_full_ctrl = SARCInsertController(
                base_model=base_model,
                residual_model=residual_model,
                cem_params=compound_plan["params"],
                axis_options=compound_plan["axis_options"],
                cem_vector=sel["vector"],
                use_compensator=True,
                residual_scale=args.residual_scale,
            )

    return official, base_model, sarc_residual_ctrl, sarc_full_ctrl, cem_meta


def _pose6_to_mm_deg(pose6):
    p = np.asarray(pose6, dtype=np.float64)
    return [
        round(float(p[0] * 1000.0), 4),
        round(float(p[1] * 1000.0), 4),
        round(float(p[2] * 1000.0), 4),
        round(float(np.rad2deg(p[3])), 4),
        round(float(np.rad2deg(p[4])), 4),
        round(float(np.rad2deg(p[5])), 4),
    ]


def run_single_episode(
    env,
    method,
    episode_seed,
    official_models,
    base_model,
    sarc_residual_ctrl,
    sarc_full_ctrl,
    args,
):
    needle_init = env.reset_episode(seed=episode_seed)
    insert_step7, insert_budget, insert_step_label = resolve_insert_step_profile(
        method, env.base_step_size[14:21], args
    )
    step_budgets = {
        1: args.stage_max_steps,
        2: args.stage_max_steps,
        3: insert_budget,
        4: args.stage_max_steps,
        5: args.stage_max_steps,
    }

    stage_records = {}
    failed_at = None
    handoff_shift_applied = None

    for task_idx in (1, 2, 3, 4, 5):
        if task_idx == 3:
            env.set_stage_step_size(3, insert_step7)
        else:
            env.reset_step_sizes_to_base()

        try:
            obs = env.start_subtask(task_idx)

            if task_idx == 3 and args.regime == "handoff_shift":
                shift_rng = np.random.default_rng(int(episode_seed) + 777777)
                handoff_shift_applied = env.apply_handoff_shift(
                    shift_mm=args.handoff_shift_mm,
                    shift_deg=args.handoff_shift_deg,
                    rng=shift_rng,
                )
                obs = env.obs

            init_pos_mm, init_ang_deg = obs_goal_errors(
                obs,
                wrap_angle=env.fix_angle_cliff,
                include_dual_branch=env.fix_angle_cliff,
            )
            init_geo_deg = geodesic_angle_deg(obs["achieved_goal"][3:6], obs["desired_goal"][3:6])
            cur_rpy_deg = np.rad2deg(obs["achieved_goal"][3:6]).round(2).tolist()
            goal_rpy_deg = np.rad2deg(obs["desired_goal"][3:6]).round(2).tolist()
            raw_cur_rpy = (
                env.last_raw_current_rpy
                if env.last_raw_current_rpy is not None
                else env.psm_goal_list[env.psm_controller - 1][3:6]
            )
            raw_init_ang_deg = (
                float(np.rad2deg(np.linalg.norm(raw_cur_rpy - env.last_raw_goal_obs[3:6])))
                if env.last_raw_goal_obs is not None
                else init_ang_deg
            )
            init_landmarks = env.needle_landmark_distances_mm()

            insert_ctrl = None
            if task_idx == 3:
                if method == "sarc_residual":
                    insert_ctrl = sarc_residual_ctrl
                    insert_ctrl.reset(seed=episode_seed)
                elif method == "sarc":
                    insert_ctrl = sarc_full_ctrl
                    insert_ctrl.reset(seed=episode_seed)

            bias_sched, jump_sched = (
                build_insert_disturbance_schedule(args, episode_seed, step_budgets[3])
                if task_idx == 3
                else (None, None)
            )

            success = False
            steps_taken = 0
            jump_clipped = False
            step_size7 = env.current_step_size()
            step_size6 = step_size7[:6]

            prev_cmd_pose = env.current_pose_vec(psm_idx=env.psm_controller, source="command")
            prev_meas_pose = env.current_pose_vec(psm_idx=env.psm_controller, source="measured")
            cmd_path_length_mm = 0.0
            cmd_angular_travel_deg = 0.0
            meas_path_length_mm = 0.0
            meas_angular_travel_deg = 0.0

            for t in range(step_budgets[task_idx]):
                before_pose6 = (
                    env.current_pose_vec(psm_idx=2, source=args.feedback_source)
                    if task_idx == 3
                    else None
                )

                policy_command = None
                before_flat = None
                if task_idx == 3 and insert_ctrl is not None:
                    command, policy_command, _res, _base_act, before_flat = insert_ctrl.predict(obs)
                elif task_idx == 3 and method == "base705k":
                    command = np.asarray(
                        base_model.predict(obs, deterministic=True)[0], dtype=np.float32
                    ).reshape(7)
                    command[-1] = 0.0
                else:
                    command = np.asarray(
                        official_models[task_idx].predict(obs, deterministic=True)[0], dtype=np.float32
                    ).reshape(7)
                    command[-1] = 0.0

                disturbance_norm = None
                jump_native = None
                if task_idx == 3 and bias_sched is not None:
                    b = bias_sched[t]
                    j = jump_sched[t]
                    if np.any(b):
                        disturbance_norm = compute_insert_disturbance_norm(
                            b, step_size6, args.disturbance_scaling
                        )
                    if np.any(j):
                        jump_native = np.r_[j[:3] / 1000.0, np.deg2rad(j[3:])]

                obs, done, _executed, jump_applied = env.step_subtask(
                    command,
                    disturbance_norm=disturbance_norm,
                    jump_native=jump_native,
                )
                steps_taken += 1

                cur_cmd_pose = env.current_pose_vec(psm_idx=env.psm_controller, source="command")
                cur_meas_pose = env.current_pose_vec(psm_idx=env.psm_controller, source="measured")
                cmd_path_length_mm += float(np.linalg.norm((cur_cmd_pose - prev_cmd_pose)[:3]) * 1000.0)
                cmd_angular_travel_deg += geodesic_angle_deg(prev_cmd_pose[3:6], cur_cmd_pose[3:6])
                meas_path_length_mm += float(np.linalg.norm((cur_meas_pose - prev_meas_pose)[:3]) * 1000.0)
                meas_angular_travel_deg += geodesic_angle_deg(prev_meas_pose[3:6], cur_meas_pose[3:6])
                prev_cmd_pose = cur_cmd_pose
                prev_meas_pose = cur_meas_pose

                if jump_native is not None and np.any(jump_native):
                    if np.any(np.abs(jump_applied) + 1e-6 < np.abs(jump_native)):
                        jump_clipped = True

                if task_idx == 3 and insert_ctrl is not None:
                    after_pose6 = (
                        cur_cmd_pose.copy()
                        if args.feedback_source == "command"
                        else cur_meas_pose.copy()
                    )
                    if env.fix_angle_cliff:
                        after_pose6[3:6] = unwrap_rpy_near(before_pose6[3:6], after_pose6[3:6])
                    insert_ctrl.observe(
                        before_pose6=before_pose6,
                        after_pose6=after_pose6,
                        before_obs_flat=before_flat,
                        policy_command=policy_command,
                        sent_command=command,
                        step_size6=step_size6,
                        lower6=PSM2_ACTION_LIMS_LOW[:6],
                        upper6=PSM2_ACTION_LIMS_HIGH[:6],
                    )

                if done:
                    success = True
                    break

            final_pos_mm, final_ang_deg = obs_goal_errors(
                obs,
                wrap_angle=env.fix_angle_cliff,
                include_dual_branch=env.fix_angle_cliff,
            )
            final_geo_deg = geodesic_angle_deg(obs["achieved_goal"][3:6], obs["desired_goal"][3:6])
            final_landmarks = env.needle_landmark_distances_mm()
            cmd_pose = env.current_pose_vec(psm_idx=env.psm_controller, source="command")
            meas_pose = env.current_pose_vec(psm_idx=env.psm_controller, source="measured")
            cmd_vs_meas_pos_mm = float(np.linalg.norm((cmd_pose - meas_pose)[:3]) * 1000.0)
            cmd_vs_meas_ang_rad, _ = rpy_distance_rad(
                cmd_pose[3:6],
                meas_pose[3:6],
                wrap=env.fix_angle_cliff,
                include_dual_branch=env.fix_angle_cliff,
            )
            cmd_vs_meas_ang_deg = float(np.rad2deg(cmd_vs_meas_ang_rad))
            cmd_vs_meas_geo_deg = geodesic_angle_deg(cmd_pose[3:6], meas_pose[3:6])

            stage_records[STAGE_NAMES[task_idx]] = {
                "task_idx": task_idx,
                "success": success,
                "steps": steps_taken,
                "budget": step_budgets[task_idx],
                "step_size_trans_mm": round(float(step_size7[0] * 1000.0), 4),
                "step_size_angle_deg": round(float(np.rad2deg(step_size7[3])), 4),
                "step_size_jaw": round(float(step_size7[6]), 4),
                "cmd_path_length_mm": round(cmd_path_length_mm, 3),
                "cmd_angular_travel_deg": round(cmd_angular_travel_deg, 3),
                "meas_path_length_mm": round(meas_path_length_mm, 3),
                "meas_angular_travel_deg": round(meas_angular_travel_deg, 3),
                "init_pos_error_mm": round(init_pos_mm, 4),
                "init_angle_error_deg": round(init_ang_deg, 4),
                "init_geodesic_error_deg": round(init_geo_deg, 4),
                "raw_init_angle_error_deg": round(raw_init_ang_deg, 4),
                "init_current_rpy_deg": cur_rpy_deg,
                "init_goal_rpy_deg": goal_rpy_deg,
                "final_pos_error_mm": round(final_pos_mm, 4),
                "final_angle_error_deg": round(final_ang_deg, 4),
                "final_geodesic_error_deg": round(final_geo_deg, 4),
                "cmd_vs_measured_pos_mm": round(cmd_vs_meas_pos_mm, 4),
                "cmd_vs_measured_ang_deg": round(cmd_vs_meas_ang_deg, 4),
                "cmd_vs_measured_geodesic_deg": round(cmd_vs_meas_geo_deg, 4),
                "final_cmd_pose6_mm_deg": _pose6_to_mm_deg(cmd_pose),
                "final_meas_pose6_mm_deg": _pose6_to_mm_deg(meas_pose),
                "init_landmarks_mm": init_landmarks,
                "final_landmarks_mm": final_landmarks,
                "angle_cliff_events": dict(env.stage_angle_events),
                "jump_clipped": jump_clipped,
                "sarc_diagnostics": insert_ctrl.diagnostics() if insert_ctrl is not None else None,
            }
        finally:
            if task_idx == 3:
                env.reset_step_sizes_to_base()

        if success:
            env.finalize_subtask(task_idx)
        else:
            failed_at = STAGE_NAMES[task_idx]
            break

    return {
        "method": method,
        "seed": int(episode_seed),
        "insert_step_profile": insert_step_label,
        "needle_init": needle_init,
        "handoff_shift_applied": handoff_shift_applied,
        "full_success": failed_at is None,
        "failed_at": failed_at,
        "stages": stage_records,
    }


def _mean_or_none(values, digits=2):
    clean = [float(v) for v in values if v is not None]
    if not clean:
        return None
    return round(float(np.mean(clean)), digits)


def summarize_results(episodes, methods):
    summary = {}
    for m in methods:
        rows = [e for e in episodes if e["method"] == m]
        n = len(rows)
        if n == 0:
            continue

        def _cum_reached_ok(stage_num):
            names = [STAGE_NAMES[i] for i in range(1, stage_num + 1)]
            return sum(
                1 for e in rows if all(e["stages"].get(nm, {}).get("success", False) for nm in names)
            )

        c1 = _cum_reached_ok(1)
        c2 = _cum_reached_ok(2)
        c3 = _cum_reached_ok(3)
        c4 = _cum_reached_ok(4)
        c5 = _cum_reached_ok(5)

        insert_entered = [e["stages"]["Insert"] for e in rows if "Insert" in e["stages"]]
        insert_ok = [s for s in insert_entered if s["success"]]

        angle_totals = {
            "init_goal_unwraps": 0,
            "init_pair_recenters": 0,
            "step_goal_unwraps": 0,
            "step_pair_recenters": 0,
            "dual_branch_criteria_hits": 0,
        }
        for e in rows:
            for st in e["stages"].values():
                ev = st.get("angle_cliff_events") or {}
                for k in angle_totals:
                    angle_totals[k] += int(ev.get(k, 0))

        insert_step_label = (
            rows[0].get("insert_step_profile")
            or (
                f"{insert_entered[0].get('step_size_trans_mm')}mm/"
                f"{insert_entered[0].get('step_size_angle_deg')}deg"
                if insert_entered
                else "N/A"
            )
        )

        summary[m] = {
            "episodes": n,
            "insert_step_profile": insert_step_label,
            "cumulative": {
                "Approach": f"{c1}/{n} ({100.0 * c1 / n:.1f}%)",
                "Approach->Place": f"{c2}/{n} ({100.0 * c2 / n:.1f}%)",
                "Approach->Insert": f"{c3}/{n} ({100.0 * c3 / n:.1f}%)",
                "Approach->Regrasp": f"{c4}/{n} ({100.0 * c4 / n:.1f}%)",
                "Approach->Pullout": f"{c5}/{n} ({100.0 * c5 / n:.1f}%)",
            },
            "conditional": {
                "P(Insert|Place)": f"{c3}/{c2} ({100.0 * c3 / c2:.1f}%)" if c2 else "N/A",
                "P(Regrasp|Insert)": f"{c4}/{c3} ({100.0 * c4 / c3:.1f}%)" if c3 else "N/A",
                "P(Pullout|Insert)": f"{c5}/{c3} ({100.0 * c5 / c3:.1f}%)" if c3 else "N/A",
            },
            "insert_mean_init_pos_mm": _mean_or_none(
                [s["init_pos_error_mm"] for s in insert_entered], 3
            ),
            "insert_mean_init_ang_deg": _mean_or_none(
                [s["init_angle_error_deg"] for s in insert_entered], 3
            ),
            "insert_mean_steps_success": _mean_or_none([s["steps"] for s in insert_ok], 2),
            "insert_mean_cmd_path_mm_success": _mean_or_none(
                [s.get("cmd_path_length_mm") for s in insert_ok], 2
            ),
            "insert_mean_meas_path_mm_success": _mean_or_none(
                [s.get("meas_path_length_mm") for s in insert_ok], 2
            ),
            "insert_mean_cmd_ang_travel_deg_success": _mean_or_none(
                [s.get("cmd_angular_travel_deg") for s in insert_ok], 2
            ),
            "insert_mean_tracking_pos_mm_success": _mean_or_none(
                [s.get("cmd_vs_measured_pos_mm") for s in insert_ok], 2
            ),
            "insert_mean_tracking_geo_deg_success": _mean_or_none(
                [s.get("cmd_vs_measured_geodesic_deg") for s in insert_ok], 2
            ),
            "insert_mean_needle_front_to_exit1_mm_success": _mean_or_none(
                [
                    (s.get("final_landmarks_mm") or {}).get("needle_front110_to_exit1_mm")
                    for s in insert_ok
                ],
                2,
            ),
            "angle_cliff_events_total": angle_totals,
        }
    return summary


def format_markdown_report(meta, summary):
    lines = [
        "# Five-Stage Suturing Error-Cascading Evaluation Report",
        "",
        f"- Timestamp (UTC): `{meta['timestamp_utc']}`",
        f"- Regime: `{meta['regime']}`",
        f"- Insert step-size mode: `{meta.get('insert_step_mode', 'native')}` "
        f"(official Insert=`{meta.get('official_insert_step_mm', OFFICIAL_NATIVE_INSERT_STEP_MM)} mm / "
        f"{meta.get('official_insert_step_deg', OFFICIAL_NATIVE_INSERT_STEP_DEG)} deg`; "
        f"stages 1,2,4,5 unified from `high_level_step_size.txt`)",
        f"- Disturbance scaling: `{meta.get('disturbance_scaling', 'physical')}`",
        f"- Angle-cliff protection: `{meta.get('fix_angle_cliff', True)}` "
        f"(hysteresis=`{meta.get('angle_reunwrap_hysteresis_deg', 5.0)} deg`)",
        f"- Feedback source (`Insert` estimator): `{meta['feedback_source']}`",
        f"- Episodes per method: `{meta['episodes']}` (seeds `{meta['seeds'][0]}..{meta['seeds'][-1]}`)",
        f"- Stage step budgets: other=`{meta['stage_max_steps']}`, Insert=`{meta['insert_max_steps']}`"
        + (
            f" (official Insert=`{meta['official_insert_max_steps']}`)"
            if meta.get("official_insert_max_steps") is not None
            else ""
        ),
        "",
        "## Cumulative Multi-Stage Success Rates",
        "",
        "| Method | Insert Step | Approach | -> Place | -> Insert | -> Regrasp | -> Pullout (Full) |",
        "|---|---|---|---|---|---|---|",
    ]
    for m, s in summary.items():
        c = s["cumulative"]
        lines.append(
            f"| `{m}` | `{s.get('insert_step_profile', 'N/A')}` | {c['Approach']} | {c['Approach->Place']} "
            f"| {c['Approach->Insert']} | {c['Approach->Regrasp']} | {c['Approach->Pullout']} |"
        )

    lines.extend(
        [
            "",
            "## Conditional Cascading & Fair Cross-Step-Size Insert Metrics",
            "",
            "| Method | P(Insert \\| Place) | P(Regrasp \\| Insert) | P(Pullout \\| Insert) | "
            "Insert Steps (ok) | Cmd Path (mm) | Meas Path (mm) | Cmd/Meas Gap (mm / geo deg) | Needle->Exit1 (mm) |",
            "|---|---|---|---|---|---|---|---|---|",
        ]
    )
    for m, s in summary.items():
        cd = s["conditional"]
        gap_str = (
            f"{s['insert_mean_tracking_pos_mm_success']} / {s['insert_mean_tracking_geo_deg_success']}"
            if s.get("insert_mean_tracking_pos_mm_success") is not None
            else "N/A"
        )
        lines.append(
            f"| `{m}` | {cd['P(Insert|Place)']} | {cd['P(Regrasp|Insert)']} | {cd['P(Pullout|Insert)']} "
            f"| {s['insert_mean_steps_success']} | {s.get('insert_mean_cmd_path_mm_success')} "
            f"| {s.get('insert_mean_meas_path_mm_success')} | {gap_str} "
            f"| {s.get('insert_mean_needle_front_to_exit1_mm_success')} |"
        )

    lines.extend(
        [
            "",
            "## Angle-Cliff Protection Events (Across All Stages)",
            "",
            "| Method | Init Goal Unwraps | Init Pair Recenters | Mid-Stage Goal Unwraps | Mid-Stage Pair Recenters | Dual-Branch Criteria Hits |",
            "|---|---|---|---|---|---|",
        ]
    )
    for m, s in summary.items():
        ev = s.get("angle_cliff_events_total") or {}
        lines.append(
            f"| `{m}` | {ev.get('init_goal_unwraps', 0)} | {ev.get('init_pair_recenters', 0)} "
            f"| {ev.get('step_goal_unwraps', 0)} | {ev.get('step_pair_recenters', 0)} "
            f"| {ev.get('dual_branch_criteria_hits', 0)} |"
        )
    lines.append("")
    return "\n".join(lines)


def parse_args(argv=None):
    p = argparse.ArgumentParser(
        description="Paired 5-stage SurgicAI suturing evaluation for error cascading (Baseline vs SARC)."
    )
    p.add_argument(
        "--methods",
        nargs="+",
        default=["official", "base705k", "sarc_residual", "sarc"],
        choices=VALID_METHODS,
        help="Methods to compare on identical episode seeds.",
    )
    p.add_argument("--episodes", type=int, default=10, help="Number of paired episodes per method.")
    p.add_argument("--seed-start", type=int, default=1000, help="Starting random seed for episodes.")
    p.add_argument(
        "--regime",
        choices=("natural", "handoff_shift", "insert_disturbance"),
        default="natural",
        help="Cascading test regime.",
    )
    p.add_argument(
        "--feedback-source",
        choices=("command", "measured"),
        default="command",
        help="Pose feedback fed to SARC HybridCompensator.observe() during Insert.",
    )
    p.add_argument("--stage-max-steps", type=int, default=500, help="Max steps for stages 1,2,4,5.")
    p.add_argument("--insert-max-steps", type=int, default=434, help="Max steps for stage 3 (Insert).")
    p.add_argument(
        "--official-insert-max-steps",
        type=int,
        default=None,
        help="Optional separate Insert step budget for 'official' in native mode (defaults to --insert-max-steps).",
    )
    p.add_argument("--step-sleep", type=float, default=0.01, help="Sleep seconds per AMBF control step.")
    p.add_argument(
        "--no-clip-psm2-insert",
        action="store_true",
        help="Disable PSM2 workspace clipping during Insert.",
    )

    # Angle-cliff protection (enabled by default; no retraining required)
    angle_grp = p.add_mutually_exclusive_group()
    angle_grp.add_argument(
        "--fix-angle-cliff",
        dest="fix_angle_cliff",
        action="store_true",
        help="Enable continuous RPY unwrap, canonical recentering, dual-branch criteria, and measured_cp unwrap (default: enabled).",
    )
    angle_grp.add_argument(
        "--no-fix-angle-cliff",
        dest="fix_angle_cliff",
        action="store_false",
        help="Disable angle-cliff protection (for raw upstream reproduction/ablation).",
    )
    p.set_defaults(fix_angle_cliff=True)
    p.add_argument(
        "--unwrap-goal-rpy",
        action="store_true",
        help="Backwards-compatible alias for --fix-angle-cliff (already enabled by default).",
    )
    p.add_argument(
        "--angle-reunwrap-hysteresis-deg",
        type=float,
        default=5.0,
        help="Hysteresis margin (deg) past +-180 deg before mid-stage continuous RPY re-unwrap.",
    )

    # Fair per-method Insert step-size handling
    p.add_argument(
        "--insert-step-mode",
        choices=("native", "unified"),
        default="native",
        help=(
            "'native' (default): each method runs Stage 3 Insert at its own trained native step size "
            "(official=1.0mm/3.0deg, base705k/sarc=0.2mm/2.0deg), while Stages 1,2,4,5 use identical unified step sizes; "
            "'unified': all methods share the same Insert step size from high_level_step_size.txt."
        ),
    )
    p.add_argument(
        "--official-insert-step-mm",
        type=float,
        default=OFFICIAL_NATIVE_INSERT_STEP_MM,
        help="Native Insert translation step (mm) for 'official' when --insert-step-mode=native.",
    )
    p.add_argument(
        "--official-insert-step-deg",
        type=float,
        default=OFFICIAL_NATIVE_INSERT_STEP_DEG,
        help="Native Insert rotation step (deg) for 'official' when --insert-step-mode=native.",
    )
    p.add_argument(
        "--disturbance-scaling",
        choices=("physical", "normalized"),
        default="physical",
        help=(
            "'physical' (default): inject identical mm/step and deg/step bias regardless of step size; "
            "'normalized': scale Insert bias proportionally to each method's Insert step size (equal action-authority ratio)."
        ),
    )

    # Threshold & step-size overrides & Mode 2 (handoff_shift) options
    p.add_argument("--uniform-step-mm", type=float, default=None, help="Override base translation step size (mm) for all 5 stages.")
    p.add_argument("--uniform-step-deg", type=float, default=None, help="Override base rotation step size (deg) for all 5 stages.")
    p.add_argument("--insert-step-mm", type=float, default=None, help="Override base Insert translation step size (mm).")
    p.add_argument("--insert-step-deg", type=float, default=None, help="Override base Insert rotation step size (deg).")
    p.add_argument("--approach-trans-mm", type=float, default=None, help="Override Approach translation threshold (mm).")
    p.add_argument("--approach-angle-deg", type=float, default=None, help="Override Approach angle threshold (deg).")
    p.add_argument("--place-trans-mm", type=float, default=None, help="Override Place translation threshold (mm).")
    p.add_argument("--place-angle-deg", type=float, default=None, help="Override Place angle threshold (deg).")
    p.add_argument("--insert-trans-mm", type=float, default=None, help="Override Insert translation threshold (mm).")
    p.add_argument("--insert-angle-deg", type=float, default=None, help="Override Insert angle threshold (deg).")
    p.add_argument("--pullout-trans-mm", type=float, default=None, help="Override Pullout translation threshold (mm).")
    p.add_argument("--pullout-angle-deg", type=float, default=None, help="Override Pullout angle threshold (deg).")
    p.add_argument("--handoff-shift-mm", type=float, default=0.0, help="Inject 3-axis translation shift (mm) before Insert.")
    p.add_argument("--handoff-shift-deg", type=float, default=0.0, help="Inject 3-axis rotation shift (deg) before Insert.")

    # Mode 3 (insert_disturbance) options
    p.add_argument("--insert-bias-mm", type=float, default=0.0, help="Persistent Insert translation bias (mm/step/axis).")
    p.add_argument("--insert-bias-deg", type=float, default=0.0, help="Persistent Insert rotation bias (deg/step/axis).")
    p.add_argument("--insert-bias-onset", type=int, default=0, help="Step onset for persistent Insert bias.")
    p.add_argument(
        "--compound-pattern",
        type=str,
        default=None,
        help="Optional TrainingLab compound pattern name (e.g. persistent_rotation, combined_static, combined_flip).",
    )
    p.add_argument(
        "--compound-level",
        choices=tuple(COMPOUND_LEVELS.keys()),
        default="anchor",
        help="Compound disturbance intensity level.",
    )

    # Paths & SARC model overrides
    p.add_argument("--base-model", type=str, default=str(DEFAULT_BASE_MODEL))
    p.add_argument("--cem-study", type=str, default=str(DEFAULT_CEM_STUDY))
    p.add_argument("--residual-scale", type=float, default=1.0)
    p.add_argument("--output-dir", type=str, default=None, help="Output folder for results.json and REPORT.md.")
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    fix_angle_cliff = bool(args.fix_angle_cliff or args.unwrap_goal_rpy)
    timestamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_dir = (
        Path(args.output_dir)
        if args.output_dir
        else DEFAULT_OUTPUT_ROOT / f"{timestamp}_{args.regime}_{args.insert_step_mode}"
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    official_models, base_model, sarc_res_ctrl, sarc_full_ctrl, cem_meta = load_models_and_sarc(args)
    env = MultiStageSuturingEnv(
        approach_trans_mm=args.approach_trans_mm,
        approach_angle_deg=args.approach_angle_deg,
        place_trans_mm=args.place_trans_mm,
        place_angle_deg=args.place_angle_deg,
        insert_trans_mm=args.insert_trans_mm,
        insert_angle_deg=args.insert_angle_deg,
        pullout_trans_mm=args.pullout_trans_mm,
        pullout_angle_deg=args.pullout_angle_deg,
        uniform_step_mm=args.uniform_step_mm,
        uniform_step_deg=args.uniform_step_deg,
        insert_step_mm=args.insert_step_mm,
        insert_step_deg=args.insert_step_deg,
        step_sleep=args.step_sleep,
        clip_psm2_insert=not args.no_clip_psm2_insert,
        unwrap_goal_rpy_enabled=args.unwrap_goal_rpy,
        fix_angle_cliff=fix_angle_cliff,
        angle_reunwrap_hysteresis_deg=args.angle_reunwrap_hysteresis_deg,
    )

    seeds = [args.seed_start + i for i in range(args.episodes)]
    meta = {
        "timestamp_utc": timestamp,
        "methods": list(args.methods),
        "regime": args.regime,
        "insert_step_mode": args.insert_step_mode,
        "official_insert_step_mm": args.official_insert_step_mm,
        "official_insert_step_deg": args.official_insert_step_deg,
        "official_insert_max_steps": args.official_insert_max_steps,
        "disturbance_scaling": args.disturbance_scaling,
        "fix_angle_cliff": fix_angle_cliff,
        "unwrap_goal_rpy": fix_angle_cliff,
        "angle_reunwrap_hysteresis_deg": args.angle_reunwrap_hysteresis_deg,
        "feedback_source": args.feedback_source,
        "episodes": args.episodes,
        "seeds": seeds,
        "stage_max_steps": args.stage_max_steps,
        "insert_max_steps": args.insert_max_steps,
        "handoff_shift_mm": args.handoff_shift_mm,
        "handoff_shift_deg": args.handoff_shift_deg,
        "approach_trans_mm": args.approach_trans_mm,
        "approach_angle_deg": args.approach_angle_deg,
        "place_trans_mm": args.place_trans_mm,
        "place_angle_deg": args.place_angle_deg,
        "insert_trans_mm": args.insert_trans_mm,
        "insert_angle_deg": args.insert_angle_deg,
        "pullout_trans_mm": args.pullout_trans_mm,
        "pullout_angle_deg": args.pullout_angle_deg,
        "uniform_step_mm": args.uniform_step_mm,
        "uniform_step_deg": args.uniform_step_deg,
        "insert_step_mm": args.insert_step_mm,
        "insert_step_deg": args.insert_step_deg,
        "insert_bias_mm": args.insert_bias_mm,
        "insert_bias_deg": args.insert_bias_deg,
        "compound_pattern": args.compound_pattern,
        "compound_level": args.compound_level,
        "official_models": {k: str(v) for k, v in OFFICIAL_MODELS.items()},
        "base_model": args.base_model,
        "cem_meta": cem_meta,
    }

    episodes = []
    for ep_idx, seed in enumerate(seeds):
        # Alternate execution order across episodes to neutralize any simulator drift
        order = list(args.methods)
        if ep_idx % 2 == 1:
            order.reverse()
        for method in order:
            print(
                f"[Episode {ep_idx + 1}/{len(seeds)} | seed={seed} | method={method}] starting...",
                flush=True,
            )
            record = run_single_episode(
                env=env,
                method=method,
                episode_seed=seed,
                official_models=official_models,
                base_model=base_model,
                sarc_residual_ctrl=sarc_res_ctrl,
                sarc_full_ctrl=sarc_full_ctrl,
                args=args,
            )
            episodes.append(record)
            status = "FULL_SUCCESS" if record["full_success"] else f"FAILED_AT_{record['failed_at']}"
            print(
                f"  -> {status} | stages={ {k: v['success'] for k, v in record['stages'].items()} }",
                flush=True,
            )

            # Persist incremental progress after every episode
            summary = summarize_results(episodes, args.methods)
            (out_dir / "results.json").write_text(
                json.dumps({"meta": meta, "summary": summary, "episodes": episodes}, indent=2),
                encoding="utf-8",
            )
            (out_dir / "REPORT.md").write_text(
                format_markdown_report(meta, summary), encoding="utf-8"
            )

    summary = summarize_results(episodes, args.methods)
    report_md = format_markdown_report(meta, summary)
    print("\n" + report_md)
    print(f"Saved results to: {out_dir}")


if __name__ == "__main__":
    main()
