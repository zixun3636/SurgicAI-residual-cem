"""Pure-Python offline unit tests for eval_multistage_cascade.py.

Verifies angle-cliff protection (without retraining), per-method native Insert
step-size switching with unified Stages 1/2/4/5 restoration, disturbance
scaling, and report/summary generation — without launching AMBF or ROS.
"""
import importlib.util
from pathlib import Path
import unittest
import numpy as np


MODULE_PATH = Path(__file__).resolve().parents[1] / "eval_multistage_cascade.py"
SPEC = importlib.util.spec_from_file_location("eval_multistage_cascade", MODULE_PATH)
MOD = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MOD)


class TestAngleCliffFixes(unittest.TestCase):
    def test_reconcile_rpy_pair_preserves_rotation_matrices_and_removes_360_cliff(self):
        # Current yaw=+175 deg, goal yaw=-175 deg -> raw diff is -350 deg, true diff is +10 deg
        cur = np.array([0.0, 0.0, 0.0, np.deg2rad(-230.0), np.deg2rad(-10.0), np.deg2rad(175.0), 0.0], dtype=np.float32)
        goal = np.array([0.0, 0.0, 0.0, np.deg2rad(-232.0), np.deg2rad(-12.0), np.deg2rad(-175.0), 0.0], dtype=np.float32)

        new_cur, new_goal, g_unwrapped, _ = MOD.reconcile_rpy_pair(cur, goal, hysteresis_rad=0.0, recenter_pair=True)
        self.assertTrue(g_unwrapped)
        # Rotation matrices must be identical to machine precision
        np.testing.assert_allclose(MOD.rpy_to_rotmat(cur[3:6]), MOD.rpy_to_rotmat(new_cur[3:6]), atol=1e-5)
        np.testing.assert_allclose(MOD.rpy_to_rotmat(goal[3:6]), MOD.rpy_to_rotmat(new_goal[3:6]), atol=1e-5)
        # Yaw difference must be +10 deg, not -350 deg
        self.assertAlmostEqual(np.rad2deg(new_goal[5] - new_cur[5]), 10.0, places=3)

    def test_pullout_runaway_windup_prevented(self):
        # Reproduce the Pullout runaway from 20261213T112446Z / 144303Z:
        # cur yaw=+134 deg, goal yaw=-4 deg; if policy pushes +yaw past +180 deg,
        # continuous reconcile must wrap and recenter instead of winding to +1567 deg.
        cur = np.array([0.0, 0.0, 0.0, np.deg2rad(-198.6), np.deg2rad(-47.8), np.deg2rad(134.0), 0.0], dtype=np.float32)
        goal = np.array([0.0, 0.0, 0.0, np.deg2rad(-131.5), np.deg2rad(-57.5), np.deg2rad(-4.1), 0.0], dtype=np.float32)
        hyst = np.deg2rad(5.0)
        unwraps = 0
        recenters = 0
        for _ in range(120):
            cur[5] += np.deg2rad(3.0)
            cur, goal, gu, pr = MOD.reconcile_rpy_pair(cur, goal, hysteresis_rad=hyst, recenter_pair=True)
            unwraps += int(gu)
            recenters += int(pr)
            # Axis difference must never blow up past 185 deg + one step
            self.assertLessEqual(abs(np.rad2deg(goal[5] - cur[5])), 188.0)
            # Absolute yaw stays bounded near canonical domain, never reaching 460/1567 deg
            self.assertLessEqual(abs(np.rad2deg(cur[5])), 270.0)
        self.assertGreater(unwraps, 0)
        self.assertGreater(recenters, 0)

    def test_dual_euler_branch_recognized_as_zero_error(self):
        # Exact dual representation of RPY(r, p, y) is (r + pi, pi - p, y + pi)
        a = np.deg2rad([-247.75, -76.70, 165.84])
        b_dual = np.deg2rad([-247.75 + 180.0, 180.0 - (-76.70), 165.84 + 180.0])
        np.testing.assert_allclose(MOD.rpy_to_rotmat(a), MOD.rpy_to_rotmat(b_dual), atol=1e-12)
        self.assertAlmostEqual(MOD.geodesic_angle_deg(a, b_dual), 0.0, places=5)
        dist_rad, used_dual = MOD.rpy_distance_rad(a, b_dual, wrap=True, include_dual_branch=True)
        self.assertTrue(used_dual)
        self.assertAlmostEqual(dist_rad, 0.0, places=6)

    def test_measured_cp_unwrap_across_pi_boundary(self):
        before = np.deg2rad([-240.0, -10.0, 179.0])
        after_wrapped = np.deg2rad([-240.5, -10.2, -179.0])  # moved +2 deg across +180/-180
        after_fixed = MOD.unwrap_rpy_near(before, after_wrapped)
        self.assertAlmostEqual(np.rad2deg(after_fixed[2] - before[2]), 2.0, places=4)


class TestStepSizeAndDisturbancePolicy(unittest.TestCase):
    def test_native_insert_step_profiles(self):
        args = MOD.parse_args(["--insert-step-mode", "native"])
        base_insert = np.array(
            [0.0002, 0.0002, 0.0002, np.deg2rad(2.0), np.deg2rad(2.0), np.deg2rad(2.0), 0.02],
            dtype=np.float32,
        )
        step_off, budget_off, label_off = MOD.resolve_insert_step_profile("official", base_insert, args)
        self.assertAlmostEqual(step_off[0] * 1000.0, 1.0, places=5)
        self.assertAlmostEqual(np.rad2deg(step_off[3]), 3.0, places=5)
        self.assertAlmostEqual(step_off[6], 0.05, places=5)
        self.assertEqual(budget_off, 434)
        self.assertIn("native(1mm/3deg)", label_off)

        for m in ("base705k", "sarc_residual", "sarc"):
            step_m, budget_m, label_m = MOD.resolve_insert_step_profile(m, base_insert, args)
            np.testing.assert_allclose(step_m, base_insert, atol=1e-6)
            self.assertEqual(budget_m, 434)
            self.assertIn("native(0.2mm/2deg)", label_m)

    def test_unified_insert_step_profiles(self):
        args = MOD.parse_args(["--insert-step-mode", "unified"])
        base_insert = np.array(
            [0.0002, 0.0002, 0.0002, np.deg2rad(2.0), np.deg2rad(2.0), np.deg2rad(2.0), 0.02],
            dtype=np.float32,
        )
        step_off, _, label_off = MOD.resolve_insert_step_profile("official", base_insert, args)
        np.testing.assert_allclose(step_off, base_insert, atol=1e-6)
        self.assertIn("unified(0.2mm/2deg)", label_off)

    def test_disturbance_scaling_physical_vs_normalized(self):
        bias_human = np.array([0.0, 0.0, 0.0, 2.5, 2.5, 2.5])
        official_step6 = np.array([0.001, 0.001, 0.001, np.deg2rad(3.0), np.deg2rad(3.0), np.deg2rad(3.0)])
        sarc_step6 = np.array([0.0002, 0.0002, 0.0002, np.deg2rad(2.0), np.deg2rad(2.0), np.deg2rad(2.0)])

        phys_off = MOD.compute_insert_disturbance_norm(bias_human, official_step6, "physical")
        phys_sarc = MOD.compute_insert_disturbance_norm(bias_human, sarc_step6, "physical")
        self.assertAlmostEqual(phys_off[3], 2.5 / 3.0, places=6)
        self.assertAlmostEqual(phys_sarc[3], 2.5 / 2.0, places=6)

        norm_off = MOD.compute_insert_disturbance_norm(bias_human, official_step6, "normalized")
        norm_sarc = MOD.compute_insert_disturbance_norm(bias_human, sarc_step6, "normalized")
        np.testing.assert_allclose(norm_off, norm_sarc, atol=1e-9)
        self.assertAlmostEqual(norm_off[3], 1.25, places=6)

    def test_summary_and_markdown_report(self):
        def _stage(idx, ok=True, steps=50, path=25.0):
            return {
                "task_idx": idx,
                "success": ok,
                "steps": steps,
                "step_size_trans_mm": 1.0 if idx == 3 else 0.5,
                "step_size_angle_deg": 3.0 if idx == 3 else 2.0,
                "cmd_path_length_mm": path,
                "meas_path_length_mm": path * 0.95,
                "cmd_angular_travel_deg": 120.0,
                "init_pos_error_mm": 20.0,
                "init_angle_error_deg": 140.0,
                "cmd_vs_measured_pos_mm": 2.5,
                "cmd_vs_measured_geodesic_deg": 10.0,
                "final_landmarks_mm": {"needle_front110_to_exit1_mm": 4.2},
                "angle_cliff_events": {
                    "init_goal_unwraps": 1 if idx == 5 else 0,
                    "init_pair_recenters": 0,
                    "step_goal_unwraps": 0,
                    "step_pair_recenters": 0,
                    "dual_branch_criteria_hits": 0,
                },
            }

        episodes = [
            {
                "method": "official",
                "seed": 1000,
                "insert_step_profile": "native(1mm/3deg)",
                "full_success": True,
                "failed_at": None,
                "stages": {MOD.STAGE_NAMES[i]: _stage(i) for i in range(1, 6)},
            },
            {
                "method": "sarc",
                "seed": 1000,
                "insert_step_profile": "native(0.2mm/2deg)",
                "full_success": True,
                "failed_at": None,
                "stages": {MOD.STAGE_NAMES[i]: _stage(i, steps=60, path=22.0) for i in range(1, 6)},
            },
        ]
        summary = MOD.summarize_results(episodes, ["official", "sarc"])
        self.assertEqual(summary["official"]["insert_mean_cmd_path_mm_success"], 25.0)
        self.assertEqual(summary["sarc"]["insert_mean_cmd_path_mm_success"], 22.0)
        self.assertEqual(summary["official"]["angle_cliff_events_total"]["init_goal_unwraps"], 1)

        meta = {
            "timestamp_utc": "20261217T070000Z",
            "regime": "natural",
            "insert_step_mode": "native",
            "official_insert_step_mm": 1.0,
            "official_insert_step_deg": 3.0,
            "disturbance_scaling": "physical",
            "fix_angle_cliff": True,
            "angle_reunwrap_hysteresis_deg": 5.0,
            "feedback_source": "command",
            "episodes": 1,
            "seeds": [1000],
            "stage_max_steps": 500,
            "insert_max_steps": 434,
        }
        md = MOD.format_markdown_report(meta, summary)
        self.assertIn("native(1mm/3deg)", md)
        self.assertIn("native(0.2mm/2deg)", md)
        self.assertIn("Cmd Path (mm)", md)
        self.assertIn("Angle-Cliff Protection Events", md)


if __name__ == "__main__":
    unittest.main()
