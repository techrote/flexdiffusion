"""Executable authoring contracts; no model, torch or GPU runtime is required."""

import json
import math
import os
from pathlib import Path
import subprocess
import sys
import unittest

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "ui"))
from easydiffusion.trajectory_program import (
    MAX_MASK_CELLS, SpatialMask, TrajectoryBranch, TrajectoryCurve,
    TrajectoryProgram, constant_curve, update_progress,
)


def curve(*pairs, interpolation="linear"):
    return {"interpolation": interpolation, "points": [{"at": at, "value": value} for at, value in pairs]}


class CurveTests(unittest.TestCase):
    def test_linear_values_and_exact_authored_endpoints(self):
        c = TrajectoryCurve(**curve((0, 0), (0.5, 1), (1, 0.25)))
        self.assertEqual([c.value(i, 5) for i in range(1, 6)], [0, 0.5, 1, 0.625, 0.25])

    def test_nearest_endpoint_hold_and_single_point(self):
        c = TrajectoryCurve(**curve((0.25, 2), (0.75, 4)))
        self.assertEqual([c.at_progress(i / 4) for i in range(5)], [2, 2, 3, 4, 4])
        self.assertEqual([constant_curve(3).at_progress(i / 10) for i in range(11)], [3] * 11)

    def test_hold_changes_at_the_exact_knot(self):
        c = TrajectoryCurve(**curve((0, 0), (0.5, 1), (1, 0.25), interpolation="hold"))
        self.assertEqual([c.at_progress(p) for p in [0, 0.4999, 0.5, 0.9999, 1]], [0, 0, 1, 1, 0.25])

    def test_smoothstep_values_and_zero_endpoint_slopes(self):
        c = TrajectoryCurve(**curve((0, 0), (1, 1), interpolation="smoothstep"))
        self.assertEqual([c.at_progress(p) for p in [0, 0.25, 0.5, 0.75, 1]], [0, 0.15625, 0.5, 0.84375, 1])
        epsilon = 1e-6
        self.assertLess(c.at_progress(epsilon) / epsilon, 4e-6)
        self.assertLess((1 - c.at_progress(1 - epsilon)) / epsilon, 4e-6)

    def test_interpolation_never_overshoots_bounds(self):
        for interpolation in ["hold", "linear", "smoothstep"]:
            c = TrajectoryCurve(**curve((0.1, 0.2), (0.4, 0.9), (0.7, 0.1), (0.9, 0.5), interpolation=interpolation))
            self.assertTrue(all(0.1 <= c.at_progress(i / 1000) <= 0.9 for i in range(1001)))

    def test_progress_uses_actual_update_count_and_single_step_zero(self):
        self.assertEqual(update_progress(1, 1), 0)
        self.assertEqual(update_progress(1, 30), 0)
        self.assertEqual(update_progress(30, 30), 1)
        self.assertEqual(update_progress(16, 31), 0.5)
        self.assertNotEqual(update_progress(16, 30), 0.5)
        for update, steps in [(0, 20), (21, 20), (1, 0), (1, 1001), (True, 20), (1, 20.0)]:
            with self.subTest(update=update, steps=steps), self.assertRaises(ValueError):
                update_progress(update, steps)

    def test_nonfinite_coercions_unsorted_and_duplicate_knots_refused(self):
        invalid = [
            {"points": []}, curve((0.5, 1), (0.5, 0)), curve((0.8, 1), (0.2, 0)),
            curve((-0.1, 1)), curve((1.1, 1)), curve((0, math.nan)), curve((0, math.inf)),
            curve((True, 1)), curve((0, False)), curve((0, "0.25")), curve((0, 10 ** 1000)),
            {"points": [{"at": 0, "value": 0, "easing": "cubic"}]}, {"points": "0:1"},
            curve(*[(i / 32, 0) for i in range(33)]),
        ]
        for item in invalid:
            with self.subTest(item=item), self.assertRaises(ValueError):
                TrajectoryCurve(**item)


class ProgramTests(unittest.TestCase):
    def test_default_off_single_path_has_no_effectful_controls(self):
        p = TrajectoryProgram()
        self.assertFalse(p.enabled)
        self.assertIsNone(p.branch)
        self.assertEqual(p.solver_at(1), "euler")
        self.assertEqual(p.value("churn", 1, 30), 0)
        self.assertEqual(p.value("noise_scale", 1, 30), 1)
        self.assertEqual(p.value("exchange", 1, 30), 0)
        p.validate_render("unsupported", 0, classic=False, txt2img=False)

    def test_json_roundtrip_keeps_complete_canonical_identity(self):
        examples = [TrajectoryProgram(), TrajectoryProgram(enabled=True, branch={"after_step": 7}),
                    TrajectoryProgram(enabled=True, name="Contour Δ", noise_memory=0.25,
                                      churn=curve((0, 0), (0.5, 2), (1, 0)))]
        for p in examples:
            restored = TrajectoryProgram.from_dict(json.loads(p.canonical_json()))
            self.assertEqual(restored, p)
            self.assertEqual(restored.canonical_json(), p.canonical_json())
            self.assertEqual(restored.fingerprint(), p.fingerprint())
            self.assertIsInstance(restored.to_dict()["handoffs"], list)
            self.assertEqual(len(p.fingerprint()), 64)

    def test_fingerprint_records_recipe_change_and_is_independent_of_input_order(self):
        a = {"enabled": True, "noise_seed": 123, "name": "Same"}
        b = {"name": "Same", "noise_seed": 123, "enabled": True}
        self.assertEqual(TrajectoryProgram(**a).fingerprint(), TrajectoryProgram(**b).fingerprint())
        b["noise_seed"] = 124
        self.assertNotEqual(TrajectoryProgram(**a).fingerprint(), TrajectoryProgram(**b).fingerprint())

    def test_unknown_or_incompatible_structures_are_not_silently_discarded(self):
        invalid = [
            {"version": 2}, {"version": True}, {"version": 1.0}, {"enabled": 1}, {"enabled": "true"},
            {"solver": "plms"}, {"solver": "ddim"}, {"schedule": [1, 0]},
            {"sigma_family": "vp"}, {"history": [0]}, {"latent_path": "old.safetensors"},
            {"name": ""}, {"name": "  "}, {"name": "x" * 81}, {"name": 123},
            {"branch": {"after_step": 5, "history": []}},
        ]
        for item in invalid:
            with self.subTest(item=item), self.assertRaises(ValueError):
                TrajectoryProgram(**item)

    def test_controls_refuse_nonfinite_coercion_and_out_of_bounds_values(self):
        invalid = [
            {"noise_seed": True}, {"noise_seed": 3.0}, {"noise_seed": "3"},
            {"noise_seed": -1}, {"noise_seed": 4_294_967_296},
            {"noise_memory": "0.5"}, {"noise_memory": False}, {"noise_memory": math.nan},
            {"noise_memory": -0.01}, {"noise_memory": 1.01},
            {"churn": curve((0, -0.01))}, {"churn": curve((0, 100.01))},
            {"noise_scale": curve((0, -0.01))}, {"noise_scale": curve((0, 4.01))},
            {"branch": {"after_step": 1, "exchange": curve((0, -0.01))}},
            {"branch": {"after_step": 1, "exchange": curve((0, 1.01))}},
        ]
        for item in invalid:
            with self.subTest(item=item), self.assertRaises(ValueError):
                TrajectoryProgram(**item)

    def test_handoffs_use_completed_boundaries(self):
        p = TrajectoryProgram(handoffs=[{"after_step": 3, "solver": "heun"},
                                       {"after_step": 6, "solver": "euler"}])
        self.assertEqual([p.solver_at(i) for i in range(1, 9)], ["euler"] * 3 + ["heun"] * 3 + ["euler"] * 2)

    def test_duplicate_unordered_final_or_fractional_handoffs_refused(self):
        for boundaries in [[3, 3], [6, 3], [0], [1.5], [True]]:
            with self.subTest(boundaries=boundaries), self.assertRaises(ValueError):
                TrajectoryProgram(handoffs=[{"after_step": value, "solver": "heun"} for value in boundaries])
        with self.assertRaises(ValueError):
            TrajectoryProgram(handoffs=[{"after_step": 20, "solver": "heun"}]).validate_steps(20)
        with self.assertRaises(ValueError):
            TrajectoryProgram(handoffs=[{"after_step": n, "solver": "heun"} for n in range(1, 34)])

    def test_branch_exists_only_after_its_fork_and_uses_its_own_controls(self):
        p = TrajectoryProgram(noise_seed=123, branch={"after_step": 3, "noise_seed": 321,
            "churn": curve((0, 2)), "noise_scale": curve((0, 0.5)),
            "exchange": curve((0, 0), (1, 1)), "handoffs": [{"after_step": 5, "solver": "euler"}]})
        self.assertEqual([p.value("exchange", i, 7) for i in range(1, 8)], [0, 0, 0, 0.5, 4 / 6, 5 / 6, 1])
        self.assertEqual(p.solver_at(4, branch=True), "heun")
        self.assertEqual(p.solver_at(6, branch=True), "euler")
        self.assertEqual(p.value("churn", 4, 7), 0)
        self.assertEqual(p.value("churn", 4, 7, branch=True), 2)
        self.assertEqual(p.value("noise_scale", 4, 7, branch=True), 0.5)
        with self.assertRaises(ValueError):
            p.solver_at(3, branch=True)

    def test_initial_fork_and_single_update_are_explicitly_supported(self):
        p = TrajectoryProgram(branch={"after_step": 0})
        p.validate_steps(1)
        self.assertTrue(p.resolved_timeline(1)[0]["branch_active"])
        self.assertEqual(p.value("exchange", 1, 1), 0.25)

    def test_branch_handoffs_must_follow_its_fork(self):
        for fork, handoff in [(5, 4), (5, 5)]:
            with self.subTest(fork=fork, handoff=handoff), self.assertRaises(ValueError):
                TrajectoryBranch(after_step=fork, handoffs=[{"after_step": handoff, "solver": "euler"}])
        for fork in [-1, True, "3", 3.0, 1000]:
            with self.subTest(fork=fork), self.assertRaises(ValueError):
                TrajectoryBranch(after_step=fork)
        with self.assertRaises(ValueError):
            TrajectoryBranch(after_step=5).validate_steps(5)

    def test_render_gate_requires_the_selected_initial_solver(self):
        p = TrajectoryProgram(enabled=True, solver="heun")
        p.validate_render("heun", 30)
        for sampler, classic, txt2img in [("euler", True, True), ("plms", True, True),
                                          ("heun", False, True), ("heun", True, False)]:
            with self.subTest(sampler=sampler, classic=classic, txt2img=txt2img), self.assertRaises(ValueError):
                p.validate_render(sampler, 30, classic, txt2img)

    def test_resolved_timeline_reports_plan_boundaries_and_real_branch_start(self):
        p = TrajectoryProgram(handoffs=[{"after_step": 2, "solver": "heun"}],
                              branch={"after_step": 3, "solver": "euler"})
        plan = p.resolved_timeline(5)
        self.assertEqual([row["completed_before"] for row in plan], [0, 1, 2, 3, 4])
        self.assertEqual([row["branch_active"] for row in plan], [False, False, False, True, True])
        self.assertEqual([row["solver"] for row in plan], ["euler", "euler", "heun", "heun", "heun"])
        self.assertIsNone(plan[2]["branch_solver"])
        self.assertEqual(plan[3]["branch_solver"], "euler")

    def test_schema_import_does_not_load_torch_or_numpy(self):
        environment = dict(os.environ, PYTHONPATH=str(REPO / "ui"))
        command = [sys.executable, "-W", "ignore::DeprecationWarning", "-c",
                   "import sys; from easydiffusion.trajectory_program import TrajectoryProgram; "
                   "TrajectoryProgram(); assert 'torch' not in sys.modules; assert 'numpy' not in sys.modules"]
        subprocess.run(command, env=environment, check=True, capture_output=True, text=True)


class MaskTests(unittest.TestCase):
    def test_uniform_and_complement_have_exact_endpoints(self):
        np.testing.assert_array_equal(SpatialMask().array(3, 5), np.ones((3, 5)))
        np.testing.assert_array_equal(SpatialMask(invert=True).array(3, 5), np.zeros((3, 5)))

    def test_linear_samples_actual_cell_centres_and_can_change_axis(self):
        x = SpatialMask(kind="linear").array(3, 4)
        expected = np.array([0, 0.15625, 0.84375, 1])
        np.testing.assert_array_equal(x, np.tile(expected, (3, 1)))
        y = SpatialMask(kind="linear", axis="y").array(4, 3)
        np.testing.assert_array_equal(y, np.tile(expected[:, None], (1, 3)))

    def test_complement_is_exact_and_does_not_change_grid(self):
        for kind in ["uniform", "linear", "radial", "band"]:
            with self.subTest(kind=kind):
                a = SpatialMask(kind=kind).array(31, 47)
                b = SpatialMask(kind=kind, invert=True).array(31, 47)
                np.testing.assert_array_equal(a + b, np.ones_like(a))
                self.assertEqual(a.shape, (31, 47))
                self.assertTrue(np.isfinite(a).all())
                self.assertTrue(((0 <= a) & (a <= 1)).all())

    def test_radial_mask_is_circular_on_rectangular_latent_grid(self):
        values = SpatialMask(kind="radial", radius=0.2, feather=0.2).array(21, 41)
        self.assertEqual(values[10, 20], 1)
        self.assertEqual(values[10, 25], values[15, 20])
        self.assertEqual(values[10, 15], values[5, 20])
        self.assertEqual(values[10, 0], 0)
        self.assertEqual(values[0, 20], 0)

    def test_radial_hard_boundary_and_shifted_centre(self):
        values = SpatialMask(kind="radial", center_x=0.25, center_y=0.5, radius=0.1, feather=0).array(20, 40)
        self.assertEqual(values[10, 10], 1)
        self.assertEqual(values[10, 20], 0)
        self.assertEqual(set(np.unique(values)), {0, 1})

    def test_band_inside_outside_and_feather(self):
        hard = SpatialMask(kind="band", start=0.375, end=0.625, feather=0).array(1, 4)
        np.testing.assert_array_equal(hard, [[0, 1, 1, 0]])
        soft = SpatialMask(kind="band", start=0.25, end=0.75, feather=0.25).array(1, 4)
        np.testing.assert_array_equal(soft, [[0.5, 1, 1, 0.5]])

    def test_fields_are_owned_writable_and_do_not_alias(self):
        mask = SpatialMask(kind="linear")
        a, b = mask.array(3, 4), mask.array(3, 4)
        before = b.copy()
        a[:] = 99
        np.testing.assert_array_equal(b, before)
        self.assertTrue(a.flags.writeable)
        self.assertEqual(b.dtype, np.float64)

    def test_bad_masks_and_unbounded_grid_allocations_are_refused(self):
        invalid = [{"kind": "pixel_image"}, {"axis": "z"}, {"radius": 0}, {"radius": 1.1},
                   {"start": 0.5, "end": 0.5}, {"start": 0.8, "end": 0.2},
                   {"feather": -1}, {"invert": 1}, {"center_x": math.inf}, {"center_y": "0.5"}]
        for item in invalid:
            with self.subTest(item=item), self.assertRaises(ValueError):
                SpatialMask(**item)
        for height, width in [(0, 10), (-1, 10), (True, 10), (10, 2.5), (2, MAX_MASK_CELLS)]:
            with self.subTest(height=height, width=width), self.assertRaises(ValueError):
                SpatialMask().array(height, width)


class PresetTests(unittest.TestCase):
    def test_recipe_bank_has_unique_executable_programs_and_honest_evidence(self):
        source = REPO / "ui" / "media" / "trajectory-program-presets.json"
        bank = json.loads(source.read_text(encoding="utf-8"))
        self.assertEqual(bank["schema"], "flexdiffusion-trajectory-presets/v1")
        self.assertEqual(bank["inference_status"], "not-run")
        ids, fingerprints = set(), set()
        self.assertGreaterEqual(len(bank["recipes"]), 12)
        for recipe in bank["recipes"]:
            self.assertNotIn(recipe["id"], ids)
            ids.add(recipe["id"])
            program = TrajectoryProgram.from_dict(recipe["program"])
            self.assertTrue(program.enabled)
            self.assertEqual(recipe["name"], program.name)
            self.assertNotIn(program.fingerprint(), fingerprints)
            fingerprints.add(program.fingerprint())
            evaluation = recipe["evaluation"]
            self.assertEqual(evaluation["generation_seeds"], [2, 3, 4, 5])
            self.assertEqual((evaluation["width"], evaluation["height"]), (512, 512))
            program.validate_render(program.solver, evaluation["steps"])
            plan = program.resolved_timeline(evaluation["steps"])
            self.assertEqual(len(plan), evaluation["steps"])
            if program.branch is not None:
                self.assertTrue(any(row["branch_active"] for row in plan))
                self.assertTrue(any(row["exchange"] > 0 for row in plan))
                values = program.branch.mask.array(64, 64)
                self.assertTrue(((0 <= values) & (values <= 1)).all())


class InspectorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        sys.path.insert(0, str(REPO / "scripts"))
        import inspect_trajectory_program
        cls.inspector = inspect_trajectory_program

    def test_planned_evaluations_distinguish_steps_from_model_calls(self):
        euler = self.inspector.inspect_program(TrajectoryProgram(), 5, 512, 512)
        heun = self.inspector.inspect_program(TrajectoryProgram(solver="heun"), 5, 512, 512)
        branched = self.inspector.inspect_program(TrajectoryProgram(branch={"after_step": 2}), 5, 512, 512)
        self.assertEqual(euler["planned_denoiser_evaluations"]["total"], 5)
        self.assertEqual(heun["planned_denoiser_evaluations"]["total"], 9)
        self.assertEqual(branched["planned_denoiser_evaluations"]["total"], 10)
        self.assertEqual(branched["evidence_type"], "authored-plan-not-an-execution-log")

    def test_requested_rectangular_grid_is_preserved_and_bad_dimensions_refused(self):
        p = TrajectoryProgram(branch={"after_step": 1, "mask": {"kind": "radial"}})
        report = self.inspector.inspect_program(p, 5, 768, 512)
        self.assertEqual(report["requested_resolution"], {"width": 768, "height": 512})
        self.assertEqual(report["mask_summary"]["shape"], [64, 96])
        for width, height in [(513, 512), (512, 0), (True, 512), (512, 512.0)]:
            with self.subTest(width=width, height=height), self.assertRaises(ValueError):
                self.inspector.inspect_program(p, 5, width, height)

    def test_cli_prints_a_machine_readable_plan_without_torch(self):
        command = [sys.executable, "-W", "ignore::DeprecationWarning",
                   str(REPO / "scripts" / "inspect_trajectory_program.py"),
                   "--preset", "echo-return", "--steps", "30"]
        result = subprocess.run(command, check=True, capture_output=True, text=True)
        report = json.loads(result.stdout)
        self.assertEqual(report["program"]["branch"]["after_step"], 4)
        self.assertEqual(report["timeline"][3]["branch_active"], False)
        self.assertEqual(report["timeline"][4]["branch_active"], True)
        self.assertEqual(report["steps"], 30)
        self.assertTrue(any("No model inference" in line for line in report["limitations"]))

    def test_cli_bad_preset_exits_without_a_fake_report(self):
        command = [sys.executable, "-W", "ignore::DeprecationWarning",
                   str(REPO / "scripts" / "inspect_trajectory_program.py"), "--preset", "missing"]
        result = subprocess.run(command, check=False, capture_output=True, text=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(result.stdout, "")
        self.assertIn("Unknown trajectory preset", result.stderr)

    def test_atomic_plan_write_replaces_complete_json_and_cleans_temporary(self):
        import tempfile
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "plan.json"
            self.inspector.write_json(path, {"revision": 1})
            self.inspector.write_json(path, {"revision": 2, "name": "Contour Δ"})
            self.assertEqual(json.loads(path.read_text(encoding="utf-8")), {"revision": 2, "name": "Contour Δ"})
            self.assertEqual(list(Path(directory).iterdir()), [path])


if __name__ == "__main__":
    unittest.main()
