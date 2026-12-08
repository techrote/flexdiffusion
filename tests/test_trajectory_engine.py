"""Executed numerical contracts for the opt-in trajectory engine.

NumPy cases require no model, Torch, network or GPU. Native cases call the real
pinned k-diffusion Euler/Heun implementations with synthetic CPU denoisers.
Neither tier establishes checkpoint-specific visual or physical-GPU quality.
"""

from dataclasses import replace
import importlib.util
import math
import os
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ui"))

from easydiffusion.trajectory_engine import (
    TrajectoryCancelled, TrajectoryProgramStopped, TrajectoryRunner,
    _ArrayOps, estimate_working_set_bytes, planned_model_evaluations, run_trajectory,
)
from easydiffusion.trajectory_execution import ExecutionGuard, TrajectoryBudget
from easydiffusion.trajectory_program import TrajectoryProgram
from easydiffusion.types import UserInitiatedStop


def curve(value):
    return {"points": [{"at": 0, "value": value}]}


def ramp(start, end):
    return {"points": [{"at": 0, "value": start}, {"at": 1, "value": end}]}


def nonlinear_numpy(x, sigma, bias=0.0, **kwargs):
    return np.tanh(x * 0.23 + np.roll(x, 1, axis=-1) * 0.07
                   + sigma.reshape(-1, 1, 1, 1) * 0.05 + bias)


class NumpyTrajectoryTests(unittest.TestCase):
    def setUp(self):
        self.x = np.random.default_rng(19).standard_normal((1, 4, 6, 10)).astype(np.float64)
        self.sigmas = np.array([2.8, 1.7, 1.0, 0.45, 0.1, 0.0], dtype=np.float64)

    def program(self, **kwargs):
        return TrajectoryProgram(enabled=True, **kwargs)

    def runner(self, program=None, model=nonlinear_numpy, **kwargs):
        return TrajectoryRunner(model, self.x, self.sigmas, program or self.program(), **kwargs)

    def test_neutral_euler_and_heun_follow_closed_form_linear_ode(self):
        # The supplied denoiser makes dx/dsigma=x. Each method's exact
        # discrete amplification is known independently of implementation.
        def denoiser(x, sigma):
            return x - sigma.reshape(-1, 1, 1, 1) * x
        for solver in ("euler", "heun"):
            with self.subTest(solver=solver):
                runner = self.runner(self.program(solver=solver), model=denoiser)
                result = runner.run()
                amplification = 1.0
                for a, b in zip(self.sigmas, self.sigmas[1:]):
                    dt = b - a
                    amplification *= (1 + dt + dt * dt / 2) if solver == "heun" and b != 0 else (1 + dt)
                np.testing.assert_allclose(result, self.x * amplification, rtol=1e-12, atol=1e-12)
                expected_nfe = len(self.sigmas) - 1 if solver == "euler" else 2 * (len(self.sigmas) - 1) - 1
                self.assertEqual(runner.metadata["model_evaluations"], expected_nfe)

    def test_ode_convergence_distinguishes_euler_and_heun(self):
        def denoiser(x, sigma):
            return x - sigma.reshape(-1, 1, 1, 1) * x
        errors = {"euler": [], "heun": []}
        for steps in (8, 16, 32, 64):
            sigmas = np.linspace(1.0, 0.0, steps + 1)
            for solver in errors:
                result = run_trajectory(denoiser, self.x, sigmas, self.program(solver=solver))
                errors[solver].append(float(np.max(np.abs(result - self.x * math.exp(-1)))))
        self.assertLess(errors["euler"][-1], errors["euler"][0] / 7)
        self.assertLess(errors["heun"][-1], errors["heun"][0] / 30)
        self.assertTrue(all(h < e for h, e in zip(errors["heun"], errors["euler"])))

    def test_handoffs_apply_after_completed_boundaries_and_count_actual_calls(self):
        program = self.program(handoffs=[{"after_step": 2, "solver": "heun"}, {"after_step": 4, "solver": "euler"}])
        events = []
        runner = self.runner(program, callback=lambda event: events.append(event))
        runner.run()
        wanted = ["euler", "euler", "heun", "heun", "euler"]
        self.assertEqual([event["active_sampler"] for event in events], wanted)
        self.assertEqual([row["primary_solver"] for row in runner.trace], wanted)
        self.assertEqual([event["i"] for event in events], [0, 1, 2, 3, 4])
        self.assertEqual([row["update_nfe"] for row in runner.trace], [1, 1, 2, 2, 1])
        self.assertEqual(planned_model_evaluations(program, 5), 7)
        self.assertEqual(runner.metadata["model_evaluations"], 7)

    def test_inputs_owned_and_requested_latent_shape_dtype_preserved(self):
        original_x, original_sigmas = self.x.copy(), self.sigmas.copy()
        runner = self.runner(self.program(branch={"after_step": 2}))
        result = runner.run()
        np.testing.assert_array_equal(self.x, original_x)
        np.testing.assert_array_equal(self.sigmas, original_sigmas)
        self.assertEqual(result.shape, self.x.shape)
        self.assertEqual(result.dtype, self.x.dtype)
        self.assertFalse(np.shares_memory(result, self.x))
        self.assertFalse(np.shares_memory(runner.sigmas, self.sigmas))

    def test_fork_clones_actual_boundary_without_initial_noise_rescaling(self):
        baseline = self.runner().run()
        program = self.program(branch={"after_step": 2, "solver": "euler", "exchange": curve(0.5)})
        runner = self.runner(program)
        runner.step()
        runner.step()
        boundary = runner.x.copy()
        self.assertIsNone(runner.branch_x)
        seen = []
        def record(x, sigma, **kwargs):
            seen.append(x.copy())
            return nonlinear_numpy(x, sigma)
        runner.model = record
        result = runner.run()
        np.testing.assert_array_equal(seen[0], boundary)
        np.testing.assert_array_equal(seen[1], boundary)
        np.testing.assert_array_equal(result, baseline)
        np.testing.assert_array_equal(runner.branch_x, baseline)
        self.assertEqual(runner.metadata["branch_fork_sigma"], self.sigmas[2])

    def test_zero_exchange_is_bitwise_primary_despite_different_branch(self):
        baseline = self.runner().run()
        runner = self.runner(self.program(branch={
            "after_step": 0, "solver": "heun", "churn": curve(12),
            "noise_seed": 33, "exchange": curve(0),
        }))
        actual = runner.run()
        np.testing.assert_array_equal(actual, baseline)
        self.assertFalse(np.array_equal(actual, runner.branch_x))
        self.assertGreater(runner.metadata["model_evaluations_by_lane"]["branch"], 0)

    def test_zero_mask_is_bitwise_primary(self):
        baseline = self.runner().run()
        runner = self.runner(self.program(branch={
            "after_step": 0, "solver": "heun", "churn": curve(7),
            "noise_seed": 4, "exchange": curve(0.7),
            "mask": {"kind": "uniform", "invert": True},
        }))
        np.testing.assert_array_equal(runner.run(), baseline)

    def test_full_exchange_matches_the_independent_donor_exactly(self):
        donor = {"solver": "heun", "churn": ramp(12, 0), "noise_seed": 31, "noise_memory": 0.6}
        reference = self.runner(self.program(**donor)).run()
        runner = self.runner(self.program(branch={"after_step": 0, "exchange": curve(1), **donor}))
        result = runner.run()
        np.testing.assert_array_equal(result, reference)
        np.testing.assert_array_equal(result, runner.branch_x)
        self.assertEqual(runner.trace[-1]["branch_divergence_rms"], 0)

    def test_binary_mask_exchanges_only_matching_sigma_cells_exactly(self):
        primary = self.runner().step()
        donor = self.runner(self.program(solver="heun")).step()
        program = self.program(branch={"after_step": 0, "solver": "heun", "exchange": curve(1),
                                      "mask": {"kind": "band", "axis": "x", "start": 0.2,
                                               "end": 0.8, "feather": 0}})
        runner = self.runner(program)
        result = runner.step()
        mask = program.branch.mask.array(*self.x.shape[-2:]).astype(bool)
        np.testing.assert_array_equal(result[..., mask], donor[..., mask])
        np.testing.assert_array_equal(result[..., ~mask], primary[..., ~mask])
        self.assertEqual(runner.trace[0]["sigma_out"], self.sigmas[1])

    def test_finite_extreme_latents_have_finite_convex_exchange(self):
        for dtype, magnitude in ((np.float16, 60000), (np.float32, 2e38), (np.float64, 1e308)):
            with self.subTest(dtype=dtype):
                current = np.full((1, 4, 2, 3), magnitude, dtype=dtype)
                donor = -current
                original = current.copy()
                mask = np.ones((1, 1, 2, 3), dtype=dtype)
                actual = _ArrayOps(current).mix(current, donor, 0.5, mask)
                self.assertTrue(np.isfinite(actual).all())
                np.testing.assert_array_equal(actual, np.zeros_like(current))
                np.testing.assert_array_equal(current, original)
                np.testing.assert_array_equal(donor, -original)
                self.assertEqual(actual.dtype, current.dtype)
        maximum = np.full((1, 4, 2, 3), np.finfo(np.float16).max, dtype=np.float16)
        np.testing.assert_array_equal(_ArrayOps(maximum).mix(maximum, maximum, 0.2, mask.astype(np.float16)), maximum)

    def test_private_noise_repeat_and_seed_difference(self):
        values = {"churn": ramp(1, 9), "noise_seed": 27, "noise_memory": 0.8,
                  "branch": {"after_step": 1, "churn": curve(8), "noise_seed": 6, "exchange": ramp(0, 0.5)}}
        first = self.runner(self.program(**values)).run()
        second = self.runner(self.program(**values)).run()
        other = self.runner(self.program(**dict(values, noise_seed=28))).run()
        np.testing.assert_array_equal(first, second)
        self.assertFalse(np.array_equal(first, other))

    def test_noise_streams_do_not_modify_numpy_global_rng(self):
        np.random.seed(921)
        before = np.random.get_state()
        self.runner(self.program(churn=curve(6), branch={"after_step": 0, "churn": curve(3)})).run()
        after = np.random.get_state()
        self.assertEqual(before[0], after[0])
        np.testing.assert_array_equal(before[1], after[1])
        self.assertEqual(before[2:], after[2:])

    def test_held_noise_and_zero_churn_draw_counts(self):
        held = self.runner(self.program(churn=curve(6), noise_memory=1))
        fresh = self.runner(self.program(churn=curve(6), noise_memory=0))
        none = self.runner()
        for runner in (held, fresh, none):
            runner.run()
        self.assertEqual(held.metadata["primary_noise_draws"], 1)
        self.assertEqual(fresh.metadata["primary_noise_draws"], 5)
        self.assertEqual(none.metadata["primary_noise_draws"], 0)

    def test_every_boundary_resumes_exactly_with_private_rng_and_branch(self):
        program = self.program(
            handoffs=[{"after_step": 2, "solver": "heun"}], churn=ramp(1, 8),
            noise_seed=17, noise_memory=0.5,
            branch={"after_step": 2, "solver": "euler", "churn": curve(7), "noise_memory": 1,
                    "noise_seed": 23, "exchange": ramp(0, 0.7), "mask": {"kind": "linear"}},
        )
        for boundary in range(6):
            with self.subTest(boundary=boundary):
                runner = self.runner(program)
                for _ in range(boundary):
                    runner.step()
                snapshot = runner.checkpoint()
                expected = runner.run().copy()
                runner.restore(snapshot)
                actual = runner.run()
                np.testing.assert_array_equal(actual, expected)
                self.assertEqual(len(runner.trace), 5)
                self.assertEqual(runner.metadata["completed_updates"], 5)
                self.assertEqual(runner.metadata["status"], "complete")

    def test_foreign_run_checkpoint_is_rejected_even_with_same_model_schedule(self):
        first, second = self.runner(), self.runner()
        first.step()
        checkpoint = first.checkpoint()
        with self.assertRaisesRegex(ValueError, "originating"):
            second.restore(checkpoint)
        self.assertEqual(second.completed_steps, 0)

    def test_checkpoint_owns_tensors_and_can_restore_after_caller_mutates_live_state(self):
        runner = self.runner(self.program(churn=curve(2)))
        runner.step()
        checkpoint = runner.checkpoint()
        saved = checkpoint._primary.copy()
        self.assertFalse(np.shares_memory(checkpoint._primary, runner.x))
        runner.x.fill(100)
        runner.restore(checkpoint)
        np.testing.assert_array_equal(runner.x, saved)

    def test_resume_rejects_modified_boundary_tensor_or_random_stream(self):
        for kind in ("boundary", "tensor", "noise"):
            with self.subTest(kind=kind):
                runner = self.runner(self.program(churn=curve(5)))
                runner.step()
                checkpoint = runner.checkpoint()
                if kind == "boundary":
                    checkpoint = replace(checkpoint, completed_steps=2)
                elif kind == "tensor":
                    checkpoint._primary.flat[0] += 1
                else:
                    checkpoint._primary_noise.previous.flat[0] += 1
                with self.assertRaisesRegex(ValueError, "modified"):
                    runner.restore(checkpoint)

    def test_resume_rejects_changed_schedule_conditioning_program_model_or_identity(self):
        for kind in ("schedule", "conditioning", "program", "model", "identity"):
            with self.subTest(kind=kind):
                conditioning = np.ones((1, 2, 768), dtype=np.float64)
                runner = self.runner(extra_args={"cond": conditioning}, identity={"model_family": "sd1", "config": "a"})
                runner.step()
                checkpoint = runner.checkpoint()
                if kind == "schedule":
                    runner.sigmas[1] += 0.01
                elif kind == "conditioning":
                    conditioning.flat[0] += 1
                elif kind == "program":
                    runner.program = self.program(noise_seed=1)
                elif kind == "model":
                    runner.model = lambda x, sigma, **kw: x
                else:
                    runner.identity["config"] = "b"
                with self.assertRaises(ValueError):
                    runner.restore(checkpoint)

    def test_invalid_sigma_schedules_rejected_before_any_model_call(self):
        calls = []
        def model(x, sigma):
            calls.append(1)
            return x
        bad = ([1, 0.5, 0.5, 0], [1, -0.1, 0], [1, 0.1],
               [1, float("nan"), 0], [float("inf"), 0], [0], [1, 2, 0])
        for schedule in bad:
            with self.subTest(schedule=schedule), self.assertRaises(ValueError):
                TrajectoryRunner(model, self.x, np.asarray(schedule, dtype=np.float64), self.program())
        with self.assertRaises(ValueError):
            TrajectoryRunner(model, self.x, [[1.0, 0.0]], self.program())
        self.assertEqual(calls, [])

    def test_mixed_sigma_latent_precision_is_refused_before_inference(self):
        calls = []
        def model(x, sigma):
            calls.append(1)
            return x
        with self.assertRaisesRegex(ValueError, "dtypes must match"):
            TrajectoryRunner(model, self.x.astype(np.float16), self.sigmas.astype(np.float32), self.program())
        self.assertEqual(calls, [])

    def test_latent_format_and_declared_model_family_refusals(self):
        for shape in ((1, 16, 6, 10), (4, 6, 10), (1, 4, 0, 10)):
            with self.subTest(shape=shape), self.assertRaises(ValueError):
                TrajectoryRunner(nonlinear_numpy, np.zeros(shape), self.sigmas, self.program())
        for identity in ({"model_family": "sdxl"}, {"prediction_type": "v"},
                         {"latent_format": "flux-packed"}, {"conditioning_width": 2048},
                         {"downsample_factor": 16}):
            with self.subTest(identity=identity), self.assertRaises(ValueError):
                self.runner(identity=identity)
        with self.assertRaises(ValueError):
            self.runner(TrajectoryProgram(enabled=False))

    def test_nonfinite_primary_keeps_last_completed_boundary(self):
        baseline = self.runner()
        expected = baseline.step().copy()
        calls = [0]
        def model(x, sigma):
            calls[0] += 1
            return np.full_like(x, np.inf) if calls[0] == 2 else nonlinear_numpy(x, sigma)
        runner = self.runner(model=model)
        with self.assertRaises(TrajectoryProgramStopped) as caught:
            runner.run()
        np.testing.assert_array_equal(caught.exception.latent, expected)
        self.assertEqual(caught.exception.completed_steps, 1)
        self.assertEqual(len(runner.trace), 1)
        self.assertEqual(runner.metadata["status"], "stopped")
        self.assertEqual(runner.metadata["model_evaluations"], 2)

    def test_in_place_backend_fault_cannot_corrupt_retained_boundary(self):
        def model(x, sigma):
            x.fill(np.nan)
            return x
        runner = self.runner(model=model)
        with self.assertRaises(TrajectoryProgramStopped) as caught:
            runner.run()
        np.testing.assert_array_equal(caught.exception.latent, self.x)
        self.assertTrue(np.isfinite(caught.exception.latent).all())
        self.assertEqual(runner.completed_steps, 0)

    def test_nonfinite_heun_corrector_cannot_commit_predictor(self):
        calls = [0]
        def model(x, sigma):
            calls[0] += 1
            return np.full_like(x, np.nan) if calls[0] == 2 else nonlinear_numpy(x, sigma)
        runner = self.runner(self.program(solver="heun"), model=model)
        with self.assertRaisesRegex(TrajectoryProgramStopped, "corrector") as caught:
            runner.run()
        np.testing.assert_array_equal(caught.exception.latent, self.x)
        self.assertEqual(runner.completed_steps, 0)
        self.assertEqual(len(runner.trace), 0)

    def test_branch_nonfinite_discards_already_computed_primary_candidate(self):
        calls = [0]
        def model(x, sigma):
            calls[0] += 1
            return np.full_like(x, np.inf) if calls[0] == 3 else nonlinear_numpy(x, sigma)
        runner = self.runner(self.program(branch={"after_step": 0, "solver": "heun"}), model=model)
        with self.assertRaisesRegex(TrajectoryProgramStopped, "branch corrector") as caught:
            runner.run()
        np.testing.assert_array_equal(caught.exception.latent, self.x)
        self.assertEqual(runner.completed_steps, 0)
        self.assertEqual(runner.metadata["model_evaluations_by_lane"], {"primary": 1, "branch": 2})

    def test_model_shape_and_dtype_changes_are_not_broadcast_or_converted(self):
        for model in (lambda x, s: x[:, :1], lambda x, s: x.astype(np.float32)):
            with self.subTest(model=model):
                runner = self.runner(model=model)
                with self.assertRaisesRegex(TrajectoryProgramStopped, "shape, dtype or device"):
                    runner.run()
                self.assertEqual(runner.completed_steps, 0)

    def test_cancel_before_predictor_executes_no_model(self):
        runner = self.runner(cancel=lambda: True)
        with self.assertRaises(TrajectoryCancelled) as caught:
            runner.run()
        np.testing.assert_array_equal(caught.exception.latent, self.x)
        self.assertEqual(runner.metadata["model_evaluations"], 0)

    def test_cancel_between_predictor_and_corrector_never_commits_partial_step(self):
        cancelled = [False]
        def callback(event):
            cancelled[0] = True
        runner = self.runner(self.program(solver="heun"), callback=callback, cancel=lambda: cancelled[0])
        with self.assertRaises(TrajectoryCancelled) as caught:
            runner.run()
        np.testing.assert_array_equal(caught.exception.latent, self.x)
        self.assertEqual(runner.metadata["model_evaluations"], 1)
        self.assertEqual(runner.completed_steps, 0)

    def test_typed_application_cancel_retains_pre_churn_completed_state(self):
        def callback(event):
            raise UserInitiatedStop()
        runner = self.runner(self.program(churn=curve(15)), callback=callback)
        with self.assertRaises(TrajectoryCancelled) as caught:
            runner.run()
        np.testing.assert_array_equal(caught.exception.latent, self.x)
        self.assertEqual(runner.metadata["status"], "cancelled")

    def test_real_guard_pre_call_nfe_refusal_does_not_count_rejected_call(self):
        guard = ExecutionGuard(TrajectoryBudget.parse({"max_model_evaluations": 1}))
        runner = self.runner(self.program(solver="heun"), model=guard.wrap_model(nonlinear_numpy))
        with self.assertRaises(TrajectoryProgramStopped) as caught:
            runner.run()
        self.assertEqual(runner.metadata["model_evaluations"], 1)
        self.assertEqual(runner.metadata["model_evaluations_by_lane"], {"primary": 1, "branch": 0})
        self.assertEqual(runner.completed_steps, 0)
        np.testing.assert_array_equal(caught.exception.latent, self.x)

    def test_real_guard_post_call_walltime_stop_counts_completed_denoiser_only(self):
        clock = [0.0]
        def model(x, sigma):
            clock[0] = 1.1
            return nonlinear_numpy(x, sigma)
        guard = ExecutionGuard(TrajectoryBudget.parse({"max_seconds": 1}), clock=lambda: clock[0])
        runner = self.runner(model=guard.wrap_model(model))
        with self.assertRaises(TrajectoryProgramStopped) as caught:
            runner.run()
        self.assertEqual(runner.metadata["model_evaluations"], 1)
        self.assertEqual(runner.completed_steps, 0)
        np.testing.assert_array_equal(caught.exception.latent, self.x)

    def test_real_guard_post_call_cancel_converts_to_explicit_cancelled_status(self):
        cancelled = [False]
        def model(x, sigma):
            cancelled[0] = True
            return nonlinear_numpy(x, sigma)
        guard = ExecutionGuard(cancel=lambda: cancelled[0])
        runner = self.runner(model=guard.wrap_model(model))
        with self.assertRaises(TrajectoryCancelled):
            runner.run()
        self.assertEqual(runner.metadata["model_evaluations"], 1)
        self.assertEqual(runner.metadata["status"], "cancelled")

    def test_unrelated_backend_failure_is_not_reported_as_successful_recovery(self):
        def model(x, sigma):
            raise RuntimeError("synthetic backend failure")
        runner = self.runner(model=model)
        with self.assertRaisesRegex(RuntimeError, "synthetic backend failure"):
            runner.run()
        self.assertEqual(runner.metadata["status"], "failed")
        self.assertEqual(len(runner.trace), 0)

    def test_trace_records_actual_sigmas_nfe_and_finite_rms_without_state_changes(self):
        runner = self.runner(self.program(branch={"after_step": 2, "exchange": ramp(0, 0.4)}))
        while runner.completed_steps < runner.steps:
            state = runner.step()
            entry = runner.trace[-1]
            expected_rms = float(np.sqrt(np.mean(state ** 2)))
            self.assertAlmostEqual(entry["primary_rms"], expected_rms, places=12)
            self.assertEqual(entry["completed_steps"], runner.completed_steps)
            self.assertEqual(entry["sigma_in"], self.sigmas[runner.completed_steps - 1])
            self.assertEqual(entry["sigma_out"], self.sigmas[runner.completed_steps])
            self.assertEqual(entry["total_nfe"], sum(runner.model_evaluations.values()))
            if runner.branch_x is not None:
                divergence = float(np.sqrt(np.mean((state - runner.branch_x) ** 2)))
                self.assertAlmostEqual(entry["branch_divergence_rms"], divergence, places=12)
        self.assertEqual(runner.metadata["model_evaluations"], planned_model_evaluations(runner.program, 5))
        self.assertIs(runner.metadata["trace"], runner.trace)

    def test_working_storage_estimate_and_batch_shape(self):
        shape = (2, 4, 8, 12)
        one = estimate_working_set_bytes(shape, 2, branch=False)
        two = estimate_working_set_bytes(shape, 2, branch=True)
        self.assertEqual(one, math.prod(shape) * 2 * 12)
        self.assertEqual(two, math.prod(shape) * 2 * 20)
        self.assertEqual(estimate_working_set_bytes(shape, 4, branch=True), math.prod(shape) * 4 * 16)
        data = np.zeros(shape, dtype=np.float32)
        result = run_trajectory(nonlinear_numpy, data, self.sigmas.astype(np.float32),
                                self.program(branch={"after_step": 0}))
        self.assertEqual(result.shape, shape)
        self.assertEqual(result.dtype, data.dtype)
        for bad_shape, itemsize in (((0, 4, 8, 8), 4), ((1, 4, 8), 4), (shape, True), (shape, 3)):
            with self.assertRaises(ValueError):
                estimate_working_set_bytes(bad_shape, itemsize)


HAS_NATIVE = importlib.util.find_spec("torch") is not None and importlib.util.find_spec("k_diffusion") is not None
REQUIRE_NATIVE = os.environ.get("FLEX_REQUIRE_NATIVE") == "1"


@unittest.skipUnless(HAS_NATIVE or REQUIRE_NATIVE, "Native Torch/k-diffusion runtime not installed")
class NativeTrajectoryEngineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import importlib.metadata
        import torch
        from k_diffusion.sampling import sample_euler, sample_heun
        if importlib.metadata.version("k-diffusion") != "0.0.12":
            raise AssertionError("Native numerical qualification requires the pinned k-diffusion==0.0.12")
        cls.torch = torch
        cls.native = {"euler": sample_euler, "heun": sample_heun}

    def data(self, seed=2, steps=5, shape=(1, 4, 6, 10), dtype=None):
        torch = self.torch
        dtype = dtype or torch.float32
        x = torch.randn(shape, generator=torch.Generator(device="cpu").manual_seed(seed), dtype=dtype)
        sigmas = torch.cat((torch.linspace(3.0, 0.08, steps, dtype=dtype), torch.zeros(1, dtype=dtype)))
        return x, sigmas

    def model(self, x, sigma, bias=0.0):
        return self.torch.tanh(x * 0.23 + self.torch.roll(x, 1, dims=-1) * 0.07
                               + sigma.reshape(-1, 1, 1, 1) * 0.05 + bias)

    def program(self, **kwargs):
        return TrajectoryProgram(enabled=True, **kwargs)

    def test_neutral_exact_native_matrix_callback_semantics_and_nfe(self):
        torch = self.torch
        for solver in ("euler", "heun"):
            for seed in (2, 3, 4, 5):
                for steps in (1, 5, 13):
                    for dtype in (torch.float32, torch.float64):
                        with self.subTest(solver=solver, seed=seed, steps=steps, dtype=dtype):
                            x, sigmas = self.data(seed, steps, dtype=dtype)
                            native_events, events = [], []
                            expected = self.native[solver](self.model, x.clone(), sigmas,
                                callback=lambda info: native_events.append((info["x"].clone(), info["denoised"].clone())),
                                disable=True)
                            runner = TrajectoryRunner(self.model, x, sigmas, self.program(solver=solver),
                                callback=lambda info: events.append((info["x"].clone(), info["denoised"].clone())))
                            actual = runner.run()
                            self.assertTrue(torch.equal(expected, actual))
                            self.assertEqual(len(events), len(native_events))
                            for native_event, event in zip(native_events, events):
                                self.assertTrue(torch.equal(native_event[0], event[0]))
                                self.assertTrue(torch.equal(native_event[1], event[1]))
                            self.assertEqual(runner.metadata["model_evaluations"], steps if solver == "euler" else 2 * steps - 1)

    def test_handoffs_equal_native_segment_composition_on_identical_sigmas(self):
        torch = self.torch
        x, sigmas = self.data(steps=9)
        for first, second in (("euler", "heun"), ("heun", "euler")):
            for split in (1, 4, 8):
                with self.subTest(first=first, second=second, split=split):
                    prefix = self.native[first](self.model, x.clone(), sigmas[:split + 1], disable=True)
                    expected = self.native[second](self.model, prefix, sigmas[split:], disable=True)
                    program = self.program(solver=first, handoffs=[{"after_step": split, "solver": second}])
                    actual = run_trajectory(self.model, x, sigmas, program)
                    self.assertTrue(torch.equal(actual, expected))

    def test_full_exchange_fork_matches_native_prefix_and_donor_suffix(self):
        torch = self.torch
        x, sigmas = self.data(steps=9)
        prefix = self.native["euler"](self.model, x.clone(), sigmas[:4], disable=True)
        expected = self.native["heun"](self.model, prefix, sigmas[3:], disable=True)
        program = self.program(branch={"after_step": 3, "solver": "heun", "exchange": curve(1)})
        actual = run_trajectory(self.model, x, sigmas, program)
        self.assertTrue(torch.equal(actual, expected))

    def test_fresh_private_noise_matches_native_constant_churn_reference(self):
        torch = self.torch
        for solver in ("euler", "heun"):
            for seed in (2, 3, 4, 5):
                with self.subTest(solver=solver, seed=seed):
                    x, sigmas = self.data(steps=7)
                    torch.manual_seed(seed)
                    expected = self.native[solver](self.model, x.clone(), sigmas, disable=True, s_churn=9, s_noise=1)
                    actual = run_trajectory(self.model, x, sigmas,
                                            self.program(solver=solver, churn=curve(9), noise_seed=seed))
                    self.assertTrue(torch.equal(actual, expected))

    def test_private_torch_noise_global_rng_isolation_and_replay(self):
        torch = self.torch
        x, sigmas = self.data(steps=7)
        program = self.program(churn=ramp(3, 9), noise_seed=5, noise_memory=0.7,
                               branch={"after_step": 2, "churn": curve(8), "noise_seed": 4,
                                       "noise_memory": 1, "exchange": curve(0.4)})
        torch.manual_seed(9341)
        before = torch.get_rng_state().clone()
        first = run_trajectory(self.model, x, sigmas, program)
        self.assertTrue(torch.equal(before, torch.get_rng_state()))
        second = run_trajectory(self.model, x, sigmas, program)
        self.assertTrue(torch.equal(first, second))
        self.assertTrue(torch.equal(before, torch.get_rng_state()))

    def test_torch_every_boundary_resume_carries_noise_memory_and_true_fork(self):
        torch = self.torch
        x, sigmas = self.data(steps=7)
        program = self.program(handoffs=[{"after_step": 2, "solver": "heun"}], churn=curve(3),
                               noise_memory=0.3, branch={"after_step": 3, "churn": curve(4),
                                                       "exchange": curve(0.25), "mask": {"kind": "radial"}})
        for split in range(8):
            with self.subTest(split=split):
                runner = TrajectoryRunner(self.model, x, sigmas, program)
                for _ in range(split):
                    runner.step()
                checkpoint = runner.checkpoint()
                expected = runner.run().clone()
                runner.restore(checkpoint)
                self.assertTrue(torch.equal(runner.run(), expected))

    def test_torch_no_gradient_graph_and_no_input_mutation(self):
        torch = self.torch
        x, sigmas = self.data(shape=(2, 4, 8, 12))
        original = x.clone()
        x.requires_grad_(True)
        result = run_trajectory(self.model, x, sigmas, self.program(branch={"after_step": 0}))
        self.assertFalse(result.requires_grad)
        self.assertTrue(torch.equal(x.detach(), original))
        self.assertEqual(result.shape, original.shape)

    def test_torch_fp16_exchange_does_not_overflow_finite_opposite_states(self):
        torch = self.torch
        current = torch.full((1, 4, 2, 3), 60000, dtype=torch.float16)
        donor = -current
        mask = torch.ones((1, 1, 2, 3), dtype=torch.float16)
        actual = _ArrayOps(current).mix(current, donor, 0.5, mask)
        self.assertTrue(torch.isfinite(actual).all())
        self.assertTrue(torch.equal(actual, torch.zeros_like(current)))
        self.assertTrue(torch.equal(current, torch.full_like(current, 60000)))
        self.assertTrue(torch.equal(_ArrayOps(current).mix(current, donor, 1, mask), donor))

    def test_native_fp16_neutral_preserves_dtype_and_exact_final(self):
        torch = self.torch
        for solver in ("euler", "heun"):
            for seed in (2, 3, 4, 5):
                with self.subTest(solver=solver, seed=seed):
                    x, sigmas = self.data(seed=seed, dtype=torch.float16)
                    expected = self.native[solver](self.model, x.clone(), sigmas, disable=True)
                    actual = run_trajectory(self.model, x, sigmas, self.program(solver=solver))
                    self.assertEqual(actual.dtype, torch.float16)
                    self.assertTrue(torch.equal(actual, expected))
        x, sigmas = self.data(dtype=torch.float16)
        with self.assertRaisesRegex(ValueError, "dtypes must match"):
            run_trajectory(self.model, x, sigmas.float(), self.program())

    def test_numpy_and_torch_deterministic_geometry_agree(self):
        x, sigmas = self.data(dtype=self.torch.float64)
        program = self.program(handoffs=[{"after_step": 1, "solver": "heun"}],
                               branch={"after_step": 2, "solver": "euler", "exchange": curve(0.4),
                                       "mask": {"kind": "linear", "axis": "y"}})
        actual = run_trajectory(self.model, x, sigmas, program).numpy()
        reference = run_trajectory(nonlinear_numpy, x.numpy(), sigmas.numpy(), program)
        np.testing.assert_allclose(actual, reference, rtol=1e-12, atol=1e-12)


if __name__ == "__main__":
    unittest.main()
