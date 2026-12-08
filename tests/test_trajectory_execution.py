"""Dependency-light admission, capture budgeting and cancellation contracts."""
import copy
import math
import pathlib
import sys
import unittest
from types import SimpleNamespace

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "ui"))
import numpy as np
from easydiffusion.trajectory_program import TrajectoryProgram
from easydiffusion.trajectory_execution import (
    ExecutionGuard, TrajectoryBudget, TrajectoryExecutionStopped,
    capture_frame_count, plan_execution, validate_classic_model, validate_decoded_dimensions, validate_trajectory_request,
)


def program(**kwargs):
    return TrajectoryProgram.from_dict(dict(enabled=True, solver="euler", **kwargs))


def request(**kwargs):
    return dict(prompt="numerical contract", seed=2, width=512, height=512,
                num_outputs=1, num_inference_steps=30, sampler_name="euler",
                trajectory_program=program().to_dict(), **kwargs)


class ExecutionAdmissionTests(unittest.TestCase):
    def test_budget_has_explicit_bounded_defaults(self):
        self.assertEqual(TrajectoryBudget.parse().max_preview_frames, 12)
        self.assertEqual(TrajectoryBudget.parse({"max_capture_mib": 0}).max_capture_mib, 0)
        for value in ([], "auto", {"unknown": 1}, {"max_seconds": True}, {"max_seconds": "300"},
                      {"max_seconds": float("nan")}, {"max_seconds": float("inf")},
                      {"max_seconds": 10**1000}, {"max_model_evaluations": 3.5},
                      {"max_preview_frames": -1}, {"max_latent_mib": 2048}):
            with self.subTest(value=str(value)[:70]), self.assertRaises(ValueError):
                TrajectoryBudget.parse(value)

    def test_exact_resolution_and_shape_are_preserved(self):
        plan = plan_execution(width=768, height=512, steps=30, program=program())
        self.assertEqual(plan["latent_shape"], [1, 4, 64, 96])
        self.assertEqual((plan["width"], plan["height"]), (768, 512))
        self.assertEqual(plan["planned_model_evaluations"], 30)
        for size in (511, 0, -8, True, 512.0, 10**1000):
            with self.subTest(size=str(size)[:60]), self.assertRaises(ValueError):
                plan_execution(width=size, height=512, steps=30, program=program())

    def test_capture_counts_actual_representations(self):
        self.assertEqual(capture_frame_count(10, 30, "sparse:10,20,30|endpoints=1"), 3)
        self.assertEqual(capture_frame_count(10, 30, "sparse:10,20,29|endpoints=1"), 5)
        self.assertEqual(capture_frame_count(27, 30, "both"), 6)
        self.assertEqual(capture_frame_count(None, 30, "both"), 0)
        with self.assertRaises(ValueError):
            capture_frame_count(None, 30, "sparse:10,20|endpoints=0")

    def test_capture_frame_limit_refuses_instead_of_dropping(self):
        with self.assertRaisesRegex(ValueError, "max_preview_frames"):
            plan_execution(width=512, height=512, steps=30, program=program(),
                           output_after_step=1, representation="both")
        plan = plan_execution(width=512, height=512, steps=30, program=program(),
                              output_after_step=10, representation="sparse:10,20,29|endpoints=1")
        self.assertEqual(plan["intermediate_frames"], 5)
        self.assertEqual(plan["capture_reservation_bytes"], 5 * (65536 + 512 * 512 * 8))

    def test_capture_zero_and_actual_byte_budget(self):
        with self.assertRaisesRegex(ValueError, "max_capture_mib"):
            plan_execution(width=512, height=512, steps=30, program=program(),
                           output_after_step=29, representation="denoised",
                           budget={"max_capture_mib": 0})
        with self.assertRaisesRegex(ValueError, "max_capture_mib"):
            plan_execution(width=1024, height=1024, steps=30, program=program(),
                           output_after_step=10, representation="sparse:10,20,29|endpoints=1")
        self.assertEqual(plan_execution(width=512, height=512, steps=30, program=program(),
                                       budget={"max_capture_mib": 0})["intermediate_frames"], 0)

    def test_tensor_and_model_call_limits(self):
        with self.assertRaisesRegex(ValueError, "max_latent_mib"):
            plan_execution(width=4096, height=4096, steps=30, program=program(),
                           budget={"max_latent_mib": 1})
        with self.assertRaisesRegex(ValueError, "max_model_evaluations"):
            plan_execution(width=512, height=512, steps=30, program=program(),
                           budget={"max_model_evaluations": 29})
        branched = program(branch={"after_step": 2, "solver": "heun"})
        plan = plan_execution(width=512, height=512, steps=5, program=branched)
        self.assertEqual(plan["planned_model_evaluations"], 10)
        self.assertEqual(plan["estimated_working_tensor_bytes"], 16 * 65536)

    def test_vanilla_and_disabled_paths_do_not_admit_engine(self):
        self.assertIsNone(validate_trajectory_request({"sampler_name": "ddim"}, "sdkit3"))
        self.assertIsNone(validate_trajectory_request(
            {"trajectory_program": {"enabled": False}, "sampler_name": "ddim"}, "sdkit3"))

    def test_program_admission_preserves_raw_request(self):
        body = request()
        before = copy.deepcopy(body)
        p, budget, plan = validate_trajectory_request(body, "ed_classic")
        self.assertTrue(p.enabled)
        self.assertEqual(body, before)
        self.assertEqual(plan["width"], 512)
        self.assertEqual(budget.max_model_evaluations, 256)

    def test_foreign_backend_sampler_schedule_and_dimensions_refused(self):
        for backend in ("sdkit3", "webui", "ed_diffusers", "ed_classic_unverified"):
            with self.subTest(backend=backend), self.assertRaises(ValueError):
                validate_trajectory_request(request(), backend)
        for change in ({"sampler_name": "ddim"}, {"scheduler_name": "karras"},
                       {"width": 513}, {"width": "512"}, {"num_outputs": 2},
                       {"num_outputs": 1.0}, {"num_outputs": True},
                       {"seed": -1}, {"seed": "2"}, {"num_inference_steps": 0},
                       {"output_after_step": 31}, {"output_after_step": 1.5}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                validate_trajectory_request({**request(), **change}, "ed_classic")

    def test_unqualified_features_refused_explicitly(self):
        for field in ("control_image", "init_image_mask", "mask", "ref_images", "controlnet_filter", "use_controlnet_model",
                      "use_hypernetwork_model", "use_lora_model", "use_text_encoder_model", "use_embeddings_model",
                      "use_face_correction", "use_upscale", "init_image", "tiling"):
            with self.subTest(field=field), self.assertRaises(ValueError):
                validate_trajectory_request({**request(), field: "nonempty"}, "ed_classic")
        for field in ("circuit_bend", "trajectory"):
            with self.subTest(field=field), self.assertRaises(ValueError):
                validate_trajectory_request({**request(), field: {"enabled": True}}, "ed_classic")

    def test_decoder_must_preserve_requested_resolution(self):
        image = SimpleNamespace(size=(768, 512))
        self.assertEqual(validate_decoded_dimensions([image], 768, 512), [image])
        for actual in ((512, 768), (384, 256), None):
            with self.subTest(actual=actual), self.assertRaisesRegex(ValueError, "decoder returned.*requested"):
                validate_decoded_dimensions([SimpleNamespace(size=actual)], 768, 512)

    def model(self):
        return SimpleNamespace(parameterization="eps", channels=4, scale_factor=0.18215,
                               model=SimpleNamespace(conditioning_key="crossattn",
                                 diffusion_model=SimpleNamespace(in_channels=4, out_channels=4)))

    def test_actual_model_contract_not_filename_is_authority(self):
        model = self.model()
        cond = np.zeros((1, 77, 768), dtype=np.float32)
        latent = np.zeros((1, 4, 64, 96), dtype=np.float32)
        identity = validate_classic_model(model, cond, cond, latent)
        self.assertEqual(identity["latent_shape"], [1, 4, 64, 96])
        self.assertEqual(identity["model_family"], "sd1")
        for attr, value in (("parameterization", "v"), ("channels", 16), ("scale_factor", 1.0)):
            bad = self.model()
            setattr(bad, attr, value)
            with self.subTest(attr=attr), self.assertRaises(ValueError):
                validate_classic_model(bad, cond, cond, latent)
        with self.assertRaises(ValueError):
            validate_classic_model(model, np.zeros((1, 77, 1024)), cond, latent)
        with self.assertRaises(ValueError):
            validate_classic_model(model, cond, cond, np.zeros((1, 16, 64, 96)))
        model.model.conditioning_key = "hybrid"
        with self.assertRaises(ValueError):
            validate_classic_model(model, cond, cond, latent)


class ExecutionGuardTests(unittest.TestCase):
    def test_cancel_before_call_has_zero_actual_evaluations(self):
        calls = []
        guard = ExecutionGuard(cancel=lambda: True)
        fn = guard.wrap_model(lambda: calls.append(1))
        self.assertIs(fn.execution_guard, guard)
        with self.assertRaises(TrajectoryExecutionStopped) as caught:
            fn()
        self.assertTrue(caught.exception.cancelled)
        self.assertFalse(caught.exception.model_evaluation_started)
        self.assertEqual(calls, [])
        self.assertEqual(guard.model_evaluations, 0)

    def test_limit_does_not_launch_extra_native_call(self):
        calls = []
        guard = ExecutionGuard({"max_model_evaluations": 1})
        fn = guard.wrap_model(lambda: calls.append(1))
        fn()
        with self.assertRaises(TrajectoryExecutionStopped) as caught:
            fn()
        self.assertFalse(caught.exception.model_evaluation_started)
        self.assertEqual(calls, [1])
        self.assertEqual(guard.model_evaluations, 1)

    def test_time_exceeded_inside_call_preserves_actual_count(self):
        clock = [0.0]
        guard = ExecutionGuard({"max_seconds": 1}, clock=lambda: clock[0])
        def native():
            clock[0] = 1.25
            return 42
        with self.assertRaises(TrajectoryExecutionStopped) as caught:
            guard.wrap_model(native)()
        self.assertFalse(caught.exception.cancelled)
        self.assertTrue(caught.exception.model_evaluation_started)
        self.assertEqual(guard.model_evaluations, 1)

    def test_cancel_at_native_return_prevents_another_call(self):
        cancelled = [False]
        guard = ExecutionGuard(cancel=lambda: cancelled[0])
        def native():
            cancelled[0] = True
            return 42
        with self.assertRaises(TrajectoryExecutionStopped) as caught:
            guard.wrap_model(native)()
        self.assertTrue(caught.exception.cancelled)
        self.assertTrue(caught.exception.model_evaluation_started)

    def test_observed_memory_does_not_claim_isolated_peak(self):
        guard = ExecutionGuard(memory_probe=lambda: 123456)
        self.assertEqual(guard.wrap_model(lambda x: x + 1)(2), 3)
        self.assertEqual(guard.metadata()["observed_device_allocated_bytes"], 123456)
        self.assertIn("not isolated peak", guard.metadata()["memory_observation_scope"])


if __name__ == "__main__":
    unittest.main()
