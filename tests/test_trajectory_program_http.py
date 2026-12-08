"""Production HTTP/worker/dispatcher/engine tests with synthetic model inputs.

The real FastAPI route, RenderTask, sdkit backend, k-diffusion dispatch, new
trajectory engine, collector, result serializer and stream endpoint execute.
Checkpoint loading, text conditioning and VAE decoding are explicit synthetic
fixtures. These are CPU application tests, never full-model image evidence.
"""

from contextlib import ExitStack
import importlib.util
import os
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO / "ui"), str(REPO / "tests")]
os.environ.setdefault("SD_UI_PATH", str(REPO / "ui"))

HAS_NATIVE = all(importlib.util.find_spec(name) is not None for name in ("torch", "sdkit"))
if os.environ.get("FLEX_REQUIRE_NATIVE") == "1" and not HAS_NATIVE:
    raise RuntimeError("FLEX_REQUIRE_NATIVE=1 requires the installed CPU torch/sdkit runtime; HTTP engine tests cannot skip")


@unittest.skipUnless(HAS_NATIVE, "CPU classic runtime unavailable; mandatory native CI forbids this skip")
class TrajectoryProgramHttpTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from test_sampler_http import RenderHttpContractTests
        # Reuse setup/transport, without inheriting and rerunning its old tests.
        RenderHttpContractTests.setUpClass.__func__(cls)
        cls.post_render = RenderHttpContractTests.post_render
        import torch
        cls.torch = torch

    def payload(self):
        return {
            "session_id": "trajectory-program-http",
            "prompt": "synthetic CPU integration fixture",
            "negative_prompt": "",
            "use_stable_diffusion_model": "synthetic-sd1-no-checkpoint",
            "sampler_name": "euler", "scheduler_name": "simple",
            "width": 64, "height": 64, "num_outputs": 1,
            "num_inference_steps": 6, "seed": 2,
            "output_after_step": 1,
            "intermediate_representation": "sparse:1,3,5|endpoints=1",
            "stream_image_progress": True,
            "output_format": "png",
            "trajectory_program": {
                "version": 1, "enabled": True, "name": "HTTP fork fixture", "solver": "euler",
                "handoffs": [{"after_step": 3, "solver": "heun"}], "noise_seed": 123,
                "branch": {
                    "after_step": 2, "solver": "heun", "noise_seed": 321, "noise_memory": 0.5,
                    "churn": {"points": [{"at": 0, "value": 2}]},
                    "noise_scale": {"points": [{"at": 0, "value": 0.6}]},
                    "exchange": {"points": [{"at": 0, "value": 0.3}]},
                    "mask": {"kind": "linear", "axis": "x", "start": 0.25, "end": 0.75},
                },
            },
        }

    def enqueue_real(self, payload):
        """Keep the production enqueue response; replace scheduler insertion."""
        from easydiffusion import task_manager
        queued = []
        with patch.object(task_manager, "enqueue_task", side_effect=queued.append), \
             patch.object(self.server.app, "getConfig", return_value={"backend": "ed_classic"}), \
             patch.object(self.server.app, "save_to_config"):
            response = self.client.post("/render", json=payload)
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(len(queued), 1)
        self.assertEqual(response.json()["stream"], f"/image/stream/{queued[0].id}")
        return response, queued[0]

    def run_synthetic_worker(self, task, *, cancel_on_call=None, nonfinite_on_call=None,
                             decoded_size=None, intermediate_size=None, cancel_on_decode=False):
        """Use the real production backend and ContextVar dispatcher end to end."""
        torch = self.torch
        from PIL import Image
        from sdkit.generate.sampler import k_samplers
        from easydiffusion import backend_manager, model_manager, runtime, task_manager
        from easydiffusion.backends import sdkit_common

        events, native_requests = [], []
        model = SimpleNamespace(
            device=torch.device("cpu"), num_timesteps=1000, parameterization="eps", channels=4,
            scale_factor=0.18215, calls=0,
            model=SimpleNamespace(conditioning_key="crossattn",
                                  diffusion_model=SimpleNamespace(in_channels=4, out_channels=4)),
        )
        model.betas = torch.linspace(0.00085, 0.012, 1000)
        model.alphas_cumprod = torch.cumprod(1 - model.betas, 0)
        model.alphas_cumprod_prev = torch.cat((torch.ones(1), model.alphas_cumprod[:-1]))

        def apply_model(x, t, cond):
            model.calls += 1
            events.append(("model", model.calls))
            if cancel_on_call == model.calls:
                # This is exactly the flag set by the production /image/stop
                # route. It must be seen even during the last branch call.
                task.error = StopAsyncIteration("Synthetic owner stop during final branch call")
            if nonfinite_on_call == model.calls:
                return torch.full_like(x, float("nan"))
            return torch.sin(x * 0.3) * 0.1 + t.reshape(-1, 1, 1, 1) * 0.00001

        model.apply_model = apply_model
        context = SimpleNamespace(
            models={"stable-diffusion": model}, model_paths={"stable-diffusion": "synthetic-sd1-no-checkpoint"},
            test_diffusers=False, torch_device=torch.device("cpu"), device="cpu", device_name="CPU fixture",
            stop_processing=False, output_step_results=[], sampling_metadata={}, output_step_warnings=[],
        )

        def synthetic_decode(latent, label, size):
            events.append((label, model.calls, tuple(latent.shape)))
            if cancel_on_decode:
                task.error = StopAsyncIteration("Synthetic owner stop during VAE decode")
            shade = int(abs(float(latent.mean().item())) * 31) % 256
            # A deterministic tile is a VAE substitute, not a diffusion image.
            return [Image.new("RGB", size, (shade, 31, 127))]

        def fake_checkpoint_frontend(ctx, callback=None, **request):
            native_requests.append(dict(request))
            height, width = request["height"] // 8, request["width"] // 8
            noise = torch.randn((1, 4, height, width), generator=torch.Generator(device="cpu").manual_seed(request["seed"]))
            cond = torch.ones((1, 77, 768), dtype=noise.dtype)
            uncond = torch.zeros_like(cond)
            # The sampler module and dispatcher are real. Do not replace the
            # sampler kernel, sampling_session, engine or collector here.
            result = k_samplers.sample(
                ctx, sampler_name=request["sampler_name"], noise=noise,
                batch_size=1, shape=(4, height, width), steps=request["num_inference_steps"],
                cond=cond, uncond=uncond, guidance_scale=request["guidance_scale"], callback=callback,
            )
            events.append(("sampler_return", model.calls))
            return synthetic_decode(result, "final_decode", decoded_size or (request["width"], request["height"]))

        def decode_intermediate(ctx, latent):
            return synthetic_decode(latent, "intermediate_decode", intermediate_size or (task.render_request.width, task.render_request.height))

        generate_spy = Mock(wraps=sdkit_common.generate_images)
        backend = SimpleNamespace(
            __name__="ed_classic",
            ed_info={"capabilities": {"trajectory_program": True, "output_after_step": True,
                                      "circuit_bend": True, "trajectory_capture": True}},
            set_options=sdkit_common.set_options, generate_images=generate_spy,
            stop_rendering=sdkit_common.stop_rendering, filter_images=sdkit_common.filter_images,
        )
        audit = SimpleNamespace(context=context, model=model, events=events,
                                native_requests=native_requests, generate_spy=generate_spy)
        # Expose adverse traces even when task.run raises (e.g. a wrong VAE size).
        self.last_audit = audit
        with ExitStack() as stack:
            for owner, name, replacement in [
                (runtime, "context", context), (backend_manager, "backend", backend),
                (task_manager, "current_state_error", None),
                (task_manager, "current_state", task_manager.ServerStates.Online),
            ]:
                stack.enter_context(patch.object(owner, name, replacement))
            for owner, name in [
                (model_manager, "resolve_model_paths"), (model_manager, "reload_models_if_necessary"),
                (model_manager, "fail_if_models_did_not_load"), (task_manager, "keep_task_alive"),
                (sdkit_common, "gc"),
            ]:
                stack.enter_context(patch.object(owner, name))
            stack.enter_context(patch.object(runtime, "set_vram_optimizations", return_value=False))
            stack.enter_context(patch.object(self.server.app, "getConfig", return_value={"backend": "ed_classic"}))
            stack.enter_context(patch.dict(sdkit_common.opts, {}, clear=True))
            stack.enter_context(patch("sdkit.generate.generate_images", side_effect=fake_checkpoint_frontend))
            stack.enter_context(patch.object(sdkit_common, "latent_samples_to_images", side_effect=decode_intermediate))
            task.run()
        return audit

    def test_valid_program_queues_with_exact_dimensions_seed_branch_and_budget(self):
        payload = self.payload()
        payload["trajectory_budget"] = {"max_model_evaluations": 20, "max_preview_frames": 5}
        response, queued = self.post_render(payload)
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(len(queued), 1)
        request = queued[0].render_request
        self.assertEqual((request.width, request.height, request.seed), (64, 64, 2))
        self.assertEqual(request.trajectory_program.branch.after_step, 2)
        self.assertEqual(request.trajectory_program.branch.noise_seed, 321)
        self.assertEqual(request.trajectory_budget["max_model_evaluations"], 20)
        self.assertEqual(request.intermediate_representation, "sparse:1,3,5|endpoints=1")

    def test_invalid_dimensions_seed_budget_and_backend_fail_before_enqueue(self):
        variants = [
            {"width": 65}, {"width": 64.5}, {"seed": True}, {"num_outputs": 2},
            {"trajectory_budget": {"max_preview_frames": 4}},
            {"trajectory_budget": {"max_model_evaluations": 14}},
            {"scheduler_name": "karras"}, {"ref_images": ["unsupported-reference"]},
        ]
        for variant in variants:
            with self.subTest(variant=variant):
                response, queued = self.post_render({**self.payload(), **variant})
                self.assertEqual(response.status_code, 400, response.text)
                self.assertEqual(queued, [])
        with patch.object(self.server, "enqueue_task") as enqueue, \
             patch.object(self.server.app, "getConfig", return_value={"backend": "ed_diffusers"}), \
             patch.object(self.server.app, "save_to_config"):
            response = self.client.post("/render", json=self.payload())
        self.assertEqual(response.status_code, 400, response.text)
        enqueue.assert_not_called()

    def test_worker_rechecks_changed_backend_before_loading_any_model(self):
        from easydiffusion import backend_manager, model_manager, runtime
        _, task = self.enqueue_real(self.payload())
        with patch.object(runtime, "context", SimpleNamespace()), \
             patch.object(backend_manager, "backend", SimpleNamespace(__name__="easydiffusion.backends.sdkit3")), \
             patch.object(self.server.app, "getConfig", return_value={"backend": "sdkit3"}), \
             patch.object(model_manager, "resolve_model_paths") as resolve, \
             patch.object(model_manager, "reload_models_if_necessary") as reload:
            with self.assertRaisesRegex(ValueError, "ed_classic"):
                task.run()
        resolve.assert_not_called()
        reload.assert_not_called()

    def test_plain_generation_strips_program_budget_and_cancel_hook(self):
        payload = self.payload()
        payload.pop("trajectory_program")
        payload.update(output_after_step=None, intermediate_representation="both", stream_image_progress=False,
                       trajectory_budget={"max_model_evaluations": 1})
        _, task = self.enqueue_real(payload)
        audit = self.run_synthetic_worker(task)
        submitted = audit.generate_spy.call_args.kwargs
        for field in ("trajectory_program", "trajectory_budget", "trajectory_cancel"):
            self.assertNotIn(field, submitted)
        self.assertEqual(audit.model.calls, 6)
        self.assertEqual(len(task.response["output"]), 1)
        self.assertNotIn("trajectory_success", task.response)

    def test_http_worker_real_dispatch_engine_capture_and_stream(self):
        from easydiffusion import task_manager
        response, task = self.enqueue_real(self.payload())
        audit = self.run_synthetic_worker(task)
        result = task.response
        metadata = result["sampling_metadata"]
        self.assertTrue(result["trajectory_success"])
        self.assertEqual(metadata["status"], "complete")
        self.assertEqual(metadata["completed_steps"], 6)
        self.assertEqual(metadata["model_evaluations"], 15)
        self.assertEqual(metadata["execution"]["model_evaluations"], 15)
        self.assertEqual(audit.model.calls, 15)
        self.assertEqual(len(metadata["trace"]), 6)
        self.assertEqual(metadata["trace"][2]["branch_solver"], "heun")
        self.assertEqual(metadata["trajectory_program"]["branch"]["noise_seed"], 321)
        self.assertEqual(metadata["model_contract"]["latent_shape"], [1, 4, 8, 8])
        self.assertEqual(len(metadata["source_sha256"]["trajectory_engine.py"]), 64)
        self.assertEqual(metadata["trajectory_execution_plan"]["intermediate_frames"], 5)
        self.assertFalse(task.task_data.stream_image_progress)
        self.assertEqual([(image["output_step"], image["intermediate_representation"]) for image in result["output"]],
                         [(1, "denoised"), (1, "solver_state"), (3, "denoised"),
                          (5, "denoised"), (5, "solver_state"), (6, "final")])
        self.assertTrue(all(image["seed"] == 2 for image in result["output"]))
        labels = [event[0] for event in audit.events]
        self.assertEqual(labels.count("final_decode"), 1)
        self.assertEqual(labels.count("intermediate_decode"), 5)
        self.assertGreater(labels.index("final_decode"), max(i for i, label in enumerate(labels) if label == "model"))
        self.assertGreater(labels.index("intermediate_decode"), labels.index("sampler_return"))
        for field in ("trajectory_program", "trajectory_budget", "trajectory_cancel", "output_after_step"):
            self.assertNotIn(field, audit.native_requests[0])
        with patch.object(task_manager, "get_cached_task", return_value=task):
            streamed = self.client.get(response.json()["stream"])
            self.assertEqual(streamed.status_code, 200, streamed.text)
            self.assertIn('"trajectory_observation"', streamed.text)
            self.assertIn('"sampling_metadata"', streamed.text)
            cached = self.client.get(response.json()["stream"])
        self.assertEqual(cached.status_code, 200, cached.text)
        self.assertEqual(cached.json()["render_request"]["trajectory_program"]["branch"]["after_step"], 2)
        self.assertTrue(cached.json()["trajectory_success"])

    def test_stop_during_final_branch_call_prevents_final_or_preview_decode(self):
        _, task = self.enqueue_real(self.payload())
        audit = self.run_synthetic_worker(task, cancel_on_call=15)
        self.assertEqual(audit.model.calls, 15)
        self.assertIsInstance(task.error, StopAsyncIteration)
        self.assertEqual(task.response["sampling_metadata"]["status"], "cancelled")
        self.assertEqual(task.response["sampling_metadata"]["completed_steps"], 5)
        self.assertFalse(task.response["trajectory_success"])
        self.assertEqual(task.response["output"], [])
        self.assertFalse(any(event[0].endswith("decode") for event in audit.events))

    def test_wrong_final_vae_dimensions_are_a_failure_without_resizing(self):
        _, task = self.enqueue_real(self.payload())
        with self.assertRaisesRegex(ValueError, "decoder returned.*requested"):
            self.run_synthetic_worker(task, decoded_size=(32, 64))
        self.assertIsNone(task.response)
        self.assertEqual(self.last_audit.events[-1][0], "final_decode")
        self.assertEqual((task.render_request.width, task.render_request.height), (64, 64))

    def test_wrong_intermediate_vae_dimensions_are_a_failure(self):
        _, task = self.enqueue_real(self.payload())
        with self.assertRaisesRegex(ValueError, "decoder returned.*requested"):
            self.run_synthetic_worker(task, intermediate_size=(64, 32))
        self.assertIsNone(task.response)
        self.assertEqual(self.last_audit.context.sampling_metadata["status"], "failed")
        self.assertIsNone(self.last_audit.context.partial_x_samples)
        self.assertEqual(self.last_audit.events[-1][0], "intermediate_decode")


    def test_wrong_retained_state_vae_dimensions_are_also_a_failure(self):
        payload = self.payload()
        payload.update(output_after_step=None, intermediate_representation="both")
        _, task = self.enqueue_real(payload)
        with self.assertRaisesRegex(ValueError, "decoder returned.*requested"):
            self.run_synthetic_worker(task, nonfinite_on_call=1, intermediate_size=(32, 64))
        self.assertEqual(self.last_audit.model.calls, 1)
        self.assertIsNone(task.response)
        self.assertIsNone(self.last_audit.context.partial_x_samples)
        self.assertEqual((task.render_request.width, task.render_request.height), (64, 64))
        self.assertEqual(self.last_audit.events[-1][0], "intermediate_decode")

    def test_owner_stop_during_retained_state_decode_discards_partial_output(self):
        payload = self.payload()
        payload.update(output_after_step=None, intermediate_representation="both")
        _, task = self.enqueue_real(payload)
        audit = self.run_synthetic_worker(task, nonfinite_on_call=1, cancel_on_decode=True)
        self.assertEqual(audit.model.calls, 1)
        self.assertIsInstance(task.error, StopAsyncIteration)
        self.assertFalse(task.response["trajectory_success"])
        self.assertEqual(task.response["sampling_metadata"]["status"], "cancelled")
        self.assertEqual(task.response["output"], [])
        self.assertIsNone(audit.context.partial_x_samples)


if __name__ == "__main__":
    unittest.main()
