"""Source-kit and campaign qualification using synthetic data, never a model."""
import copy
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import sys
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import build_trajectory_evaluator as kit
import trajectory_lab_campaign as campaign


class CampaignTests(unittest.TestCase):
    def test_full_plan_is_68_bounded_requests_without_transport(self):
        with patch.object(campaign, "request_raw", side_effect=AssertionError("Plan contacted the server")):
            plan = campaign.compile_plan("test-model")
        self.assertEqual(plan["inference_status"], "not-run")
        self.assertEqual(plan["case_count"], 68)
        self.assertEqual(len({case["id"] for case in plan["cases"]}), 68)
        self.assertEqual(sum(case["role"] == "ordinary-reference" for case in plan["cases"]), 8)
        self.assertEqual(sum(case["role"] == "repeat" for case in plan["cases"]), 12)
        for case in plan["cases"]:
            req = case["request"]
            self.assertIn(req["seed"], (2, 3, 4, 5))
            self.assertEqual((req["width"], req["height"], req["num_outputs"]), (512, 512, 1))
            self.assertEqual(req["use_stable_diffusion_model"], "test-model")
            if case["role"] == "ordinary-reference":
                self.assertNotIn("trajectory_program", req)
            else:
                self.assertTrue(req["trajectory_program"]["enabled"])
                self.assertEqual(req["trajectory_budget"], campaign.BUDGET)

    def test_preset_filter_preserves_native_controls_and_repeat(self):
        plan = campaign.compile_plan("m", recipe_ids=["reference-euler"], profile="low")
        self.assertEqual(plan["case_count"], 13)
        self.assertTrue(all(case["request"]["vram_usage_level"] == "low" for case in plan["cases"]))
        self.assertTrue(all(case["request"]["auto_vram_safety"] is False for case in plan["cases"]))
        with self.assertRaises(ValueError):
            campaign.compile_plan("m", recipe_ids=["unknown-preset"])

    def test_network_origin_is_loopback_and_cannot_embed_credentials(self):
        for value in ("http://127.0.0.1:9000", "http://localhost:9000/", "http://[::1]:9000"):
            self.assertTrue(campaign.checked_base_url(value).startswith("http://"))
        for value in ("https://127.0.0.1:9000", "http://example.org", "http://192.168.1.2", "http://user:pass@localhost", "http://localhost/path", "http://localhost?next=remote"):
            with self.assertRaises(ValueError, msg=value):
                campaign.checked_base_url(value)

    def test_fragment_parser_retains_actual_numerical_and_final_envelopes(self):
        raw = b'{"step":3,"trajectory_observation":{"sigma":0.5}}\n {"status":"succeeded","output":[]}'
        fragments = list(campaign.json_fragments(raw))
        self.assertEqual(fragments[0]["trajectory_observation"]["sigma"], .5)
        self.assertEqual(fragments[1]["status"], "succeeded")

    def test_deadline_cancels_only_the_submitted_task(self):
        calls = []
        def response(base, path, payload=None, timeout=10):
            calls.append((path, payload))
            return {"task": 123, "stream": "/image/stream/123"} if path == "/render" else {"stopped": 123}
        evidence = {}
        with patch.object(campaign, "request_json", side_effect=response):
            with self.assertRaises(TimeoutError):
                campaign.run_one("http://127.0.0.1:9000", {"session_id": "owned"}, 0, evidence)
        self.assertEqual([item[0] for item in calls], ["/render", "/image/stop?task=123"])
        self.assertEqual(evidence["cancel_response"], {"stopped": 123})

    def test_task_stream_identity_cannot_escape_to_another_endpoint(self):
        def response(base, path, payload=None, timeout=10):
            return {"task": 123, "stream": "https://example.org/stream"} if path == "/render" else {}
        with patch.object(campaign, "request_json", side_effect=response):
            with self.assertRaisesRegex(RuntimeError, "stream identity"):
                campaign.run_one("http://127.0.0.1:9000", {"session_id": "owned"}, 1, {})

    def test_active_worker_must_be_one_idle_titan(self):
        good = {"status": "Online", "devices": {"active": {"cuda": {"name": "NVIDIA TITAN RTX"}}}}
        with patch.object(campaign, "request_json", return_value=good):
            self.assertEqual(campaign.assert_server_idle("http://127.0.0.1:9000"), good)
        bad = [dict(good, status="Rendering"), {"status": "Online", "devices": {"active": {"cpu": {"name": "CPU"}}}},
               {"status": "Online", "devices": {"active": {"cuda": {"name": "TITAN RTX"}, "cpu": {"name": "CPU"}}}}]
        for value in bad:
            with patch.object(campaign, "request_json", return_value=value):
                with self.assertRaises(RuntimeError):
                    campaign.assert_server_idle("http://127.0.0.1:9000")

    def test_ownership_record_is_reread_without_automatic_timestamp_renewal(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "ownership.json"
            record = {"checked_at": time.time(), "titan_available": True, "notes": "Synthetic test inspection"}
            path.write_text(json.dumps(record), encoding="utf-8")
            checked = campaign.recheck_ownership(path, record)
            self.assertEqual(checked["record"]["checked_at"], record["checked_at"])
            self.assertEqual(json.loads(path.read_text())["checked_at"], record["checked_at"])
            for change in ({"checked_at": time.time() - 301}, {"titan_available": False},
                           {"desktop_processes": [{"pid": 5, "process_name": "new-process"}]}):
                path.write_text(json.dumps({**record, **change}), encoding="utf-8")
                with self.assertRaises(RuntimeError):
                    campaign.recheck_ownership(path, record)

    def test_expired_ownership_after_first_case_blocks_second_submission(self):
        import sample_render_policy
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); record_path = root / "ownership.json"; checkpoint = root / "fixture.ckpt"
            checkpoint.write_bytes(b"not model weights; test fixture only")
            record = {"checked_at": time.time(), "titan_available": True, "notes": "Synthetic test inspection"}
            record_path.write_text(json.dumps(record), encoding="utf-8")
            args = SimpleNamespace(server="http://127.0.0.1:9000", source_sha="a" * 40, server_source_sha="a" * 40,
                                   thread_check=record_path, checkpoint=checkpoint, output=root / "results", timeout=10)
            plan = {"cases": [{"id": name, "role": "ordinary-reference", "request": {}, "compare_to": None}
                              for name in ("first", "must-not-submit")]}
            def first_case(*_args):
                record_path.write_text(json.dumps({**record, "checked_at": time.time() - 301}), encoding="utf-8")
                return {"status": "succeeded", "output": []}
            with patch.object(campaign, "verify_source", return_value={"source_sha": "a" * 40}), \
                 patch.object(sample_render_policy, "prepare_titan", return_value={"codex_thread_check": record}), \
                 patch.object(sample_render_policy, "assert_no_other_compute", return_value=[]), \
                 patch.object(campaign, "assert_server_idle", return_value={"status": "Online"}), \
                 patch.object(campaign, "collect_images", return_value=[]), \
                 patch.object(campaign, "run_one", side_effect=first_case) as submit:
                with self.assertRaisesRegex(RuntimeError, "fresh"):
                    campaign.execute(plan, args)
            self.assertEqual(submit.call_count, 1)
            result = json.loads((args.output / "results.json").read_text(encoding="utf-8"))
            self.assertEqual(result["cases"][0]["status"], "pass")
            self.assertEqual(result["cases"][1]["status"], "failed")
            self.assertEqual(result["cases"][1]["submission_status"], "not-submitted")

    def test_active_module_source_hashes_must_all_match(self):
        expected = {name: hashlib.sha256(name.encode()).hexdigest() for name in campaign.SOURCE_FILES}
        self.assertEqual(campaign.source_attestation({"source_sha256": expected}, {"module_sha256": expected})["matched_module_sha256"], expected)
        wrong = dict(expected, **{"trajectory_engine.py": "0" * 64})
        for value in (wrong, {}, {"trajectory_engine.py": expected["trajectory_engine.py"]}):
            with self.assertRaises(RuntimeError):
                campaign.source_attestation({"source_sha256": value}, {"module_sha256": expected})

    def test_pixels_and_dimensions_are_checked_before_comparison(self):
        from PIL import Image
        import base64
        image = Image.new("RGB", (512, 512), (20, 30, 40))
        buffer = io.BytesIO()
        image.save(buffer, format="PNG")
        payload = base64.b64encode(buffer.getvalue()).decode("ascii")
        response = {"status": "succeeded", "output": [{"data": payload, "seed": 2, "output_step": 30, "intermediate_representation": "final"}]}
        case = {"id": "synthetic-test", "request": {"width": 512, "height": 512, "seed": 2, "num_inference_steps": 30}}
        with tempfile.TemporaryDirectory() as tmp:
            records = campaign.collect_images(response, case, Path(tmp))
            self.assertEqual(records[0]["rgb_sha256"], hashlib.sha256(image.tobytes()).hexdigest())
            self.assertTrue(campaign.comparison(records, records, True))
            bad = copy.deepcopy(case); bad["request"]["width"] = 768
            with self.assertRaisesRegex(RuntimeError, "resolution"):
                campaign.collect_images(response, bad, Path(tmp))
            partial = copy.deepcopy(response); partial["output"][0]["sampling_status"] = "cancelled"
            with self.assertRaisesRegex(RuntimeError, "Partial"):
                campaign.collect_images(partial, case, Path(tmp))

    def test_fixed_seed_repeats_compare_every_captured_representation(self):
        first = [{"step": 5, "representation": "denoised", "rgb_sha256": "a", "is_intermediate": True},
                 {"step": 30, "representation": "final", "rgb_sha256": "b", "is_intermediate": False}]
        changed = copy.deepcopy(first); changed[0]["rgb_sha256"] = "changed"
        self.assertTrue(campaign.comparison(first, changed, False))
        self.assertFalse(campaign.comparison(first, changed, True))


class SourceKitTests(unittest.TestCase):
    def fixture(self, root):
        files = []
        for name in kit.REQUIRED:
            path = root / name; path.parent.mkdir(parents=True, exist_ok=True)
            data = ("source fixture: " + name).encode(); path.write_bytes(data)
            files.append({"path": name, "size": len(data), "sha256": hashlib.sha256(data).hexdigest()})
        manifest = {"schema": "flexdiffusion-source-manifest/v1", "source_sha": "a" * 40, "files": files}
        manifest_path = root / "SOURCE-MANIFEST.json"
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
        return manifest_path

    def test_source_manifest_verifies_bytes_and_detects_tampering(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); self.fixture(root)
            source = campaign.verify_source(root, "a" * 40)
            self.assertEqual(len(source["module_sha256"]), 4)
            (root / "ui/easydiffusion/trajectory_engine.py").write_text("changed")
            with self.assertRaisesRegex(ValueError, "integrity mismatch"):
                campaign.verify_source(root, "a" * 40)

    def test_source_paths_reject_traversal_absolute_and_windows_drive(self):
        with tempfile.TemporaryDirectory() as tmp:
            for value in ("../escape", "/absolute", "C:/escape", "ui\\escape", ""):
                with self.assertRaises(ValueError):
                    campaign.checked_relative(Path(tmp), value)
                with self.assertRaises(ValueError):
                    kit.safe_path(Path(tmp), value)

    def test_kit_is_deterministic_verified_and_refuses_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "source"; root.mkdir(); manifest = self.fixture(root)
            output = Path(tmp) / "first.zip"
            first = kit.build(root, output, "a" * 40, manifest)
            second = kit.build(root, Path(tmp) / "second.zip", "a" * 40, manifest)
            self.assertEqual(first["sha256"], second["sha256"])
            with self.assertRaises(FileExistsError):
                kit.build(root, output, "a" * 40, manifest)
            extracted = Path(tmp) / "unpacked"
            with zipfile.ZipFile(output) as archive:
                archive.extractall(extracted)
            directory = next(extracted.iterdir())
            self.assertEqual(campaign.verify_source(directory, "a" * 40)["source_sha"], "a" * 40)

    def test_partial_archive_is_preserved(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "source"; root.mkdir(); manifest = self.fixture(root)
            output = Path(tmp) / "kit.zip"; partial = Path(str(output) + ".partial"); partial.write_text("existing evidence")
            with self.assertRaises(FileExistsError):
                kit.build(root, output, "a" * 40, manifest)
            self.assertEqual(partial.read_text(), "existing evidence")


if __name__ == "__main__":
    unittest.main()
