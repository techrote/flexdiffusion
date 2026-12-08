#!/usr/bin/env python3
"""Plan, then explicitly run a source-bound TITAN RTX trajectory campaign.

The default operation writes requests only. It performs no HTTP requests and
loads no model. --run additionally requires a fresh GPU-ownership record,
the exact source SHA, a separately declared installed-server SHA, and a local
checkpoint to hash. Existing sample_render_policy.py remains authoritative.
"""
from __future__ import annotations

import argparse
import base64
import copy
import hashlib
import io
import ipaddress
import json
import os
from pathlib import Path, PurePosixPath
import re
import socket
import struct
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
SEEDS = (2, 3, 4, 5)
SOURCE_FILES = ("trajectory_program.py", "trajectory_engine.py", "trajectory_execution.py", "sampler_adapters.py")
BUDGET = {"max_latent_mib": 128, "max_capture_mib": 32, "max_preview_frames": 12, "max_model_evaluations": 256, "max_seconds": 300}
PROMPT = "an intricate botanical machine, iridescent glass leaves, copper filaments, layered stone, soft directional light, detailed artistic illustration"
NEGATIVE = "text, watermark, illegible details, low quality"
MAX_RESPONSE_BYTES = 64 * 1024 * 1024


def digest_file(path):
    sha = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            sha.update(block)
    return sha.hexdigest()


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + ".partial")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def checked_relative(root, value):
    if not isinstance(value, str) or "\\" in value or ":" in value:
        raise ValueError("Manifest paths must be portable relative paths")
    item = PurePosixPath(value)
    if item.is_absolute() or ".." in item.parts or not item.parts:
        raise ValueError("Manifest path escapes source directory")
    target = (Path(root) / Path(*item.parts)).resolve()
    if not target.is_relative_to(Path(root).resolve()):
        raise ValueError("Manifest path escapes source directory")
    return target


def verify_source(root, expected_sha):
    if not re.fullmatch(r"[0-9a-f]{40}", expected_sha or ""):
        raise ValueError("A full 40-character --source-sha is required")
    root = Path(root).resolve()
    manifest_path = root / "SOURCE-MANIFEST.json"
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("schema") != "flexdiffusion-source-manifest/v1" or manifest.get("source_sha") != expected_sha:
            raise ValueError("Source manifest version or SHA differs from expected source")
        entries = manifest.get("files")
        if not isinstance(entries, list) or not entries:
            raise ValueError("Empty source manifest")
        seen = set()
        for entry in entries:
            target = checked_relative(root, entry["path"])
            if entry["path"] in seen:
                raise ValueError("Duplicate manifest path")
            seen.add(entry["path"])
            if not target.is_file() or target.stat().st_size != entry["size"] or digest_file(target) != entry["sha256"]:
                raise ValueError("Source integrity mismatch: " + entry["path"])
        for name in SOURCE_FILES:
            if "ui/easydiffusion/" + name not in seen:
                raise ValueError("Manifest omitted a trajectory runtime module: " + name)
        kind = "verified source manifest"
    else:
        actual = subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip()
        if actual != expected_sha:
            raise ValueError("Checkout HEAD differs from expected source")
        dirty = subprocess.check_output(["git", "-C", str(root), "status", "--porcelain", "--untracked-files=no"], text=True)
        if dirty.strip():
            raise ValueError("Tracked source has local modifications; use a clean checkout or verified evaluator kit")
        kind = "clean tracked Git checkout"
    modules = {name: digest_file(root / "ui" / "easydiffusion" / name) for name in SOURCE_FILES}
    return {"source_sha": expected_sha, "verification": kind, "module_sha256": modules}


def compile_plan(model, prompt=PROMPT, negative=NEGATIVE, profile="balanced", recipe_ids=None):
    sys.path.insert(0, str(ROOT / "ui"))
    from easydiffusion.trajectory_program import TrajectoryProgram
    bank = json.loads((ROOT / "ui/media/trajectory-program-presets.json").read_text(encoding="utf-8"))
    if bank.get("schema") != "flexdiffusion-trajectory-presets/v1":
        raise ValueError("Unsupported preset bank")
    recipes = bank["recipes"]
    if recipe_ids:
        wanted = set(recipe_ids)
        recipes = [recipe for recipe in recipes if recipe["id"] in wanted]
        if {recipe["id"] for recipe in recipes} != wanted:
            raise ValueError("Unknown requested recipe id")
    if not recipes or len(recipes) > 32:
        raise ValueError("Campaign needs 1–32 recipes")
    if profile not in ("low", "balanced", "high"):
        raise ValueError("Unknown GPU memory profile")
    cases = []
    def request(seed, solver, steps=30):
        return {"prompt": prompt, "negative_prompt": negative, "seed": seed, "width": 512, "height": 512,
                "num_outputs": 1, "num_inference_steps": steps, "guidance_scale": 7.5, "sampler_name": solver,
                "use_stable_diffusion_model": model, "vram_usage_level": profile, "auto_vram_safety": False,
                "enable_vae_tiling": True, "stream_image_progress": False, "output_format": "png",
                "output_quality": 100, "output_lossless": True}
    for seed in SEEDS:
        for solver in ("euler", "heun"):
            cases.append({"id": "native-" + solver + "-seed" + str(seed), "role": "ordinary-reference",
                          "request": request(seed, solver), "compare_to": None})
        for recipe in recipes:
            evaluation = recipe["evaluation"]
            if evaluation["width"] != 512 or evaluation["height"] != 512 or evaluation["generation_seeds"] != list(SEEDS):
                raise ValueError("Recipe is outside the owner TITAN sample policy")
            program = TrajectoryProgram.from_dict(recipe["program"])
            steps = evaluation["steps"]
            program.validate_render(program.solver, steps, classic=True, txt2img=True)
            req = request(seed, program.solver, steps)
            req["trajectory_program"] = program.to_dict()
            req["trajectory_budget"] = copy.deepcopy(BUDGET)
            captures = evaluation.get("capture_steps", [5, 10, 15, 20, 25])
            if any(type(step) is not int or not 1 <= step < steps for step in captures) or len(set(captures)) != len(captures):
                raise ValueError("Invalid capture steps in preset")
            captures = sorted(captures)
            req["output_after_step"] = captures[0] if captures else steps
            req["intermediate_representation"] = "sparse:" + ",".join(map(str, captures)) + "|endpoints=1" if captures else "denoised"
            case_id = recipe["id"] + "-seed" + str(seed)
            compare = "native-" + program.solver + "-seed" + str(seed) if recipe["id"] in ("reference-euler", "reference-heun") else None
            cases.append({"id": case_id, "role": "authored", "intent": recipe["intent"], "program_sha256": program.fingerprint(),
                          "request": req, "compare_to": compare})
    for recipe in recipes:
        first = next(case for case in cases if case["id"] == recipe["id"] + "-seed2")
        repeat = copy.deepcopy(first)
        repeat.update(id=first["id"] + "-repeat", role="repeat", compare_to=first["id"])
        cases.append(repeat)
    if len(cases) > 164:
        raise ValueError("Campaign task ceiling exceeded")
    return {"schema": "flexdiffusion-trajectory-campaign/v1", "inference_status": "not-run",
            "hardware": "NVIDIA TITAN RTX", "dimensions": [512, 512], "generation_seeds": list(SEEDS),
            "case_count": len(cases), "cases": cases,
            "comparisons": "Neutral finals versus ordinary native sampler; seed-2 repeats compare every captured frame",
            "artistic_claim": "All creative outcomes are hypotheses until the owner reviews actual model outputs"}


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise RuntimeError("Unexpected HTTP redirect; local campaign requests never follow redirects")


def checked_base_url(value):
    url = urllib.parse.urlsplit(value)
    if url.scheme != "http" or url.username or url.password or url.path not in ("", "/") or url.query or url.fragment:
        raise ValueError("Use a plain loopback HTTP origin")
    if url.hostname != "localhost":
        try:
            if not ipaddress.ip_address(url.hostname).is_loopback:
                raise ValueError("Campaign server must be loopback")
        except ValueError as exc:
            raise ValueError("Campaign server must be loopback") from exc
    return urllib.parse.urlunsplit((url.scheme, url.netloc, "", "", ""))


def request_raw(base, path, payload=None, timeout=10):
    if not path.startswith("/") or path.startswith("//") or "://" in path:
        raise ValueError("Server returned a nonlocal API path")
    data = None if payload is None else canonical(payload).encode("utf-8")
    req = urllib.request.Request(base + path, data=data, method="POST" if data is not None else "GET",
                                 headers={"Accept": "application/json", "Content-Type": "application/json"})
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), NoRedirect())
    with opener.open(req, timeout=timeout) as response:
        body = response.read(MAX_RESPONSE_BYTES + 1)
    if len(body) > MAX_RESPONSE_BYTES:
        raise ValueError("Server response exceeded the bounded 64 MiB transport limit")
    return body


def request_json(base, path, payload=None, timeout=10):
    return json.loads(request_raw(base, path, payload, timeout))


def json_fragments(raw):
    text = raw.decode("utf-8")
    decoder = json.JSONDecoder()
    position = 0
    while position < len(text):
        while position < len(text) and text[position].isspace():
            position += 1
        if position == len(text):
            break
        value, position = decoder.raw_decode(text, position)
        yield value


def assert_server_idle(base):
    ping = request_json(base, "/ping")
    if ping.get("status") != "Online":
        raise RuntimeError("Local server is not idle; no campaign task was submitted")
    devices = ping.get("devices", {}).get("active", {})
    if len(devices) != 1:
        raise RuntimeError("Configure exactly one active TITAN RTX worker before this campaign")
    device_id, info = next(iter(devices.items()))
    if device_id == "cpu" or "TITAN RTX" not in str(info.get("name", "")).upper():
        raise RuntimeError("The active application worker is not the TITAN RTX")
    return ping


def recheck_ownership(record_path, initial_record):
    """Read a fresh operator check before each submission; never renew it here.

    GPU process exceptions were established by prepare_titan. Changing that
    list requires a new full preflight, rather than retaining revoked entries
    or admitting new ones partway through a campaign.
    """
    from sample_render_policy import validate_thread_check
    record = json.loads(Path(record_path).read_text(encoding="utf-8"))
    validate_thread_check(record)
    for field in ("desktop_processes", "idle_servers"):
        if record.get(field, []) != initial_record.get(field, []):
            raise RuntimeError("GPU process exceptions changed; start a new campaign with a fresh full preflight")
    return {"checked_at": time.time(), "record": record}


def run_one(base, request, timeout, evidence):
    task_id = None
    started = time.monotonic()
    try:
        queued = request_json(base, "/render", request)
        task_id = int(queued["task"])
        stream = queued["stream"]
        if stream != "/image/stream/" + str(task_id):
            raise RuntimeError("Unexpected task stream identity")
        evidence["queued"] = queued
        evidence["submission_status"] = "submitted"
        evidence["progress"] = []
        while time.monotonic() - started < timeout:
            try:
                raw = request_raw(base, stream, timeout=min(10, max(1, timeout - (time.monotonic() - started))))
                for item in json_fragments(raw):
                    if isinstance(item, dict) and item.get("status") in ("succeeded", "failed"):
                        return item
                    if isinstance(item, dict) and item.get("trajectory_observation"):
                        evidence["progress"].append(item["trajectory_observation"])
                        if len(evidence["progress"]) > 1000:
                            raise RuntimeError("Numerical observation ceiling exceeded")
            except urllib.error.HTTPError as exc:
                if exc.code != 425:
                    raise
            except (TimeoutError, socket.timeout):
                pass
            ping = request_json(base, "/ping?" + urllib.parse.urlencode({"session_id": request["session_id"]}))
            state = ping.get("tasks", {}).get(str(task_id))
            if state in ("error", "stopped"):
                # Preserve the actual cached final/error envelope if available.
                try:
                    return request_json(base, stream)
                except Exception:
                    raise RuntimeError("Application task entered " + state)
            time.sleep(.2)
        raise TimeoutError("Campaign request exceeded its wall-time limit")
    except BaseException:
        if task_id is not None:
            try:
                evidence["cancel_response"] = request_json(base, "/image/stop?" + urllib.parse.urlencode({"task": task_id}))
            except Exception as exc:
                evidence["cancel_error"] = str(exc)
        raise
    finally:
        evidence["elapsed_seconds"] = time.monotonic() - started


def source_attestation(metadata, source):
    actual = metadata.get("source_sha256", {})
    normalized = {Path(name.replace("\\", "/")).name: value for name, value in actual.items()}
    for name, expected in source["module_sha256"].items():
        if normalized.get(name) != expected:
            raise RuntimeError("Running trajectory module digest differs or is absent: " + name)
    return {"matched_module_sha256": source["module_sha256"],
            "scope": "Four active trajectory modules only; not a whole-server, package or model-weights attestation"}


def collect_images(response, case, output):
    from PIL import Image
    if response.get("status") != "succeeded":
        raise RuntimeError("Application returned a failed task envelope")
    images = response.get("output")
    if not isinstance(images, list) or not images or len(images) > 64:
        raise RuntimeError("Missing or unbounded image output")
    expected = case["request"]
    finals = [image for image in images if not image.get("is_intermediate", False)]
    if len(finals) != 1:
        raise RuntimeError("Expected exactly one final output")
    records = []
    for index, item in enumerate(images):
        encoded = item.get("data", "")
        if not isinstance(encoded, str):
            raise RuntimeError("Image data is absent")
        if encoded.startswith("data:"):
            encoded = encoded.split(",", 1)[1]
        raw = base64.b64decode(encoded, validate=True)
        if not raw.startswith(b"\x89PNG\r\n\x1a\n"):
            raise RuntimeError("Campaign requested PNG but received another format")
        with Image.open(io.BytesIO(raw)) as image:
            if image.size != (expected["width"], expected["height"]):
                raise RuntimeError("Requested resolution was not preserved")
            image.load()
            pixels = image.convert("RGB").tobytes()
        if item.get("seed", expected["seed"]) != expected["seed"]:
            raise RuntimeError("Output seed differs from requested seed")
        representation = item.get("intermediate_representation", "denoised" if item.get("is_intermediate") else "final")
        if representation not in ("denoised", "solver_state", "final"):
            raise RuntimeError("Unclassified image representation")
        if item.get("sampling_status", "complete") not in ("complete", "completed", "succeeded"):
            raise RuntimeError("Partial or recovered image does not pass qualification")
        step = int(item.get("output_step", expected["num_inference_steps"]))
        filename = case["id"] + "-" + str(index).zfill(2) + "-step" + str(step) + "-" + representation + ".png"
        (output / filename).write_bytes(raw)
        records.append({"path": filename, "step": step, "representation": representation, "is_intermediate": bool(item.get("is_intermediate")),
                        "file_sha256": hashlib.sha256(raw).hexdigest(), "rgb_sha256": hashlib.sha256(pixels).hexdigest(),
                        "width": expected["width"], "height": expected["height"], "seed": expected["seed"],
                        "observation": {key: value for key, value in item.items() if key not in ("data", "path", "path_abs")}})
    return records


def comparison(records, reference, all_frames):
    left = records if all_frames else [image for image in records if not image["is_intermediate"]]
    right = reference if all_frames else [image for image in reference if not image["is_intermediate"]]
    signatures = lambda images: [(image["step"], image["representation"], image["rgb_sha256"]) for image in images]
    return signatures(left) == signatures(right)


def execute(plan, args):
    base = checked_base_url(args.server)
    if args.server_source_sha != args.source_sha:
        raise ValueError("--server-source-sha must match the source-bound candidate")
    source = verify_source(ROOT, args.source_sha)
    if not args.thread_check or not args.checkpoint or not args.checkpoint.is_file():
        raise ValueError("--run requires --thread-check and an existing --checkpoint")
    # Import neither torch nor sdkit; the already installed local app owns inference.
    from sample_render_policy import prepare_titan, assert_no_other_compute
    preflight = prepare_titan(args.thread_check)
    ping = assert_server_idle(base)
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    provenance = {"source": source, "server_source_sha": args.server_source_sha, "server_source_scope": "operator declaration plus per-task active-module hashes",
                  "checkpoint_path": str(args.checkpoint.resolve()), "checkpoint_sha256": digest_file(args.checkpoint),
                  "checkpoint_scope": "Hash of operator-selected local checkpoint; corroborate resolved server model path in app log",
                  "preflight": preflight, "server_ping": ping, "created_unix": time.time()}
    plan["inference_status"] = "running"
    atomic_json(output / "campaign.json", plan)
    atomic_json(output / "provenance.json", provenance)
    results = {"schema": "flexdiffusion-trajectory-campaign-results/v1", "status": "running", "cases": []}
    by_id = {}
    session = "trajectory-lab-" + str(int(time.time()))
    try:
        for case in plan["cases"]:
            evidence = {"id": case["id"], "request": copy.deepcopy(case["request"]), "status": "running",
                        "submission_status": "not-submitted"}
            results["cases"].append(evidence)
            response = None
            evidence["ownership_check"] = recheck_ownership(args.thread_check, preflight["codex_thread_check"])
            evidence["gpu_processes_before"] = assert_no_other_compute()
            evidence["server_before"] = assert_server_idle(base)
            request = copy.deepcopy(case["request"])
            request["session_id"] = session
            request["request_id"] = case["id"]
            atomic_json(output / "results.json", results)
            response = run_one(base, request, args.timeout, evidence)
            # Retain metadata before checks so adverse evidence remains inspectable.
            evidence["response"] = {key: value for key, value in response.items() if key != "output"}
            if "trajectory_program" in request:
                if response.get("render_request", {}).get("trajectory_program") != request["trajectory_program"]:
                    raise RuntimeError("Server did not echo the exact authored program")
                metadata = response.get("sampling_metadata", {})
                evidence["source_attestation"] = source_attestation(metadata, source)
            images = collect_images(response, case, output)
            evidence["images"] = images
            if case["compare_to"]:
                reference = by_id.get(case["compare_to"])
                if reference is None or not comparison(images, reference["images"], case["role"] == "repeat"):
                    raise RuntimeError("Pixel comparison failed against " + case["compare_to"])
                evidence["comparison"] = {"reference": case["compare_to"], "scope": "all captured frames" if case["role"] == "repeat" else "final RGB pixels", "exact": True}
            evidence["status"] = "pass"
            by_id[case["id"]] = evidence
            atomic_json(output / "results.json", results)
            print("PASS", case["id"], flush=True)
        results["status"] = "software-and-pixel-checks-pass; artistic-review-pending"
        plan["inference_status"] = "executed"
    except BaseException as exc:
        if "response" in locals() and isinstance(response, dict):
            adverse = results["cases"][-1]["id"] + ".adverse-response.json"
            atomic_json(output / adverse, response)
            results["cases"][-1]["adverse_response"] = adverse
        results["status"] = "interrupted" if isinstance(exc, KeyboardInterrupt) else "failed"
        results["error"] = str(exc) or type(exc).__name__
        if results["cases"] and results["cases"][-1]["status"] == "running":
            results["cases"][-1]["status"] = results["status"]
        plan["inference_status"] = results["status"]
        raise
    finally:
        atomic_json(output / "results.json", results)
        atomic_json(output / "campaign.json", plan)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="Exact model identifier shown by the installed app")
    parser.add_argument("--output", required=True, type=Path, help="New output directory; existing data is never overwritten")
    parser.add_argument("--prompt", default=PROMPT)
    parser.add_argument("--negative-prompt", default=NEGATIVE)
    parser.add_argument("--vram-profile", choices=("low", "balanced", "high"), default="balanced")
    parser.add_argument("--preset", action="append", help="Optional preset IDs; defaults to the full bank")
    parser.add_argument("--run", action="store_true", help="Explicitly submit inference to an already running loopback server")
    parser.add_argument("--server", default="http://127.0.0.1:9000")
    parser.add_argument("--source-sha")
    parser.add_argument("--server-source-sha")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--thread-check", type=Path)
    parser.add_argument("--timeout", type=float, default=360)
    args = parser.parse_args(argv)
    if not 1 <= args.timeout <= 3600:
        parser.error("--timeout must be within 1–3600 seconds")
    plan = compile_plan(args.model, args.prompt, args.negative_prompt, args.vram_profile, args.preset)
    if args.run:
        execute(plan, args)
    else:
        args.output.mkdir(parents=True, exist_ok=False)
        atomic_json(args.output / "campaign.json", plan)
        print("PLAN ONLY:", plan["case_count"], "requests written; no server contacted, no model loaded")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
