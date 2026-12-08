#!/usr/bin/env python3
"""Run bounded, repeatable trajectory experiments without a trained model.

The denoiser below is an explicit nonlinear, spatially coupled numerical
fixture. Outputs are latent arrays and scalar traces, not generated artwork.
Use --backend torch for the actual production tensor operations on CPU;
neither mode downloads weights, contacts a server or selects a GPU.
"""

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ui"))

from easydiffusion.trajectory_engine import TrajectoryRunner, planned_model_evaluations
from easydiffusion.trajectory_execution import ExecutionGuard, TrajectoryBudget
from easydiffusion.trajectory_program import TrajectoryProgram


def source_digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def array_digest(value):
    values = value.detach().cpu().numpy() if hasattr(value, "detach") else value
    signature = json.dumps({"shape": list(values.shape), "dtype": str(values.dtype)}, sort_keys=True).encode()
    return hashlib.sha256(signature + values.tobytes(order="C")).hexdigest()


def as_numpy(value):
    return value.detach().cpu().numpy() if hasattr(value, "detach") else value


def synthetic_target(height, width):
    yy, xx = np.meshgrid((np.arange(height) + 0.5) / height,
                         (np.arange(width) + 0.5) / width, indexing="ij")
    return np.stack([
        0.35 * np.sin(2 * math.pi * (xx * (channel + 1) + yy * 0.5))
        + 0.25 * np.cos(2 * math.pi * (yy * (channel + 2) - xx * 0.5))
        for channel in range(4)
    ])[None, ...].astype(np.float64)


def make_fixture(backend, seed, steps, height, width):
    # sigma list is exact, positive, decreasing and ends at zero. The raw
    # Gaussian is scaled once here. The engine must never scale it again.
    sigmas = np.concatenate((np.geomspace(4.0, 0.03, steps), np.zeros(1))).astype(np.float64)
    x = np.random.default_rng(seed).standard_normal((1, 4, height, width)) * sigmas[0]
    target = synthetic_target(height, width)
    if backend == "torch":
        import torch
        x, sigmas, target = torch.from_numpy(x), torch.from_numpy(sigmas), torch.from_numpy(target)
        def denoiser(state, sigma):
            spatial = state * 0.22 + torch.roll(state, 1, dims=-1) * 0.08 + torch.roll(state, 1, dims=-2) * 0.06
            return torch.tanh(spatial + target / (1 + sigma.reshape(-1, 1, 1, 1) ** 2))
    else:
        def denoiser(state, sigma):
            spatial = state * 0.22 + np.roll(state, 1, axis=-1) * 0.08 + np.roll(state, 1, axis=-2) * 0.06
            return np.tanh(spatial + target / (1 + sigma.reshape(-1, 1, 1, 1) ** 2))
    return denoiser, x, sigmas


def execute(backend, seed, steps, height, width, program):
    model, x, sigmas = make_fixture(backend, seed, steps, height, width)
    guard = ExecutionGuard(TrajectoryBudget.parse({"max_model_evaluations": 256, "max_seconds": 60}))
    metadata = {}
    runner = TrajectoryRunner(
        guard.wrap_model(model), x, sigmas, program, metadata=metadata,
        identity={"model_family": "sd1", "prediction_type": "epsilon", "latent_format": "sd1x_4ch_f8",
                  "test_model": "explicit-nonlinear-spatial-fixture-v1"},
    )
    fork_state = array_digest(runner.x) if program.branch and program.branch.after_step == 0 else None
    while runner.completed_steps < runner.steps:
        runner.step()
        if program.branch and runner.completed_steps == program.branch.after_step:
            fork_state = array_digest(runner.x)
    return runner.x, metadata, fork_state


def save_report(report, destination):
    text = json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n"
    if destination == "-":
        sys.stdout.write(text)
        return
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=destination.parent,
                                     prefix=destination.name + ".", suffix=".tmp", delete=False) as handle:
        handle.write(text)
        temporary = Path(handle.name)
    temporary.replace(destination)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("numpy", "torch"), default="numpy")
    parser.add_argument("--recipes", type=Path, default=ROOT / "ui/media/trajectory-program-presets.json")
    parser.add_argument("--output", default="-")
    parser.add_argument("--height", type=int, default=16, help="Synthetic latent height; not an image request")
    parser.add_argument("--width", type=int, default=24, help="Synthetic latent width; not an image request")
    parser.add_argument("--seeds", default="2,3,4,5")
    args = parser.parse_args(argv)
    if not 1 <= args.height <= 128 or not 1 <= args.width <= 128 or args.height * args.width > 16384:
        parser.error("Synthetic grids must be within 1..128 on each side and at most 16,384 cells")
    try:
        seeds = [int(value) for value in args.seeds.split(",")]
    except ValueError:
        parser.error("--seeds must be comma-separated uint32 integers")
    if not 1 <= len(seeds) <= 8 or len(set(seeds)) != len(seeds) or any(not 0 <= seed < 2 ** 32 for seed in seeds):
        parser.error("Provide 1..8 distinct uint32 seeds")
    bank = json.loads(args.recipes.read_text(encoding="utf-8"))
    if bank.get("schema") != "flexdiffusion-trajectory-presets/v1":
        parser.error("Unsupported trajectory preset bank schema")
    recipes = bank.get("recipes")
    if not isinstance(recipes, list) or not 1 <= len(recipes) <= 32:
        parser.error("Preset banks must contain 1..32 recipes")
    try:
        revision = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True,
                                  capture_output=True, timeout=5, check=False).stdout.strip() or None
        status = subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, text=True,
                                capture_output=True, timeout=5, check=False)
        tree_clean = not bool(status.stdout.strip()) if status.returncode == 0 else None
    except (OSError, subprocess.TimeoutExpired):
        revision = None
        tree_clean = None
    report = {
        "schema": "flexdiffusion-trajectory-numerical-campaign/v1",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "source_revision": revision,
        "working_tree_clean": tree_clean,
        "source_binding": "source_sha256 binds the executed files; a dirty checkout revision is only its base",
        "backend": args.backend, "device": "cpu",
        "fixture": "Explicit tanh of weighted current/right/down latents plus a periodic target/(1+sigma^2)",
        "inference_status": "not-run; no trained model or VAE",
        "visual_quality_status": "unqualified; scalar fixture differences are not artistic-quality evidence",
        "latent_shape": [1, 4, args.height, args.width], "dtype": "float64",
        "seeds": seeds, "recipe_count": len(recipes),
        "source_sha256": {
            name: source_digest(ROOT / name) for name in (
                "ui/easydiffusion/trajectory_engine.py", "ui/easydiffusion/trajectory_program.py",
                "ui/easydiffusion/trajectory_execution.py",
                "scripts/trajectory_numerical_campaign.py",
            )
        },
        "recipe_bank_sha256": source_digest(args.recipes),
        "scope": [
            "Exact repeated outputs and actual traces on the same CPU backend",
            "Finite primary and branch updates, bounded model-call and walltime budgets",
            "Same-sigma common-prefix forks and exact zero/full exchange endpoints covered separately in unit tests",
            "Full model checkpoint compatibility and TITAN RTX/Firefox acceptance remain separate gates",
        ],
        "cases": [], "errors": [], "verdict": "pass",
    }
    baselines = {}
    for recipe in recipes:
        try:
            program = TrajectoryProgram(**recipe["program"])
            if not program.enabled:
                raise ValueError("A campaign recipe must explicitly enable its trajectory program")
            steps = int(recipe["evaluation"]["steps"])
            if not 1 <= steps <= 100 or planned_model_evaluations(program, steps) > 256:
                raise ValueError("A recipe exceeds the campaign's 100-update/256-evaluation ceiling")
            program.validate_steps(steps)
            for seed in seeds:
                key = (seed, steps)
                if key not in baselines:
                    baselines[key] = {}
                    for solver in ("euler", "heun"):
                        result, _, _ = execute(args.backend, seed, steps, args.height, args.width,
                                               TrajectoryProgram(enabled=True, solver=solver))
                        baselines[key][solver] = as_numpy(result).copy()
                first, metadata, fork_state = execute(args.backend, seed, steps, args.height, args.width, program)
                second, repeat_metadata, repeat_fork = execute(args.backend, seed, steps, args.height, args.width, program)
                first, second = as_numpy(first), as_numpy(second)
                expected_nfe = planned_model_evaluations(program, steps)
                repeated = bool(np.array_equal(first, second))
                trace_repeated = metadata["trace"] == repeat_metadata["trace"]
                reference = baselines[key]["euler"]
                delta = first - reference
                denominator = max(float(np.linalg.norm(reference.reshape(-1))), 1e-30)
                passed = (repeated and trace_repeated and fork_state == repeat_fork
                          and metadata["model_evaluations"] == expected_nfe
                          and metadata["completed_updates"] == steps and metadata["status"] == "complete"
                          and bool(np.isfinite(first).all()))
                neutral = None
                if recipe["id"] in ("reference-euler", "reference-heun"):
                    solver = recipe["id"].split("-")[-1]
                    neutral = bool(np.array_equal(first, baselines[key][solver]))
                    passed = passed and neutral
                report["cases"].append({
                    "recipe_id": recipe["id"], "name": recipe["name"], "seed": seed,
                    "steps": steps, "program_sha256": program.fingerprint(), "final_sha256": array_digest(first),
                    "schedule_sha256": metadata["schedule_sha256"], "fork_state_sha256": fork_state,
                    "repeat_exact": repeated, "trace_repeat_exact": trace_repeated,
                    "neutral_reference_exact": neutral, "finite": bool(np.isfinite(first).all()),
                    "expected_nfe": expected_nfe, "actual_nfe": metadata["model_evaluations"],
                    "nfe_by_lane": metadata["model_evaluations_by_lane"],
                    "relative_l2_to_euler": float(np.linalg.norm(delta.reshape(-1))) / denominator,
                    "max_abs_to_euler": float(np.max(np.abs(delta))),
                    "primary_rms": metadata["trace"][-1]["primary_rms"],
                    "trace": metadata["trace"], "verdict": "pass" if passed else "fail",
                })
                if not passed:
                    report["verdict"] = "fail"
        except Exception as error:
            report["errors"].append({"recipe_id": recipe.get("id"), "error": f"{type(error).__name__}: {error}"})
            report["verdict"] = "fail"
    report["case_count"] = len(report["cases"])
    report["passed_cases"] = sum(case["verdict"] == "pass" for case in report["cases"])
    save_report(report, args.output)
    if args.output != "-":
        print(f"{report['verdict'].upper()}: {report['passed_cases']}/{report['case_count']} synthetic cases; "
              f"{len(report['errors'])} errors; report={args.output}")
    return 0 if report["verdict"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())

