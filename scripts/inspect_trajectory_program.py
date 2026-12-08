#!/usr/bin/env python3
"""Inspect a trajectory program without loading torch, a model or a render server."""

import argparse
import json
import os
from pathlib import Path
import sys
import tempfile

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "ui"))
from easydiffusion.trajectory_program import TrajectoryProgram

PRESETS = REPO / "ui" / "media" / "trajectory-program-presets.json"


def load_bank():
    bank = json.loads(PRESETS.read_text(encoding="utf-8"))
    if bank.get("schema") != "flexdiffusion-trajectory-presets/v1":
        raise ValueError("Unsupported trajectory preset-bank schema")
    return bank


def inspect_program(program, steps, width, height):
    """Authoring plan only: the backend still validates actual model/sigma state."""
    for label, value in (("Width", width), ("Height", height)):
        if isinstance(value, bool) or not isinstance(value, int) or value < 8 or value % 8:
            raise ValueError(f"{label} must be a positive multiple of 8; this tool never rounds the request")
    program.validate_steps(steps)
    latent_height, latent_width = height // 8, width // 8
    timeline = program.resolved_timeline(steps)
    mask = None
    if program.branch is not None:
        values = program.branch.mask.array(latent_height, latent_width)
        mask = {
            "shape": [latent_height, latent_width],
            "minimum": float(values.min()),
            "maximum": float(values.max()),
            "mean": float(values.mean()),
            "nonzero_cells": int((values > 0).sum()),
            "full_weight_cells": int((values == 1).sum()),
            "total_cells": int(values.size),
        }
    # One Euler call per update. Heun adds a correction except at sigma=0;
    # the application engine, not this authoring plan, owns actual NFE evidence.
    primary_evaluations = sum(1 + (row["solver"] == "heun" and row["update"] < steps) for row in timeline)
    branch_evaluations = sum(1 + (row["branch_solver"] == "heun" and row["update"] < steps)
                             for row in timeline if row["branch_active"])
    return {
        "schema": "flexdiffusion-trajectory-plan/v1",
        "evidence_type": "authored-plan-not-an-execution-log",
        "program_fingerprint": program.fingerprint(),
        "program": program.to_dict(),
        "requested_resolution": {"width": width, "height": height},
        "expected_latent_grid": {"channels": 4, "height": latent_height, "width": latent_width},
        "steps": steps,
        "mask_summary": mask,
        "planned_denoiser_evaluations": {
            "primary": primary_evaluations,
            "branch": branch_evaluations,
            "total": primary_evaluations + branch_evaluations,
            "assumption": "same fixed sigma timetable with one final zero; no cancellation or model retries",
        },
        "timeline": timeline,
        "limitations": [
            "No model inference, GPU use or checkpoint loading was performed.",
            "Actual model family, precision, conditioning and sigma compatibility remain worker checks.",
            "A spatial latent mask does not guarantee locality in the final decoded image.",
            "A program hash identifies authored controls, not a model, runtime or exact image.",
        ],
    }


def write_json(path, value):
    """Replace a requested output atomically without leaving a partial plan."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    data = json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=destination.parent,
                                         prefix="." + destination.name + ".", suffix=".tmp", delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, destination)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--list", action="store_true", help="list authored recipe ids")
    source.add_argument("--preset", help="load a recipe from the bundled bank")
    source.add_argument("--program", type=Path, help="load a bare trajectory_program JSON object")
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--width", type=int, default=512)
    parser.add_argument("--height", type=int, default=512)
    parser.add_argument("--output", type=Path, help="write an atomic JSON plan instead of stdout")
    args = parser.parse_args(argv)
    try:
        if args.list:
            for recipe in load_bank()["recipes"]:
                print(f"{recipe['id']}: {recipe['name']}")
            return 0
        if args.preset:
            matches = [item for item in load_bank()["recipes"] if item["id"] == args.preset]
            if not matches:
                raise ValueError(f"Unknown trajectory preset: {args.preset}")
            payload = matches[0]["program"]
        else:
            payload = json.loads(args.program.read_text(encoding="utf-8"))
        program = TrajectoryProgram.from_dict(payload)
        report = inspect_program(program, args.steps, args.width, args.height)
        if args.output:
            write_json(args.output, report)
            print(f"Authored plan written: {args.output}")
        else:
            print(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False))
        return 0
    except (ValueError, OSError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    raise SystemExit(main())
