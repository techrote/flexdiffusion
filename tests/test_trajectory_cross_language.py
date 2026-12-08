"""Cross-language authoring contracts against the actual browser helper.

Run explicitly with Python, NumPy, Pydantic and Node installed. No DOM, model,
Torch runtime or GPU is used. Missing Node fails rather than silently skipping
the comparison gate.
"""

import json
from pathlib import Path
import random
import shutil
import subprocess
import sys
import unittest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "ui"))
from easydiffusion.trajectory_program import SpatialMask, TrajectoryProgram


def browser_evaluate(payload, expression):
    node = shutil.which("node")
    if node is None:
        raise RuntimeError("The Python/JavaScript trajectory comparison requires Node; no checks were skipped")
    script = (
        "const fs=require('fs'); "
        "const ui=require('./ui/plugins/ui/trajectory-program.plugin.js'); "
        "const input=JSON.parse(fs.readFileSync(0,'utf8')); "
        "process.stdout.write(JSON.stringify(" + expression + "));"
    )
    result = subprocess.run([node, "-e", script], cwd=REPO, input=json.dumps(payload, allow_nan=False),
                            check=True, capture_output=True, text=True, timeout=30)
    return json.loads(result.stdout)


class CrossLanguageTests(unittest.TestCase):
    def test_actual_latent_mask_samples_match_on_square_and_rectangular_grids(self):
        rng = random.Random(2042)
        cases = []
        for kind in ["uniform", "linear", "radial", "band"]:
            for index in range(8):
                mask = SpatialMask(
                    kind=kind, axis="xy"[index % 2], start=rng.uniform(0, 0.45), end=rng.uniform(0.55, 1),
                    center_x=rng.random(), center_y=rng.random(), radius=rng.uniform(0.05, 0.8),
                    feather=0 if index % 3 == 0 else rng.uniform(0.01, 0.4), invert=bool(index % 2),
                )
                height, width = [(7, 13), (13, 7), (64, 64), (21, 41)][index % 4]
                actual = mask.array(height, width)
                for y, x in [(0, 0), (height // 2, width // 2), (height - 1, width - 1), (height // 3, width // 4)]:
                    cases.append({"mask": mask.dict(), "height": height, "width": width, "y": y, "x": x,
                                  "expected": float(actual[y, x])})
        values = browser_evaluate(cases,
            "input.map(c=>ui.maskValue(c.mask,(c.x+.5)/c.width,(c.y+.5)/c.height,c.width,c.height))")
        self.assertEqual(len(values), 128)
        for case, value in zip(cases, values):
            with self.subTest(kind=case["mask"]["kind"], grid=(case["height"], case["width"]), point=(case["y"], case["x"])):
                self.assertAlmostEqual(value, case["expected"], delta=1e-12)

    def test_all_preset_temporal_controls_match_the_backend_plan(self):
        bank = json.loads((REPO / "ui" / "media" / "trajectory-program-presets.json").read_text(encoding="utf-8"))
        programs = [item["program"] for item in bank["recipes"]]
        timelines = browser_evaluate(programs, "input.map(p=>ui.timeline(ui.validateProgram(p,30),30))")
        keys = ["update", "completed_before", "progress", "solver", "churn", "noise_scale", "branch_solver", "exchange"]
        self.assertEqual(len(timelines), len(programs))
        for program, actual in zip(programs, timelines):
            expected = TrajectoryProgram.from_dict(program).resolved_timeline(30)
            self.assertEqual(len(actual), 30)
            for a, b in zip(actual, expected):
                for key in keys:
                    with self.subTest(recipe=program["name"], update=b["update"], control=key):
                        if isinstance(b[key], float):
                            self.assertAlmostEqual(a[key], b[key], delta=1e-12)
                        else:
                            self.assertEqual(a[key], b[key])

    def test_default_is_disabled_and_representative_invalid_programs_are_refused(self):
        bad = [
            {"enabled": "true"}, {"enabled": 1}, {"version": True}, {"version": 2},
            {"noise_seed": True}, {"noise_seed": "123"}, {"noise_memory": "0.5"},
            {"name": " "}, {"name": "🎨" * 81}, {"solver": "plms"}, {"sigma_schedule": [1, 0]},
            {"handoffs": [{"after_step": 3, "solver": "heun"}, {"after_step": 3, "solver": "euler"}]},
            {"branch": {"after_step": 30}},
            {"branch": {"after_step": 5, "handoffs": [{"after_step": 5, "solver": "euler"}]}},
            {"branch": {"after_step": 5, "mask": {"radius": 0}}},
            {"churn": {"points": [{"at": 0, "value": 101}]}},
            {"branch": {"after_step": 5, "exchange": {"points": [{"at": 0, "value": 1.01}]}}},
        ]
        actual = browser_evaluate(bad,
            "({enabled:ui.validateProgram({},30).enabled,accepted:input.map(p=>{try{ui.validateProgram(p,30);return true}catch(_){return false}})})")
        self.assertFalse(TrajectoryProgram().enabled)
        self.assertEqual(actual["enabled"], TrajectoryProgram().enabled)
        self.assertEqual(actual["accepted"], [False] * len(bad))
        for program in bad:
            with self.subTest(program=program), self.assertRaises(ValueError):
                TrajectoryProgram.from_dict(program).validate_steps(30)


if __name__ == "__main__":
    unittest.main()
