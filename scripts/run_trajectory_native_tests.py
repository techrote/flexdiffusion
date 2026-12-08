"""Run the complete numerical/application CPU suite with a strict no-skip gate."""
import os
import pathlib
import sys
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "ui"), str(ROOT / "tests")]
os.environ["FLEX_REQUIRE_NATIVE"] = "1"
os.environ.setdefault("SD_UI_PATH", str(ROOT / "ui"))
import torch
import sdkit
from sdkit.generate.sampler import default_samplers, k_samplers, unipc_samplers

if torch.cuda.is_available():
    raise SystemExit("This qualification is CPU-only; do not use an occupied or unapproved GPU")
assert "plms" in default_samplers.samplers and "ddim" in default_samplers.samplers
assert "heun" in k_samplers.samplers and "unipc_snr" in unipc_samplers.samplers

suite = unittest.defaultTestLoader.discover(str(ROOT / "tests"), pattern="test_trajectory*.py")
suite.addTests(unittest.defaultTestLoader.loadTestsFromName("test_sampler_http"))
result = unittest.TextTestRunner(verbosity=2).run(suite)
if result.skipped:
    for test, reason in result.skipped:
        print("FORBIDDEN SKIP:", test, reason, file=sys.stderr)
raise SystemExit(0 if result.wasSuccessful() and not result.skipped else 1)
