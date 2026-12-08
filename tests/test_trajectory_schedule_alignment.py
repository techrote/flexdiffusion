"""Refuse equal-timestep solvers whose actual latent alpha scales disagree."""
import importlib.util
import os
import pathlib
import sys
import unittest
from types import SimpleNamespace

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "ui"))
from easydiffusion.sampler_mixing import require_shared_schedule


@unittest.skipUnless(importlib.util.find_spec("torch") is not None or os.environ.get("FLEX_REQUIRE_NATIVE") == "1",
                     "Native Torch runtime not installed")
class SamplerAlignmentTests(unittest.TestCase):
    def pair(self):
        import torch
        import numpy as np
        first = SimpleNamespace(ddim_timesteps=[1, 251, 501],
                                ddim_alphas=torch.tensor([0.9, 0.5, 0.1]),
                                ddim_alphas_prev=np.array([0.99, 0.9, 0.5]),
                                ddim_sqrt_one_minus_alphas=torch.tensor([0.1, 0.5, 0.9]),
                                ddim_sigmas=torch.zeros(3))
        second = SimpleNamespace(**{k: v.clone() if isinstance(v, torch.Tensor) else v.copy()
                                    for k, v in vars(first).items()})
        return first, second

    def test_shared_alphas_allow_explicit_ddim_eta_noise(self):
        first, second = self.pair()
        second.ddim_sigmas.fill_(0.2)
        require_shared_schedule(first, second, 3)

    def test_each_alpha_component_must_match_even_with_identical_timesteps(self):
        for name in ("ddim_alphas", "ddim_alphas_prev", "ddim_sqrt_one_minus_alphas"):
            first, second = self.pair()
            getattr(second, name)[1] += 0.01
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, name):
                require_shared_schedule(first, second, 3)

    def test_dtype_shape_nonfinite_and_missing_arrays_are_not_coerced(self):
        import torch
        for value in (torch.zeros(2), torch.zeros(3, dtype=torch.float64),
                      torch.tensor([0.9, float("nan"), 0.1]), None):
            first, second = self.pair()
            second.ddim_alphas = value
            with self.subTest(value=value), self.assertRaises(ValueError):
                require_shared_schedule(first, second, 3)

    def test_equal_but_invalid_alpha_shapes_or_integer_types_refused(self):
        import torch
        for value in (torch.zeros(2), torch.ones(3, dtype=torch.int64)):
            first, second = self.pair()
            first.ddim_alphas = value
            second.ddim_alphas = value.clone()
            with self.subTest(value=value), self.assertRaises(ValueError):
                require_shared_schedule(first, second, 3)

    def test_wrong_timesteps_or_completed_count_refused(self):
        first, second = self.pair()
        with self.assertRaises(ValueError):
            require_shared_schedule(first, second, 4)
        second.ddim_timesteps[1] += 1
        with self.assertRaises(ValueError):
            require_shared_schedule(first, second, 3)

    def test_native_numpy_alpha_previous_is_not_silently_cast(self):
        import numpy as np
        import torch
        first, second = self.pair()
        second.ddim_alphas_prev = second.ddim_alphas_prev.astype(np.float32)
        with self.assertRaises(ValueError):
            require_shared_schedule(first, second, 3)
        second.ddim_alphas_prev = torch.from_numpy(first.ddim_alphas_prev)
        with self.assertRaises(ValueError):
            require_shared_schedule(first, second, 3)


if __name__ == "__main__":
    unittest.main()
