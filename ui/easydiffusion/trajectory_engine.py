"""An opt-in, same-schedule Euler/Heun trajectory instrument.

Input x is an already sigma-scaled NCHW latent, not initial noise and not a
serialized observation. Handoffs occur between completed updates of the same
exact sigma tensor. Euler and Heun carry no cross-update solver history;
PLMS/LMS histories and ancestral or foreign latent states are not accepted.

An optional lane forks the actual primary state at a completed-update boundary.
It evolves independently with the same model, conditioning, latent layout and
schedule. A bounded analytic mask can exchange its updated state into the
primary only at their common next sigma.

Torch is imported lazily. NumPy runs bounded synthetic-denoiser experiments;
its random stream is not asserted to match Torch or to perform model inference.

Euler/Heun update order follows k-diffusion 0.0.12, sampling.py, commit:
5b3af030dd83e0297272d861c19477735d0317ec
https://github.com/crowsonkb/k-diffusion/blob/5b3af030dd83e0297272d861c19477735d0317ec/k_diffusion/sampling.py

The upstream equations are used under this notice:
Copyright (c) 2022 Katherine Crowson

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in
all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
THE SOFTWARE.
"""

from contextlib import nullcontext
from copy import deepcopy
from dataclasses import dataclass, field
import hashlib
import json
import math
from numbers import Integral

from easydiffusion.circuit_bend import ExperimentalSamplingStopped
from easydiffusion.trajectory_program import MAX_STEPS, TrajectoryProgram


ENGINE_VERSION = "same-schedule-euler-heun/1"
SINGLE_LANE_LATENT_EQUIVALENTS = 12
BRANCHED_LATENT_EQUIVALENTS = 16
BRANCHED_FP16_LATENT_EQUIVALENTS = 20


def estimate_working_set_bytes(shape, itemsize, branch=False):
    """Conservative additional latent storage; not model or full VRAM peak.

    Includes inputs, noise memory, mask, predictions, derivatives and
    Heun/exchange/metric temporaries. No GPU snapshots accumulate during a run.
    A caller retaining an explicit in-process checkpoint owns up to four
    further latent buffers and must account for them separately.
    """
    if len(shape) != 4 or any(isinstance(n, bool) or not isinstance(n, Integral) or n < 1 for n in shape):
        raise ValueError("Trajectory storage requires a nonempty NCHW shape")
    if isinstance(itemsize, bool) or not isinstance(itemsize, Integral) or itemsize not in (2, 4, 8):
        raise ValueError("Trajectory element size must be 2, 4 or 8 bytes")
    factor = (BRANCHED_FP16_LATENT_EQUIVALENTS if branch and itemsize == 2 else
              BRANCHED_LATENT_EQUIVALENTS if branch else SINGLE_LANE_LATENT_EQUIVALENTS)
    return math.prod(shape) * int(itemsize) * factor


def planned_model_evaluations(program, steps):
    """Exact predictor/corrector count for an uninterrupted program."""
    program.validate_steps(steps)
    count = 0
    for update in range(1, steps + 1):
        count += 1 + int(program.solver_at(update) == "heun" and update < steps)
        if program.branch is not None and update > program.branch.after_step:
            count += 1 + int(program.solver_at(update, branch=True) == "heun" and update < steps)
    return count


class TrajectoryProgramStopped(ExperimentalSamplingStopped):
    """An unsuccessful termination at the last committed finite boundary."""

    def __init__(self, latent, completed_steps, reason, metadata=None):
        RuntimeError.__init__(self, f"Trajectory program stopped: {reason}; retained the last completed finite state")
        self.latent, self.completed_steps, self.reason = latent, completed_steps, reason
        self.metadata = dict(metadata or {})


class TrajectoryCancelled(TrajectoryProgramStopped):
    pass


class _ArrayOps:
    """Small array substrate; the caller owns model inference."""

    def __init__(self, value):
        self.torch = None
        if type(value).__module__.split(".")[0] == "torch":
            import torch
            if not isinstance(value, torch.Tensor) or value.dtype not in (torch.float16, torch.float32, torch.float64):
                raise ValueError("Trajectory tensors require float16, float32 or float64")
            self.module = self.torch = torch
            self.backend, self.device, self.itemsize = "torch", value.device, value.element_size()
        else:
            import numpy as np
            if not isinstance(value, np.ndarray) or value.dtype not in (np.float16, np.float32, np.float64):
                raise ValueError("Trajectory tensors require floating Torch tensors or NumPy arrays")
            self.module = np
            self.backend, self.device, self.itemsize = "numpy", "cpu", value.dtype.itemsize
        self.dtype = value.dtype

    def is_array(self, value):
        return isinstance(value, self.torch.Tensor if self.torch is not None else self.module.ndarray)

    def clone(self, value):
        return value.detach().clone().contiguous() if self.torch is not None else value.copy(order="C")

    def finite(self, value):
        return bool(self.module.isfinite(value).all())

    @staticmethod
    def scalar(value):
        return float(value.item())

    def bytes(self, value):
        return (value.detach().cpu().contiguous().numpy() if self.torch is not None else value).tobytes(order="C")

    def signature(self, value):
        if not self.is_array(value):
            return None
        return tuple(value.shape), str(value.dtype), str(value.device) if self.torch is not None else "cpu"

    def ones(self, batch):
        if self.torch is not None:
            return self.torch.ones((batch,), dtype=self.dtype, device=self.device)
        return self.module.ones((batch,), dtype=self.dtype)

    def no_grad(self):
        return self.torch.no_grad() if self.torch is not None else nullcontext()

    def mask(self, mask, reference):
        if self.torch is not None:
            return mask.tensor(reference)
        height, width = reference.shape[-2:]
        return mask.array(height, width).astype(self.dtype).reshape(1, 1, height, width)

    def mix(self, current, donor, weight, mask):
        if weight == 0:
            return current
        alpha = mask * weight
        # Subtract/add at alpha=1 can round away from the actual donor.
        # Exact hard-mask endpoints matter for neutral/reference comparisons.
        if self.dtype == (self.torch.float16 if self.torch is not None else self.module.float16):
            # Finite opposite-sign fp16 values can overflow donor-current even
            # when their convex combination is zero. Accumulate in owned
            # fp32 work buffers; never mutate either lane or the stored mask.
            if self.torch is not None:
                mixed, contribution, fraction = current.float(), donor.float(), alpha.float()
                mixed.mul_(1 - fraction)
                contribution.mul_(fraction)
                mixed.add_(contribution)
                del contribution
                mixed = mixed.to(dtype=self.dtype)
            else:
                mixed = current.astype(self.module.float32)
                contribution = donor.astype(self.module.float32)
                fraction = alpha.astype(self.module.float32)
                mixed *= 1 - fraction
                contribution *= fraction
                mixed += contribution
                del contribution
                mixed = mixed.astype(self.dtype)
        else:
            mixed = (1 - alpha) * current + alpha * donor
        return self.module.where(alpha == 0, current, self.module.where(alpha == 1, donor, mixed))

    def rms(self, value, other=None):
        """Stable scalar RMS; avoids overflow from squaring finite fp16 values."""
        maximum = self.scalar(self.module.abs(value).max())
        if other is not None:
            maximum = max(maximum, self.scalar(self.module.abs(other).max()))
        if maximum == 0:
            return 0.0
        normalized = value / maximum
        if other is not None:
            normalized = normalized - other / maximum
        if self.torch is not None:
            if normalized.dtype == self.torch.float16:
                normalized = normalized.float()
            mean_square = self.scalar((normalized * normalized).mean())
        else:
            mean_square = float(self.module.mean(normalized * normalized, dtype=self.module.float64))
        return maximum * math.sqrt(mean_square)


def _digest_array(ops, value):
    digest = hashlib.sha256()
    digest.update(repr(ops.signature(value)).encode("utf-8"))
    digest.update(ops.bytes(value))
    return digest.hexdigest()


def _conditioning_digest(value):
    """Bind same-run snapshots to actual conditioning values."""
    digest = hashlib.sha256()

    def visit(item):
        if item is None or isinstance(item, (str, bool, int, float)):
            digest.update(json.dumps(item, allow_nan=False, ensure_ascii=True).encode("utf-8"))
        elif isinstance(item, dict):
            if any(not isinstance(key, str) for key in item):
                raise ValueError("Trajectory conditioning mappings require string keys")
            digest.update(b"{")
            for key in sorted(item):
                visit(key)
                visit(item[key])
            digest.update(b"}")
        elif isinstance(item, (list, tuple)):
            digest.update(b"[")
            for child in item:
                visit(child)
                digest.update(b",")
            digest.update(b"]")
        else:
            ops = _ArrayOps(item)
            digest.update(_digest_array(ops, item).encode("ascii"))

    visit(value)
    return digest.hexdigest()


@dataclass(frozen=True)
class _NoiseCheckpoint:
    generator_state: object = field(repr=False)
    previous: object = field(repr=False)
    draws: int


class _PrivateNoise:
    """Private stationary Gaussian AR(1) stream; no global RNG changes."""

    def __init__(self, ops, shape, seed, memory):
        self.ops, self.shape, self.memory = ops, shape, memory
        self.generator = (ops.torch.Generator(device=ops.device).manual_seed(seed) if ops.torch is not None
                          else ops.module.random.default_rng(seed))
        self.previous, self.draws = None, 0

    def next(self):
        if self.memory == 1 and self.previous is not None:
            return self.previous
        if self.ops.torch is not None:
            fresh = self.ops.torch.randn(self.shape, dtype=self.ops.dtype, device=self.ops.device,
                                         generator=self.generator)
        else:
            fresh = self.generator.standard_normal(self.shape).astype(self.ops.dtype)
        self.draws += 1
        if self.previous is not None and self.memory > 0:
            fresh = self.memory * self.previous + math.sqrt(1 - self.memory ** 2) * fresh
        self.previous = fresh
        return fresh

    def checkpoint(self):
        state = (self.generator.get_state().clone() if self.ops.torch is not None
                 else deepcopy(self.generator.bit_generator.state))
        previous = self.ops.clone(self.previous) if self.previous is not None else None
        return _NoiseCheckpoint(state, previous, self.draws)

    def restore(self, state):
        if self.ops.torch is not None:
            self.generator.set_state(state.generator_state.clone())
        else:
            self.generator.bit_generator.state = deepcopy(state.generator_state)
        self.previous = self.ops.clone(state.previous) if state.previous is not None else None
        self.draws = state.draws


@dataclass(frozen=True)
class TrajectoryCheckpoint:
    """Owned probe state; deliberately not a persisted resume format.

    Only its exact originating runner can restore it. Ordinary saved latents,
    schedule substitutions and foreign histories cannot be restored.
    """
    completed_steps: int
    schedule_sha256: str
    program_sha256: str
    conditioning_sha256: str
    latent_signature: tuple
    _owner: object = field(repr=False, compare=False)
    _primary: object = field(repr=False, compare=False)
    _branch: object = field(repr=False, compare=False)
    _primary_noise: _NoiseCheckpoint = field(repr=False, compare=False)
    _branch_noise: object = field(repr=False, compare=False)
    _state_sha256: str = field(repr=False)


class TrajectoryRunner:
    """Advance one owned latent, with one optional independent same-run lane."""

    def __init__(self, model, x, sigmas, program, extra_args=None, callback=None, cancel=None,
                 metadata=None, identity=None):
        if not isinstance(program, TrajectoryProgram) or not program.enabled:
            raise ValueError("The engine requires an explicitly enabled TrajectoryProgram")
        self.ops = _ArrayOps(x)
        if x.ndim != 4 or x.shape[1] != 4 or any(size < 1 for size in x.shape):
            raise ValueError("Programs require a nonempty four-channel NCHW latent")
        if not self.ops.finite(x):
            raise ValueError("Trajectory initial state must be finite")
        self._latent_signature = self.ops.signature(x)
        if not self.ops.is_array(sigmas) or sigmas.ndim != 1:
            raise ValueError("The exact sigma schedule must use the latent's array backend and have one dimension")
        sigma_ops = _ArrayOps(sigmas)
        if str(sigma_ops.device) != str(self.ops.device):
            raise ValueError("The sigma schedule and latent must use the same device")
        if sigma_ops.dtype != self.ops.dtype:
            raise ValueError("Sigma and latent dtypes must match exactly; implicit precision conversion is not qualified")
        if not 2 <= len(sigmas) <= MAX_STEPS + 1 or not sigma_ops.finite(sigmas):
            raise ValueError(f"A finite sigma schedule must contain 1..{MAX_STEPS} updates")
        if sigma_ops.scalar(sigmas[-1]) != 0 or not bool((sigmas[:-1] > sigmas[1:]).all()):
            raise ValueError("Sigmas must be strictly decreasing, positive before a final zero")
        self.steps = program.validate_steps(len(sigmas) - 1)
        if identity is not None and not isinstance(identity, dict):
            raise ValueError("Trajectory identity must be a model/configuration mapping")
        identity = identity or {}
        allowed = {"model_family": ("sd1",), "prediction_type": ("epsilon", "eps"),
                   "latent_format": ("sd1x_4ch_f8",), "conditioning_width": (768,), "downsample_factor": (8,)}
        for key, values in allowed.items():
            if key in identity and identity[key] not in values:
                raise ValueError(f"Unsupported trajectory {key}: {identity[key]}")
        self.program = program
        self.model, self.extra_args = model, dict(extra_args or {})
        self.callback, self.cancel = callback, cancel
        self.x, self.sigmas = self.ops.clone(x), sigma_ops.clone(sigmas)
        self._sigma_ops = sigma_ops
        self._schedule_sha256 = _digest_array(sigma_ops, self.sigmas)
        self._program_sha256 = program.fingerprint()
        self._conditioning_sha256 = _conditioning_digest(self.extra_args)
        # This explicit identity records actual caller-verified model/config.
        # The private owner also binds checkpoints to this exact running object.
        self.identity = json.loads(json.dumps(identity, sort_keys=True, allow_nan=False))
        self._identity_sha256 = hashlib.sha256(json.dumps(self.identity, sort_keys=True).encode()).hexdigest()
        self._owner, self._model = object(), model
        self._s_in = self.ops.ones(x.shape[0])
        self._primary_noise = _PrivateNoise(self.ops, x.shape, program.noise_seed, program.noise_memory)
        self._branch_noise = (_PrivateNoise(self.ops, x.shape, program.branch.noise_seed, program.branch.noise_memory)
                              if program.branch is not None else None)
        self._mask = self.ops.mask(program.branch.mask, self.x) if program.branch is not None else None
        self.branch_x, self.completed_steps = None, 0
        self.model_evaluations = {"primary": 0, "branch": 0}
        self.trace = []
        self.metadata = metadata if metadata is not None else {}
        self.metadata.update(
            engine=ENGINE_VERSION, status="sampling", steps=self.steps,
            completed_steps=0, completed_updates=0, last_sigma=sigma_ops.scalar(sigmas[0]),
            model_evaluations=0, model_evaluations_by_lane=dict(self.model_evaluations),
            planned_model_evaluations=planned_model_evaluations(program, self.steps),
            schedule_sha256=self._schedule_sha256, program_sha256=self._program_sha256,
            conditioning_sha256=self._conditioning_sha256, identity_sha256=self._identity_sha256,
            latent_shape=list(x.shape), latent_dtype=str(x.dtype), latent_device=str(self.ops.device),
            branch_started=False, branch_after_step=program.branch.after_step if program.branch else None,
            branch_fork_sigma=None, history_policy="none: Euler/Heun one-step methods",
            resume_fidelity="same-run probe only; persisted observations are not restartable",
            estimated_working_set_bytes=estimate_working_set_bytes(tuple(x.shape), self.ops.itemsize,
                                                                  branch=program.branch is not None),
            trace=self.trace,
        )

    def _stop(self, reason, cancelled=False):
        self.metadata.update(status="cancelled" if cancelled else "stopped", stop_reason=reason,
                             completed_steps=self.completed_steps, completed_updates=self.completed_steps,
                             last_sigma=self._sigma_ops.scalar(self.sigmas[self.completed_steps]))
        kind = TrajectoryCancelled if cancelled else TrajectoryProgramStopped
        raise kind(self.x, self.completed_steps, reason, self.metadata)

    def _check_cancel(self):
        if self.cancel is not None and self.cancel():
            self._stop("cancelled", cancelled=True)

    def _require_state(self, value, label):
        if self.ops.signature(value) != self._latent_signature:
            self._stop(f"{label} changed latent shape, dtype or device")
        if not self.ops.finite(value):
            self._stop(f"non-finite {label}")

    def _evaluate(self, x, sigma, lane, phase):
        self._check_cancel()
        self.model_evaluations[lane] += 1
        self.metadata.update(model_evaluations=sum(self.model_evaluations.values()),
                             model_evaluations_by_lane=dict(self.model_evaluations))
        try:
            prediction = self.model(x, sigma * self._s_in, **self.extra_args)
        except Exception as error:
            from easydiffusion.trajectory_execution import TrajectoryExecutionStopped
            # A pre-call budget refusal is an attempted call, not an actual
            # denoiser evaluation. Post-call stops still count their work.
            if isinstance(error, TrajectoryExecutionStopped) and not error.model_evaluation_started:
                self.model_evaluations[lane] -= 1
                self.metadata.update(model_evaluations=sum(self.model_evaluations.values()),
                                     model_evaluations_by_lane=dict(self.model_evaluations))
            raise
        self._check_cancel()
        self._require_state(prediction, f"{lane} {phase} prediction")
        return prediction

    def _advance_lane(self, state, branch=False):
        i, update = self.completed_steps, self.completed_steps + 1
        lane = "branch" if branch else "primary"
        solver = self.program.solver_at(update, branch=branch)
        churn = self.program.value("churn", update, self.steps, branch=branch)
        noise_scale = self.program.value("noise_scale", update, self.steps, branch=branch)
        gamma = min(churn / self.steps, 2 ** 0.5 - 1)
        sigma, sigma_hat = self.sigmas[i], self.sigmas[i] * (gamma + 1)
        if gamma > 0:
            noise = (self._branch_noise if branch else self._primary_noise).next()
            working = state + noise * noise_scale * (sigma_hat ** 2 - sigma ** 2) ** 0.5
            self._require_state(working, f"{lane} churn state")
        else:
            # Backend/callback code receives an owned working copy, so an
            # in-place numerical fault cannot corrupt the committed boundary
            # that cancellation/non-finite recovery must retain.
            working = self.ops.clone(state)
        denoised = self._evaluate(working, sigma_hat, lane, "predictor")
        derivative = (working - denoised) / sigma_hat
        self._require_state(derivative, f"{lane} derivative")
        if not branch and self.callback is not None:
            self.callback({
                "x": working, "i": i, "sigma": sigma, "sigma_hat": sigma_hat,
                "denoised": denoised, "observation_phase": "after_churn" if gamma else "before_update",
                "estimate_basis": "current_solver_state", "active_sampler": solver,
                "next_update": update, "completed_updates": i,
                "branch_active": self.branch_x is not None,
                "branch_after_step": self.program.branch.after_step if self.program.branch else None,
                "branch_sampler": self.program.solver_at(update, branch=True) if self.branch_x is not None else None,
                "exchange_weight": self.program.value("exchange", update, self.steps, default=0),
                "noise_seed": self.program.noise_seed, "noise_memory": self.program.noise_memory,
                "churn": churn, "noise_scale": noise_scale, "schedule_sha256": self._schedule_sha256,
                "model_evaluations": sum(self.model_evaluations.values()),
            })
        self._check_cancel()
        dt = self.sigmas[i + 1] - sigma_hat
        candidate = working + derivative * dt
        self._require_state(candidate, f"{lane} Euler candidate")
        if solver == "heun" and self._sigma_ops.scalar(self.sigmas[i + 1]) != 0:
            corrected = self._evaluate(candidate, self.sigmas[i + 1], lane, "corrector")
            derivative_2 = (candidate - corrected) / self.sigmas[i + 1]
            self._require_state(derivative_2, f"{lane} corrector derivative")
            candidate = working + (derivative + derivative_2) / 2 * dt
            self._require_state(candidate, f"{lane} Heun candidate")
        return candidate

    def _record_update(self, primary, donor, counts_before):
        i, update = self.completed_steps, self.completed_steps + 1
        entry = {
            "completed_steps": update, "sigma_in": self._sigma_ops.scalar(self.sigmas[i]),
            "sigma_out": self._sigma_ops.scalar(self.sigmas[i + 1]),
            "primary_solver": self.program.solver_at(update),
            "branch_solver": self.program.solver_at(update, branch=True) if donor is not None else None,
            "primary_nfe": self.model_evaluations["primary"], "branch_nfe": self.model_evaluations["branch"],
            "total_nfe": sum(self.model_evaluations.values()),
            "update_nfe": sum(self.model_evaluations.values()) - sum(counts_before.values()),
            "primary_churn": self.program.value("churn", update, self.steps),
            "branch_churn": self.program.value("churn", update, self.steps, branch=True) if donor is not None else None,
            "exchange_weight": self.program.value("exchange", update, self.steps, default=0),
            "primary_rms": self.ops.rms(primary),
            "branch_divergence_rms": self.ops.rms(primary, donor) if donor is not None else None,
        }
        if any(isinstance(value, float) and not math.isfinite(value) for value in entry.values()):
            self._stop("non-finite trajectory trace statistic")
        self.trace.append(entry)

    def step(self):
        """Commit one complete update, or retain its preceding finite state."""
        if self.completed_steps >= self.steps:
            raise StopIteration("Trajectory already reached its final sigma")
        if self.metadata.get("status") in ("cancelled", "stopped", "failed"):
            raise RuntimeError("A stopped trajectory requires explicit same-run checkpoint restore before reuse")
        try:
            with self.ops.no_grad():
                self._check_cancel()
                if self.program.branch is not None and self.completed_steps == self.program.branch.after_step:
                    self.branch_x = self.ops.clone(self.x)
                    self.metadata.update(branch_started=True,
                                         branch_fork_sigma=self._sigma_ops.scalar(self.sigmas[self.completed_steps]))
                before = dict(self.model_evaluations)
                primary = self._advance_lane(self.x)
                donor = self._advance_lane(self.branch_x, branch=True) if self.branch_x is not None else None
                if donor is not None:
                    weight = self.program.value("exchange", self.completed_steps + 1, self.steps, default=0)
                    primary = self.ops.mix(primary, donor, weight, self._mask)
                    self._require_state(primary, "same-sigma spatial exchange")
                self._check_cancel()
                self._record_update(primary, donor, before)
                self.x, self.branch_x = primary, donor
                self.completed_steps += 1
                self.metadata.update(
                    completed_steps=self.completed_steps, completed_updates=self.completed_steps,
                    last_sigma=self._sigma_ops.scalar(self.sigmas[self.completed_steps]),
                    status="complete" if self.completed_steps == self.steps else "sampling",
                    primary_noise_draws=self._primary_noise.draws,
                    branch_noise_draws=self._branch_noise.draws if self._branch_noise is not None else 0,
                )
                return self.x
        except TrajectoryProgramStopped:
            raise
        except Exception as error:
            # Convert only the application's typed guard stop. Unexpected
            # backend errors remain failures rather than successful images.
            from easydiffusion.trajectory_execution import TrajectoryExecutionStopped
            from easydiffusion.types import UserInitiatedStop
            if isinstance(error, TrajectoryExecutionStopped):
                self._stop(str(error.reason), cancelled=getattr(error, "cancelled", False))
            if isinstance(error, UserInitiatedStop):
                self._stop("cancelled", cancelled=True)
            self.metadata.update(status="failed", stop_reason=f"{type(error).__name__}: {error}")
            raise

    def run(self):
        while self.completed_steps < self.steps:
            self.step()
        return self.x

    def _checkpoint_digest(self, completed, primary, branch, primary_noise, branch_noise):
        digest = hashlib.sha256(str(completed).encode("ascii"))
        for value in (primary, branch, primary_noise.previous,
                      branch_noise.previous if branch_noise is not None else None):
            digest.update(b"none" if value is None else _digest_array(self.ops, value).encode("ascii"))
        for state in (primary_noise, branch_noise):
            if state is None:
                digest.update(b"none")
            else:
                digest.update(str(state.draws).encode("ascii"))
                if self.ops.torch is not None:
                    digest.update(state.generator_state.cpu().numpy().tobytes())
                else:
                    digest.update(json.dumps(state.generator_state, sort_keys=True).encode("ascii"))
        return digest.hexdigest()

    def checkpoint(self):
        """Owned probe snapshot only at the last completed boundary."""
        if self.metadata.get("status") in ("cancelled", "stopped", "failed"):
            raise RuntimeError("Capture a checkpoint before attempting a potentially stopped update")
        primary = self.ops.clone(self.x)
        branch = self.ops.clone(self.branch_x) if self.branch_x is not None else None
        primary_noise = self._primary_noise.checkpoint()
        branch_noise = self._branch_noise.checkpoint() if self._branch_noise is not None else None
        return TrajectoryCheckpoint(
            self.completed_steps, self._schedule_sha256, self._program_sha256,
            self._conditioning_sha256, self._latent_signature, self._owner,
            primary, branch, primary_noise, branch_noise,
            self._checkpoint_digest(self.completed_steps, primary, branch, primary_noise, branch_noise),
        )

    def restore(self, checkpoint):
        """Restore an intact snapshot to its unchanged originating runner.

        No supplied latent, sigma substitution, prefix edit, device conversion
        or foreign solver history is accepted. Evaluation accounting and
        application elapsed-time budgets remain cumulative across probes.
        """
        if not isinstance(checkpoint, TrajectoryCheckpoint) or checkpoint._owner is not self._owner:
            raise ValueError("A checkpoint belongs to its exact originating in-process trajectory")
        if self.model is not self._model:
            raise ValueError("The trajectory model callable changed")
        if (checkpoint.schedule_sha256 != self._schedule_sha256 or
                _digest_array(self._sigma_ops, self.sigmas) != self._schedule_sha256):
            raise ValueError("The exact sigma schedule changed")
        if checkpoint.program_sha256 != self.program.fingerprint():
            raise ValueError("The trajectory program changed; edited resumes are not admitted")
        if checkpoint.conditioning_sha256 != _conditioning_digest(self.extra_args):
            raise ValueError("The trajectory conditioning changed")
        if self._identity_sha256 != hashlib.sha256(json.dumps(self.identity, sort_keys=True).encode()).hexdigest():
            raise ValueError("The model/latent configuration identity changed")
        if checkpoint.latent_signature != self._latent_signature:
            raise ValueError("The trajectory latent format, shape, dtype or device changed")
        if (isinstance(checkpoint.completed_steps, bool) or not isinstance(checkpoint.completed_steps, int)
                or not 0 <= checkpoint.completed_steps <= self.steps):
            raise ValueError("Invalid checkpoint completed-update boundary")
        if checkpoint._state_sha256 != self._checkpoint_digest(
                checkpoint.completed_steps, checkpoint._primary, checkpoint._branch,
                checkpoint._primary_noise, checkpoint._branch_noise):
            raise ValueError("Checkpoint boundary, state or private random stream was modified")
        for value in (checkpoint._primary, checkpoint._branch):
            if value is not None and (self.ops.signature(value) != self._latent_signature or not self.ops.finite(value)):
                raise ValueError("Checkpoint latent state is incompatible or non-finite")
        self.x = self.ops.clone(checkpoint._primary)
        self.branch_x = self.ops.clone(checkpoint._branch) if checkpoint._branch is not None else None
        self._primary_noise.restore(checkpoint._primary_noise)
        if self._branch_noise is not None:
            self._branch_noise.restore(checkpoint._branch_noise)
        self.completed_steps = checkpoint.completed_steps
        del self.trace[self.completed_steps:]
        self.metadata.update(
            status="complete" if self.completed_steps == self.steps else "sampling",
            completed_steps=self.completed_steps, completed_updates=self.completed_steps,
            last_sigma=self._sigma_ops.scalar(self.sigmas[self.completed_steps]),
            branch_started=self.branch_x is not None,
            branch_fork_sigma=(self._sigma_ops.scalar(self.sigmas[self.program.branch.after_step])
                               if self.branch_x is not None else None),
            primary_noise_draws=self._primary_noise.draws,
            branch_noise_draws=self._branch_noise.draws if self._branch_noise is not None else 0,
        )
        self.metadata.pop("stop_reason", None)


def run_trajectory(model, x, sigmas, program, extra_args=None, callback=None, cancel=None,
                   metadata=None, identity=None):
    """Execute an explicit program; return its authoritative final latent."""
    return TrajectoryRunner(model, x, sigmas, program, extra_args, callback, cancel, metadata, identity).run()
