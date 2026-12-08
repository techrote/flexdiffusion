"""Versioned, bounded authoring of an opt-in classic diffusion trajectory.

The model is deliberately independent of torch and of the installed sampler
runtime. It describes operations on one actual Euler/Heun sigma timetable; it
does not turn a saved latent, a foreign schedule or a multistep history into a
restartable state. NumPy/torch are imported only by the spatial-mask helpers.
"""

import hashlib
import json
import math
from bisect import bisect_right
from numbers import Integral, Real
from typing import Literal, Optional, Tuple

from pydantic import BaseModel, Field, root_validator, validator

MAX_STEPS = 1000
MAX_KEYFRAMES = 32
MAX_HANDOFFS = 32
MAX_MASK_CELLS = 4_194_304
UINT32_MAX = 4_294_967_295


def _integer(value, label, minimum=0, maximum=MAX_STEPS):
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise ValueError(f"{label} must be an integer, not a boolean or numeric string")
    value = int(value)
    if not minimum <= value <= maximum:
        raise ValueError(f"{label} must be within {minimum}..{maximum}")
    return value


def _finite_number(value, label):
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{label} must be a finite number, not a boolean or numeric string")
    try:
        result = float(value)
    except (ValueError, OverflowError):
        raise ValueError(f"{label} must be a finite number") from None
    if not math.isfinite(result):
        raise ValueError(f"{label} must be a finite number")
    return result


def _sequence(value, label, maximum):
    if not isinstance(value, (list, tuple)) or len(value) > maximum:
        raise ValueError(f"{label} must be an array with at most {maximum} entries")
    return value


def update_progress(update, steps):
    """A 1-based update coordinate; a single-update trajectory samples at zero."""
    steps = _integer(steps, "Inference steps", 1, MAX_STEPS)
    update = _integer(update, "Update", 1, steps)
    return (update - 1) / max(1, steps - 1)


class _StrictModel(BaseModel):
    class Config:
        extra = "forbid"
        allow_inf_nan = False
        frozen = True


class TrajectoryKeyframe(_StrictModel):
    at: float = Field(..., ge=0, le=1)
    value: float

    @validator("at", "value", pre=True)
    def finite_coordinates(cls, value):
        return _finite_number(value, "Keyframe coordinate/value")


class TrajectoryCurve(_StrictModel):
    """No overshoot: bounded keyframes and interpolation preserve convex bounds."""

    interpolation: Literal["linear", "hold", "smoothstep"] = "linear"
    points: Tuple[TrajectoryKeyframe, ...]

    @validator("points", pre=True)
    def bounded_points(cls, value):
        value = _sequence(value, "Curve points", MAX_KEYFRAMES)
        if not value:
            raise ValueError("A curve needs at least one keyframe")
        return value

    @validator("points")
    def ordered_points(cls, value):
        if any(right.at <= left.at for left, right in zip(value, value[1:])):
            raise ValueError("Curve keyframes must have strictly increasing at coordinates")
        return value

    def at_progress(self, progress):
        progress = _finite_number(progress, "Curve progress")
        if not 0 <= progress <= 1:
            raise ValueError("Curve progress must be within 0..1")
        # Hold the nearest endpoint outside authored endpoints. At an exact
        # knot, use that knot even for hold interpolation.
        position = bisect_right([point.at for point in self.points], progress)
        if position == 0:
            return self.points[0].value
        if position == len(self.points):
            return self.points[-1].value
        left, right = self.points[position - 1], self.points[position]
        if self.interpolation == "hold":
            return left.value
        fraction = (progress - left.at) / (right.at - left.at)
        if self.interpolation == "smoothstep":
            fraction = fraction * fraction * (3 - 2 * fraction)
        return left.value + fraction * (right.value - left.value)

    def value(self, update, steps):
        return self.at_progress(update_progress(update, steps))

    def require_bounds(self, name, minimum, maximum):
        if any(not minimum <= point.value <= maximum for point in self.points):
            raise ValueError(f"{name} keyframe values must be within {minimum}..{maximum}")
        return self


def constant_curve(value):
    return TrajectoryCurve(points=(TrajectoryKeyframe(at=0, value=value),))


class SolverHandoff(_StrictModel):
    after_step: int = Field(..., ge=1, le=MAX_STEPS - 1)
    solver: Literal["euler", "heun"]

    @validator("after_step", pre=True)
    def strict_boundary(cls, value):
        return _integer(value, "Handoff after_step", 1, MAX_STEPS - 1)


class SpatialMask(_StrictModel):
    """An analytic mask sampled at latent cell centres, never resized from pixels.

    linear: smoothstep from start (0) to end (1) along axis.
    radial: 1 inside radius, smooth falloff across the exterior feather.
    band: 1 inside [start, end], smooth falloff outside both boundaries.
    uniform: 1 everywhere. invert complements every kind.

    Radius/feather use the shorter latent side for radial masks, preserving a
    circular footprint on nonsquare grids. Linear/band coordinates use their
    selected side. There is no per-sample normalization or hidden resampling.
    """

    kind: Literal["uniform", "linear", "radial", "band"] = "uniform"
    axis: Literal["x", "y"] = "x"
    start: float = Field(0.25, ge=0, le=1)
    end: float = Field(0.75, ge=0, le=1)
    center_x: float = Field(0.5, ge=0, le=1)
    center_y: float = Field(0.5, ge=0, le=1)
    radius: float = Field(0.35, gt=0, le=1)
    feather: float = Field(0.15, ge=0, le=1)
    invert: bool = False

    @validator("start", "end", "center_x", "center_y", "radius", "feather", pre=True)
    def finite_controls(cls, value):
        return _finite_number(value, "Spatial mask control")

    @validator("invert", pre=True)
    def strict_invert(cls, value):
        if not isinstance(value, bool):
            raise ValueError("Spatial mask invert must be a boolean")
        return value

    @root_validator(skip_on_failure=True)
    def ordered_ramp(cls, values):
        if values["end"] <= values["start"]:
            raise ValueError("Spatial mask start must be less than end")
        return values

    def array(self, height, width):
        """Return a finite, independently owned H×W float64 NumPy field."""
        import numpy as np

        height = _integer(height, "Latent height", 1, MAX_MASK_CELLS)
        width = _integer(width, "Latent width", 1, MAX_MASK_CELLS)
        if height * width > MAX_MASK_CELLS:
            raise ValueError(f"Spatial mask exceeds the explicit {MAX_MASK_CELLS}-cell host allocation limit")

        def smooth(value):
            value = np.clip(value, 0.0, 1.0)
            return value * value * (3.0 - 2.0 * value)

        if self.kind == "uniform":
            result = np.ones((height, width), dtype=np.float64)
        else:
            x = np.arange(width, dtype=np.float64) + 0.5
            y = np.arange(height, dtype=np.float64) + 0.5
            coordinate = x[None, :] / width if self.axis == "x" else y[:, None] / height
            if self.kind == "linear":
                result = smooth((coordinate - self.start) / (self.end - self.start))
            elif self.kind == "band":
                if self.feather == 0:
                    result = ((coordinate >= self.start) & (coordinate <= self.end)).astype(np.float64)
                else:
                    incoming = smooth((coordinate - (self.start - self.feather)) / self.feather)
                    outgoing = smooth(((self.end + self.feather) - coordinate) / self.feather)
                    result = incoming * outgoing
            else:
                shortest = min(height, width)
                dx = ((x - self.center_x * width) / shortest)[None, :]
                dy = ((y - self.center_y * height) / shortest)[:, None]
                distance = np.hypot(dx, dy)
                result = ((distance <= self.radius).astype(np.float64) if self.feather == 0 else
                          1.0 - smooth((distance - self.radius) / self.feather))
            # Broadcast on the same latent grid; copy prevents read-only output
            # and cross-call aliasing.
            result = np.broadcast_to(result, (height, width)).copy()
        return 1.0 - result if self.invert else result

    def tensor(self, reference):
        """Return [1, 1, H, W] on the reference device/dtype for NCHW broadcast."""
        import torch

        if not isinstance(reference, torch.Tensor) or reference.ndim != 4 or not torch.is_floating_point(reference):
            raise ValueError("A spatial mask requires a floating NCHW latent tensor")
        height, width = reference.shape[-2:]
        values = self.array(height, width)
        return torch.from_numpy(values).to(device=reference.device, dtype=reference.dtype).reshape(1, 1, height, width)


class TrajectoryPath(_StrictModel):
    solver: Literal["euler", "heun"] = "euler"
    handoffs: Tuple[SolverHandoff, ...] = ()
    churn: TrajectoryCurve = Field(default_factory=lambda: constant_curve(0))
    noise_scale: TrajectoryCurve = Field(default_factory=lambda: constant_curve(1))
    noise_seed: int = Field(0, ge=0, le=UINT32_MAX)
    noise_memory: float = Field(0.0, ge=0, le=1)

    @validator("handoffs", pre=True)
    def bounded_handoffs(cls, value):
        return _sequence(value, "Solver handoffs", MAX_HANDOFFS)

    @validator("handoffs")
    def ordered_handoffs(cls, value):
        if any(right.after_step <= left.after_step for left, right in zip(value, value[1:])):
            raise ValueError("Solver handoffs must have strictly increasing after_step boundaries")
        return value

    @validator("noise_seed", pre=True)
    def strict_noise_seed(cls, value):
        return _integer(value, "Noise seed", 0, UINT32_MAX)

    @validator("noise_memory", pre=True)
    def finite_memory(cls, value):
        return _finite_number(value, "Noise memory")

    @validator("churn")
    def churn_bounds(cls, value):
        return value.require_bounds("Churn", 0, 100)

    @validator("noise_scale")
    def noise_bounds(cls, value):
        return value.require_bounds("Noise scale", 0, 4)

    def solver_at(self, update):
        update = _integer(update, "Update", 1, MAX_STEPS)
        solver = self.solver
        for handoff in self.handoffs:
            if update <= handoff.after_step:
                break
            solver = handoff.solver
        return solver

    def value(self, channel, update, steps, default=None):
        if channel not in ("churn", "noise_scale"):
            raise ValueError(f"Unknown trajectory control: {channel}")
        return getattr(self, channel).value(update, steps)

    def validate_steps(self, steps):
        steps = _integer(steps, "Inference steps", 1, MAX_STEPS)
        if any(item.after_step >= steps for item in self.handoffs):
            raise ValueError("Every solver handoff must precede the final inference step")
        return steps


class TrajectoryBranch(TrajectoryPath):
    after_step: int = Field(..., ge=0, le=MAX_STEPS - 1)
    solver: Literal["euler", "heun"] = "heun"
    exchange: TrajectoryCurve = Field(default_factory=lambda: constant_curve(0.25))
    mask: SpatialMask = Field(default_factory=SpatialMask)

    @validator("after_step", pre=True)
    def strict_fork_boundary(cls, value):
        return _integer(value, "Branch after_step", 0, MAX_STEPS - 1)

    @validator("exchange")
    def exchange_bounds(cls, value):
        return value.require_bounds("Branch exchange", 0, 1)

    @root_validator(skip_on_failure=True)
    def handoffs_follow_fork(cls, values):
        if any(item.after_step <= values["after_step"] for item in values.get("handoffs", ())):
            raise ValueError("Branch handoffs must follow its fork boundary; set the branch solver at the fork")
        return values

    def value(self, channel, update, steps, default=None):
        if channel == "exchange":
            progress = update_progress(update, steps)
            return self.exchange.at_progress(progress) if update > self.after_step else 0.0
        return super().value(channel, update, steps, default)

    def validate_steps(self, steps):
        steps = super().validate_steps(steps)
        if self.after_step >= steps:
            raise ValueError("The branch fork must precede the final inference step")
        return steps


class TrajectoryProgram(TrajectoryPath):
    version: Literal[1] = 1
    enabled: bool = False
    name: str = Field("Untitled trajectory", min_length=1, max_length=80)
    branch: Optional[TrajectoryBranch] = None

    @validator("version", pre=True)
    def strict_version(cls, value):
        return _integer(value, "Trajectory program version", 1, 1)

    @validator("enabled", pre=True)
    def explicit_enabled(cls, value):
        if not isinstance(value, bool):
            raise ValueError("Trajectory program enabled must be a boolean")
        return value

    @validator("name", pre=True)
    def meaningful_name(cls, value):
        if not isinstance(value, str) or not value.strip():
            raise ValueError("Trajectory name must be a nonblank string")
        return value

    def solver_at(self, update, branch=False):
        update = _integer(update, "Update", 1, MAX_STEPS)
        if branch:
            if self.branch is None:
                raise ValueError("This trajectory has no branch")
            if update <= self.branch.after_step:
                raise ValueError("The branch does not exist before its fork boundary")
            return self.branch.solver_at(update)
        return super().solver_at(update)

    def value(self, channel, update, steps, default=None, branch=False):
        update_progress(update, steps)
        if channel == "exchange":
            return self.branch.value(channel, update, steps) if self.branch is not None else 0.0
        if branch:
            if self.branch is None:
                if default is not None and channel in ("churn", "noise_scale"):
                    return _finite_number(default, "Absent-branch default")
                raise ValueError("This trajectory has no branch")
            return self.branch.value(channel, update, steps, default)
        return super().value(channel, update, steps, default)

    def validate_steps(self, steps):
        steps = super().validate_steps(steps)
        if self.branch is not None:
            self.branch.validate_steps(steps)
        return steps

    def validate_render(self, sampler, steps, classic=True, txt2img=True):
        if not self.enabled:
            return
        if not classic or not txt2img or sampler not in ("euler", "heun"):
            raise ValueError("Trajectory programs require classic txt2img Euler or Heun")
        if sampler != self.solver:
            raise ValueError("The selected sampler must match the trajectory program's initial solver")
        self.validate_steps(steps)

    def resolved_timeline(self, steps):
        """A replayable plan, distinct from a log of updates actually executed."""
        steps = self.validate_steps(steps)
        result = []
        for update in range(1, steps + 1):
            branch_active = self.branch is not None and update > self.branch.after_step
            result.append({
                "update": update, "completed_before": update - 1,
                "progress": update_progress(update, steps),
                "solver": self.solver_at(update),
                "churn": self.value("churn", update, steps),
                "noise_scale": self.value("noise_scale", update, steps),
                "branch_active": branch_active,
                "branch_solver": self.solver_at(update, branch=True) if branch_active else None,
                "branch_churn": self.value("churn", update, steps, branch=True) if branch_active else 0.0,
                "branch_noise_scale": self.value("noise_scale", update, steps, branch=True) if branch_active else 0.0,
                "exchange": self.value("exchange", update, steps),
            })
        return result

    def canonical_json(self):
        return json.dumps(self.dict(), sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)

    def to_dict(self):
        """Plain JSON types, including arrays instead of the immutable tuples."""
        return json.loads(self.canonical_json())

    @classmethod
    def from_dict(cls, value):
        if not isinstance(value, dict):
            raise ValueError("Trajectory program must be an object")
        return cls.parse_obj(value)

    def fingerprint(self):
        return hashlib.sha256(self.canonical_json().encode("utf-8")).hexdigest()
