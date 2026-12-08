"""Bounded execution and model admission for the opt-in trajectory laboratory.

The live-tensor estimate covers laboratory-owned state, not model weights,
attention activations, other processes or a promise about full-model VRAM.
Limits reject a request; they never lower its resolution, seed or image count.
This module stays independent of torch and the model runtime.
"""

from dataclasses import asdict, dataclass
import math
import time

from easydiffusion.output_steps import OutputAfterStepCollector, normalize_output_after_step

MIB = 1024 * 1024


class TrajectoryExecutionStopped(RuntimeError):
    """A cancellation or explicit execution limit was reached between calls."""

    def __init__(self, reason, *, cancelled=False):
        super().__init__(reason)
        self.reason = str(reason)
        self.cancelled = bool(cancelled)
        self.model_evaluation_started = False


@dataclass(frozen=True)
class TrajectoryBudget:
    max_latent_mib: float = 128.0
    max_capture_mib: float = 32.0
    max_preview_frames: int = 12
    max_model_evaluations: int = 256
    max_seconds: float = 300.0

    @classmethod
    def parse(cls, value=None):
        if isinstance(value, cls):
            return value
        if value is None:
            return cls()
        if not isinstance(value, dict):
            raise ValueError("trajectory_budget must be an object")
        limits = {
            "max_latent_mib": (1, 1024, False),
            "max_capture_mib": (0, 512, False),
            "max_preview_frames": (0, 64, True),
            "max_model_evaluations": (1, 4096, True),
            "max_seconds": (1, 3600, False),
        }
        unknown = set(value) - set(limits)
        if unknown:
            raise ValueError("Unknown trajectory budget fields: " + ", ".join(sorted(unknown)))
        clean = {}
        for name, item in value.items():
            minimum, maximum, integer = limits[name]
            if isinstance(item, bool) or not isinstance(item, (int, float)):
                raise ValueError(f"{name} must be a finite number")
            if not minimum <= item <= maximum or not math.isfinite(item):
                raise ValueError(f"{name} must be within {minimum}..{maximum}")
            if integer and not isinstance(item, int):
                raise ValueError(f"{name} must be an integer")
            clean[name] = item
        return cls(**clean)

    def to_dict(self):
        return asdict(self)


def capture_frame_count(start_step, total_steps, representation):
    """Count actual captured representations, excluding the ordinary final."""
    start = normalize_output_after_step(start_step, total_steps)
    collector = OutputAfterStepCollector(start, total_steps, representation)
    frames = len(collector._denoised_steps) + len(collector._solver_steps)
    if start >= total_steps and frames:
        raise ValueError("Sparse capture requests earlier frames but output_after_step disables their capture")
    return frames


def plan_execution(*, width, height, steps, program, budget=None,
                   output_after_step=None, representation="both", itemsize=4):
    """Preflight retained tensors, capture bytes and work before inference.

    Image previews reserve eight bytes per pixel for their encoded image and
    transient decode. Model/decoder working allocations remain excluded.
    Float32 is used conservatively before the latent dtype is available.
    """
    budget = TrajectoryBudget.parse(budget)
    for label, value in (("width", width), ("height", height)):
        if isinstance(value, bool) or not isinstance(value, int) or not 8 <= value <= 16384 or value % 8:
            raise ValueError(f"Trajectory {label} must be a multiple of eight within 8..16384; dimensions are never rounded")
    if isinstance(steps, bool) or not isinstance(steps, int) or not 1 <= steps <= 1000:
        raise ValueError("Trajectory steps must be within 1..1000")
    if itemsize not in (2, 4, 8):
        raise ValueError("Unsupported latent element size")
    from easydiffusion.trajectory_engine import planned_model_evaluations, estimate_working_set_bytes
    shape = (1, 4, height // 8, width // 8)
    latent_bytes = math.prod(shape) * itemsize
    live_bytes = estimate_working_set_bytes(shape, itemsize, bool(program.branch))
    frames = capture_frame_count(output_after_step, steps, representation)
    capture_bytes = frames * (latent_bytes + width * height * 8)
    nfe = planned_model_evaluations(program, steps)
    if live_bytes > budget.max_latent_mib * MIB:
        raise ValueError(f"Trajectory working tensors need an estimated {live_bytes / MIB:.3f} MiB, exceeding max_latent_mib={budget.max_latent_mib:g}")
    if frames > budget.max_preview_frames:
        raise ValueError(f"Requested {frames} intermediate frames exceeds max_preview_frames={budget.max_preview_frames}; select fewer captures explicitly")
    if capture_bytes > budget.max_capture_mib * MIB:
        raise ValueError(f"Trajectory capture reserves {capture_bytes / MIB:.3f} MiB, exceeding max_capture_mib={budget.max_capture_mib:g}")
    if nfe > budget.max_model_evaluations:
        raise ValueError(f"Trajectory requires {nfe} denoiser calls, exceeding max_model_evaluations={budget.max_model_evaluations}")
    return {
        "width": width, "height": height, "latent_shape": list(shape),
        "latent_element_bytes": itemsize, "latent_bytes": latent_bytes,
        "estimated_working_tensor_bytes": live_bytes,
        "capture_reservation_bytes": capture_bytes, "intermediate_frames": frames,
        "planned_model_evaluations": nfe, "limits": budget.to_dict(),
        "memory_scope": "laboratory tensors and captured outputs; excludes model/decoder/attention allocations",
    }


class ExecutionGuard:
    """Check cooperative limits around every denoiser call.

    A native kernel cannot safely be preempted. Cancellation and wall-time
    limits take effect at its next return, before any further call.
    No global RNG, allocator limit, model profile or process state changes.
    """

    def __init__(self, budget=None, cancel=None, clock=None, memory_probe=None):
        self.budget = TrajectoryBudget.parse(budget)
        self.cancel = cancel or (lambda: False)
        self.clock = clock or time.monotonic
        self.started = self.clock()
        self.model_evaluations = 0
        self.memory_probe = memory_probe
        self.observed_device_allocated_bytes = 0

    def check(self):
        if self.cancel():
            raise TrajectoryExecutionStopped("Trajectory cancelled by the user", cancelled=True)
        if self.clock() - self.started >= self.budget.max_seconds:
            raise TrajectoryExecutionStopped(f"Trajectory exceeded max_seconds={self.budget.max_seconds:g}")

    def wrap_model(self, model):
        def evaluate(*args, **kwargs):
            self.check()
            if self.model_evaluations >= self.budget.max_model_evaluations:
                raise TrajectoryExecutionStopped(f"Trajectory reached max_model_evaluations={self.budget.max_model_evaluations}")
            self.model_evaluations += 1
            result = model(*args, **kwargs)
            if self.memory_probe is not None:
                measured = self.memory_probe()
                if measured is not None:
                    self.observed_device_allocated_bytes = max(self.observed_device_allocated_bytes, int(measured))
            try:
                self.check()
            except TrajectoryExecutionStopped as error:
                error.model_evaluation_started = True
                raise
            return result
        evaluate.execution_guard = self
        return evaluate

    def metadata(self):
        return {
            "model_evaluations": self.model_evaluations,
            "elapsed_seconds": max(0, self.clock() - self.started),
            "observed_device_allocated_bytes": self.observed_device_allocated_bytes or None,
            "memory_observation_scope": "process allocation at denoiser return boundaries; not isolated peak VRAM",
            "budget": self.budget.to_dict(),
        }


def validate_trajectory_request(request, backend_name=None):
    """Validate before queueing and again on the worker that owns the job.

    Returns (program, budget, plan) for an enabled experiment, otherwise None.
    Unsupported features are refused instead of silently removed or delegated.
    """
    from easydiffusion.trajectory_program import TrajectoryProgram

    raw = request.get("trajectory_program")
    if raw is None:
        return None
    program = raw if isinstance(raw, TrajectoryProgram) else TrajectoryProgram.from_dict(raw)
    if not program.enabled:
        return None
    backend_name = backend_name.rsplit(".", 1)[-1] if backend_name else None
    if backend_name not in (None, "ed_classic"):
        raise ValueError("Trajectory programs require ed_classic; model families and latent formats are not interchangeable")
    steps = request.get("num_inference_steps", 50)
    program.validate_render(request.get("sampler_name"), steps, classic=True,
                            txt2img=request.get("init_image") is None)
    outputs = request.get("num_outputs", 1)
    if not isinstance(outputs, int) or isinstance(outputs, bool) or outputs != 1:
        raise ValueError("Trajectory programs require one image per task; use explicit serial tasks to preserve total output count")
    seed = request.get("seed", 42)
    if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed <= 4294967295:
        raise ValueError("Trajectory generation seed must be an explicit uint32 integer")
    for field in ("control_image", "init_image_mask", "mask", "ref_images", "controlnet_filter", "use_controlnet_model",
                  "use_hypernetwork_model", "use_lora_model", "use_text_encoder_model", "use_embeddings_model",
                  "use_face_correction", "use_upscale"):
        if request.get(field):
            raise ValueError(f"Trajectory programs have not qualified {field}; clear it explicitly before running")
    if request.get("tiling") not in (None, "none", ""):
        raise ValueError("Trajectory programs have not qualified seamless tiling")
    if request.get("scheduler_name") not in (None, "simple", ""):
        raise ValueError("Trajectory programs use one native sigma schedule; alternate scheduler requests are refused")
    bend = request.get("circuit_bend")
    if hasattr(bend, "dict"):
        bend = bend.dict()
    if bend and bend.get("enabled"):
        raise ValueError("Choose either a trajectory program or Circuit Bend in one request")
    capture = request.get("trajectory")
    if hasattr(capture, "dict"):
        capture = capture.dict()
    if capture and capture.get("enabled"):
        raise ValueError("Legacy persisted trajectory callbacks use different step semantics; use sparse intermediate capture and experiment JSON for trajectory programs")
    output_after = request.get("output_after_step")
    if output_after is not None and (isinstance(output_after, bool) or not isinstance(output_after, int)
                                     or not 1 <= output_after <= steps):
        raise ValueError("Trajectory output_after_step must be an integer within the inference steps; it is never clamped")
    budget = TrajectoryBudget.parse(request.get("trajectory_budget"))
    plan = plan_execution(width=request.get("width", 512), height=request.get("height", 512),
                          steps=steps, program=program, budget=budget, output_after_step=output_after,
                          representation=request.get("intermediate_representation", "both"))
    return program, budget, plan


def validate_classic_model(model, cond, uncond, latent):
    """Prove the loaded SD1 epsilon/4-channel/CLIP-768 contract.

    A filename is never used as evidence of model compatibility.
    """
    if getattr(model, "parameterization", None) != "eps":
        raise ValueError("Trajectory programs currently qualify epsilon prediction only")
    if getattr(model, "channels", None) != 4:
        raise ValueError("Trajectory programs require the four-channel SD1 latent format")
    wrapper = getattr(model, "model", None)
    unet = getattr(wrapper, "diffusion_model", None)
    if getattr(unet, "in_channels", None) != 4 or getattr(unet, "out_channels", None) != 4:
        raise ValueError("Trajectory programs require a four-input/four-output-channel SD1 denoiser")
    if getattr(wrapper, "conditioning_key", None) != "crossattn":
        raise ValueError("Trajectory programs require cross-attention without an image/hybrid adapter")
    for name, value in (("conditional", cond), ("unconditional", uncond)):
        shape = tuple(getattr(value, "shape", ()))
        if len(shape) != 3 or shape[0] != 1 or shape[-1] != 768:
            raise ValueError(f"Trajectory {name} conditioning must be a single-batch SD1 CLIP-768 tensor")
    if tuple(cond.shape) != tuple(uncond.shape):
        raise ValueError("Conditional and unconditional tensor layouts must match")
    shape = tuple(getattr(latent, "shape", ()))
    if len(shape) != 4 or shape[:2] != (1, 4):
        raise ValueError("Trajectory states must be one four-channel NCHW latent; no conversion is performed")
    scale = getattr(model, "scale_factor", None)
    if hasattr(scale, "numel"):
        if scale.numel() != 1:
            raise ValueError("The loaded model has an unsupported latent scale")
        scale = scale.item()
    if isinstance(scale, bool) or not isinstance(scale, (int, float)) or not math.isfinite(scale) or abs(scale - 0.18215) > 1e-6:
        raise ValueError("Trajectory programs require the qualified SD1 latent scale 0.18215")
    return {"model_family": "sd1", "prediction_type": "epsilon", "latent_format": "sd1x_4ch_f8",
            "latent_scale": float(scale), "conditioning_width": 768, "downsample_factor": 8,
            "latent_shape": list(shape), "latent_dtype": str(getattr(latent, "dtype", "unknown"))}


def validate_decoded_dimensions(images, width, height):
    """Refuse incompatible decoders without resizing their output."""
    expected = (width, height)
    for image in images:
        actual = getattr(image, "size", None)
        if actual != expected:
            raise ValueError(f"Trajectory decoder returned {actual}; requested {expected}. Resolution changes are refused.")
    return images


def source_fingerprints():
    """Small source digests in every result, including unpacked evaluators."""
    import hashlib
    from pathlib import Path
    root = Path(__file__).resolve().parent
    names = ("trajectory_program.py", "trajectory_engine.py", "trajectory_execution.py", "sampler_adapters.py")
    return {name: hashlib.sha256((root / name).read_bytes()).hexdigest() for name in names}
