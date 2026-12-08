import json
import pprint
import queue
import time
from PIL import Image

from easydiffusion import model_manager, runtime
from easydiffusion.output_steps import flatten_output_step_results
from easydiffusion.types import GenerateImageRequest, ModelsData, OutputFormatData, SaveToDiskData
from easydiffusion.types import Image as ResponseImage
from easydiffusion.types import GenerateImageResponse, RenderTaskData
from easydiffusion.utils import get_printable_request, log, save_images_to_disk, filter_nsfw
from sdkit.utils import (
    img_to_base64_str,
    base64_str_to_img,
    img_to_buffer,
    resize_img,
    get_image,
    log,
)

from .task import Task


class RenderTask(Task):
    "For image generation"

    def __init__(
        self,
        req: GenerateImageRequest,
        task_data: RenderTaskData,
        models_data: ModelsData,
        output_format: OutputFormatData,
        save_data: SaveToDiskData,
    ):
        super().__init__(task_data.session_id)

        task_data.request_id = self.id

        self.render_request = req  # Initial Request
        self.task_data = task_data
        self.models_data = models_data
        self.output_format = output_format
        self.save_data = save_data

        self.temp_images: list = [None] * req.num_outputs * (1 if task_data.show_only_filtered_image else 2)

    def run(self):
        "Runs the image generation task on the assigned thread"

        from easydiffusion import task_manager, app
        from easydiffusion.backend_manager import backend

        context = runtime.context
        config = app.getConfig()

        # Recheck queued work on the actual worker; backend/configuration may
        # have changed since the browser submitted it.
        from easydiffusion.trajectory_execution import validate_trajectory_request
        experiment = validate_trajectory_request(
            {**self.render_request.dict(), **self.task_data.dict()},
            getattr(backend, "__name__", config.get("backend")),
        )
        if experiment is not None:
            self.task_data.stream_image_progress = False
            log.info("Trajectory program: live numerical progress; selected image previews decode after sampling.")

        if config.get("block_nsfw", False):  # override if set on the server
            self.task_data.block_nsfw = True

        def step_callback():
            task_manager.keep_task_alive(self)
            task_manager.current_state = task_manager.ServerStates.Rendering

            if isinstance(task_manager.current_state_error, (SystemExit, StopAsyncIteration)) or isinstance(
                self.error, StopAsyncIteration
            ):
                backend.stop_rendering(context)
                if isinstance(task_manager.current_state_error, StopAsyncIteration):
                    self.error = task_manager.current_state_error
                    task_manager.current_state_error = None
                    log.info(f"Session {self.session_id} sent cancel signal for task {self.id}")

        task_manager.current_state = task_manager.ServerStates.LoadingModel
        model_manager.resolve_model_paths(self.models_data)

        # Assess each queued job on the GPU that actually claimed it, not on
        # the browser and not against a mutable global setting.
        if self.task_data.auto_vram_safety:
            from easydiffusion.vram_safety import advise_vram
            from sdkit.utils import is_cpu_device, mem_get_info

            total_vram_gb = None
            try:
                if not is_cpu_device(context.torch_device):
                    _, total_bytes = mem_get_info(context.torch_device)
                    if total_bytes and total_bytes > 0:
                        total_vram_gb = total_bytes / 1e9
            except Exception as exc:
                log.warn(f"VRAM preflight could not query the active device: {exc}")

            advice = advise_vram(
                requested=self.task_data.vram_usage_level,
                width=self.render_request.width,
                height=self.render_request.height,
                num_outputs=self.render_request.num_outputs,
                model_name=str((self.models_data.model_paths or {}).get("stable-diffusion", "")),
                total_vram_gb=total_vram_gb,
                enabled=True,
            )
            if advice.risk == "high":
                # Both safeguards can be applied without changing the image
                # dimensions or requiring a model/backend restart.
                self.task_data.stream_image_progress = False
                self.task_data.enable_vae_tiling = True

            if advice.recommended != advice.requested:
                if getattr(backend, "__name__", config.get("backend")).rsplit(".", 1)[-1] in ("ed_classic", "ed_diffusers"):
                    self.task_data.vram_usage_level = advice.recommended
                    log.info(
                        f"Auto VRAM safety: {advice.requested} -> {advice.recommended} "
                        f"on {context.device_name}: {advice.reason}"
                    )
                else:
                    # SDKit3 / Forge memory profiles are launch-time flags.
                    # Pretending they change here would leave a risky job
                    # running under the old profile.
                    log.warn(
                        f"VRAM preflight recommends {advice.recommended} instead of "
                        f"{advice.requested} on {context.device_name}, but the "
                        f"{getattr(backend, '__name__', config.get('backend'))} backend requires a restart to change "
                        f"memory profile. Only live preview/VAE safeguards applied."
                    )

        models_to_force_reload = []
        if runtime.set_vram_optimizations(context, self.task_data.vram_usage_level) or self.has_param_changed(context, "clip_skip"):
            models_to_force_reload.append("stable-diffusion")

        model_manager.reload_models_if_necessary(context, self.models_data, models_to_force_reload)
        model_manager.fail_if_models_did_not_load(context)

        task_manager.current_state = task_manager.ServerStates.Rendering
        self.response = make_images(
            context,
            self.render_request,
            self.task_data,
            self.models_data,
            self.output_format,
            self.save_data,
            self.buffer_queue,
            self.temp_images,
            step_callback,
            self,
        )

    def has_param_changed(self, context, param_name):
        if not getattr(context, "test_diffusers", False):
            return False
        if "stable-diffusion" not in context.models or "params" not in context.models["stable-diffusion"]:
            return True

        model = context.models["stable-diffusion"]
        new_val = self.models_data.model_params.get("stable-diffusion", {}).get(param_name, False)
        return model["params"].get(param_name) != new_val


def make_images(
    context,
    req: GenerateImageRequest,
    task_data: RenderTaskData,
    models_data: ModelsData,
    output_format: OutputFormatData,
    save_data: SaveToDiskData,
    data_queue: queue.Queue,
    task_temp_images: list,
    step_callback,
    task,
):
    print_task_info(req, task_data, models_data, output_format, save_data)

    images, seeds = make_images_internal(
        context,
        req,
        task_data,
        models_data,
        output_format,
        save_data,
        data_queue,
        task_temp_images,
        step_callback,
        task,
    )

    # The backend owns only transient CPU snapshots. It decodes them after the
    # sampler returns, then hands the encoded intermediate images back through
    # this context field for inclusion in the ordinary Easy Diffusion response.
    output_step_results = getattr(context, "output_step_results", None) or []
    context.output_step_results = []
    sampling_metadata = getattr(context, "sampling_metadata", None) or {}
    actual_steps = sampling_metadata.get("actual_steps", req.num_inference_steps)

    intermediate_images = []
    intermediate_metadata = []
    for image, seed, metadata in flatten_output_step_results(
        output_step_results,
        req.seed,
        actual_steps,
    ):
        intermediate_images.append(ResponseImage(data=image, seed=seed))
        intermediate_metadata.append(metadata)

    # Output After Step does not run expensive post-filters/upscalers over every
    # observation in the MVP, but global NSFW policy still applies.
    if task_data.block_nsfw and intermediate_images:
        checked = filter_nsfw([image.data for image in intermediate_images])
        for image, data in zip(intermediate_images, checked):
            image.data = data

    final_images = construct_response(images, seeds, output_format)
    response_images = intermediate_images + final_images

    res = GenerateImageResponse(
        req,
        task_data,
        models_data,
        output_format,
        save_data,
        images=response_images,
    )
    res = res.json()

    if intermediate_metadata or sampling_metadata:
        final_metadata = [
            {
                "output_step": sampling_metadata.get("completed_steps", actual_steps),
                "total_steps": actual_steps,
                "requested_steps": req.num_inference_steps,
                "actual_steps": actual_steps,
                "sampling_status": sampling_metadata.get("status", "complete"),
                "is_intermediate": False,
                "intermediate_representation": (
                    "retained_state" if req.trajectory_program is not None and req.trajectory_program.enabled
                    and sampling_metadata.get("status") != "complete" else "final"
                ),
                "is_authoritative_final": sampling_metadata.get("status", "complete") == "complete",
            }
            for _ in final_images
        ]
        for output, metadata in zip(res["output"], intermediate_metadata + final_metadata):
            output.update(metadata)

    res["sampling_metadata"] = sampling_metadata
    if req.trajectory_program is not None and req.trajectory_program.enabled:
        res["trajectory_success"] = sampling_metadata.get("status") == "complete"
    res["output_step_warnings"] = getattr(context, "output_step_warnings", None) or []

    data_queue.put(json.dumps(res))
    log.info("Task completed")

    return res


def print_task_info(
    req: GenerateImageRequest,
    task_data: RenderTaskData,
    models_data: ModelsData,
    output_format: OutputFormatData,
    save_data: SaveToDiskData,
):
    req_str = pprint.pformat(get_printable_request(req, task_data, models_data, output_format, save_data)).replace(
        "[", "\\["
    )
    task_str = pprint.pformat(task_data.dict()).replace("[", "\\[")
    models_data = pprint.pformat(models_data.dict()).replace("[", "\\[")
    output_format = pprint.pformat(output_format.dict()).replace("[", "\\[")
    save_data = pprint.pformat(save_data.dict()).replace("[", "\\[")

    log.info(f"request: {req_str}")
    log.info(f"task data: {task_str}")
    log.info(f"models data: {models_data}")
    log.info(f"output format: {output_format}")
    log.info(f"save data: {save_data}")


def make_images_internal(
    context,
    req: GenerateImageRequest,
    task_data: RenderTaskData,
    models_data: ModelsData,
    output_format: OutputFormatData,
    save_data: SaveToDiskData,
    data_queue: queue.Queue,
    task_temp_images: list,
    step_callback,
    task,
):
    from easydiffusion.backend_manager import backend

    # prep the nsfw_filter
    if task_data.block_nsfw:
        filter_nsfw([Image.new("RGB", (1, 1))])  # hack - ensures that the model is available

    images = generate_images_internal(
        context,
        req,
        task_data,
        models_data,
        output_format,
        data_queue,
        task_temp_images,
        step_callback,
        task_data.stream_image_progress,
        task_data.stream_image_progress_interval,
    )
    user_stopped = isinstance(task.error, StopAsyncIteration)

    filters, filter_params = task_data.filters, task_data.filter_params
    if len(filters) > 0 and not user_stopped:
        filtered_images = backend.filter_images(context, images, filters, filter_params, input_type="base64")
    else:
        filtered_images = images

    if task_data.block_nsfw:
        filtered_images = filter_nsfw(filtered_images)

    if save_data.save_to_disk_path is not None:
        images_pil = [base64_str_to_img(img) for img in images]
        filtered_images_pil = [base64_str_to_img(img) for img in filtered_images]
        save_images_to_disk(images_pil, filtered_images_pil, req, task_data, models_data, output_format, save_data)

    seeds = [*range(req.seed, req.seed + len(images))]
    if task_data.show_only_filtered_image or filtered_images is images:
        return filtered_images, seeds
    else:
        return images + filtered_images, seeds + seeds


def generate_images_internal(
    context,
    req: GenerateImageRequest,
    task_data: RenderTaskData,
    models_data: ModelsData,
    output_format: OutputFormatData,
    data_queue: queue.Queue,
    task_temp_images: list,
    step_callback,
    stream_image_progress: bool,
    stream_image_progress_interval: int,
):
    from easydiffusion.backend_manager import backend

    callback = make_step_callback(context, req, task_data, data_queue, task_temp_images, step_callback)

    if req.trajectory_program is not None and req.trajectory_program.enabled:
        from easydiffusion.trajectory_execution import validate_trajectory_request
        validate_trajectory_request({**req.dict(), **task_data.dict()}, getattr(backend, "__name__", None))
    else:
        req.width, req.height = map(lambda x: x - x % 8, (req.width, req.height))  # ordinary legacy behavior

    if req.control_image and task_data.control_filter_to_apply:
        req.controlnet_filter = task_data.control_filter_to_apply

    if req.init_image is not None and int(req.num_inference_steps * req.prompt_strength) == 0:
        req.prompt_strength = 1 / req.num_inference_steps if req.num_inference_steps > 0 else 1

    if req.init_image_mask:
        req.init_image_mask = get_image(req.init_image_mask)
        req.init_image_mask = resize_img(req.init_image_mask.convert("RGB"), req.width, req.height, clamp_to_8=True)

    backend.set_options(
        context,
        output_format=output_format.output_format,
        output_quality=output_format.output_quality,
        output_lossless=output_format.output_lossless,
        vae_tiling=task_data.enable_vae_tiling,
        stream_image_progress=stream_image_progress,
        stream_image_progress_interval=stream_image_progress_interval,
        clip_skip=2 if task_data.clip_skip else 1,
    )

    generate_kwargs = req.dict()
    capabilities = getattr(backend, "ed_info", {}).get("capabilities", {})

    program = generate_kwargs.get("trajectory_program")
    if program and program.get("enabled"):
        if not capabilities.get("trajectory_program", False):
            raise RuntimeError("The selected backend does not support trajectory programs")
        def trajectory_cancel():
            # This closure belongs to this RenderTask. Probe it before and after
            # every predictor/corrector, including work after the last callback.
            step_callback()
            return bool(context.stop_processing)
        generate_kwargs["trajectory_cancel"] = trajectory_cancel
    else:
        # Idle experiments never change a backend's ordinary request signature.
        generate_kwargs.pop("trajectory_program", None)
        generate_kwargs.pop("trajectory_budget", None)

    # Keep these request extensions away from backends that do not advertise
    # Output After Step. The fields live on the shared request model, so older
    # backends would otherwise receive unexpected kwargs even when idle.
    if not capabilities.get("output_after_step", False):
        generate_kwargs.pop("output_after_step", None)
        generate_kwargs.pop("intermediate_representation", None)
    if not capabilities.get("circuit_bend", False):
        generate_kwargs.pop("bend_grid", None)
        bend = generate_kwargs.pop("circuit_bend", None)
        if bend and bend.get("enabled"):
            raise RuntimeError("The selected backend does not support circuit bending")

    trajectory = getattr(task_data, "trajectory", None)
    if trajectory is not None and trajectory.enabled:
        if not capabilities.get("trajectory_capture", False):
            raise RuntimeError("The selected Easy Diffusion backend does not support trajectory capture")
        generate_kwargs["trajectory"] = trajectory.dict()

    images = backend.generate_images(context, callback=callback, output_type="base64", **generate_kwargs)

    return images


def construct_response(images: list, seeds: list, output_format: OutputFormatData):
    return [ResponseImage(data=img, seed=seed) for img, seed in zip(images, seeds)]


def make_step_callback(
    context,
    req: GenerateImageRequest,
    task_data: RenderTaskData,
    data_queue: queue.Queue,
    task_temp_images: list,
    step_callback,
):
    from easydiffusion.backend_manager import backend

    n_steps = req.num_inference_steps if req.init_image is None else int(req.num_inference_steps * req.prompt_strength)
    last_callback_time = -1

    def update_temp_img(images, task_temp_images: list):
        partial_images = []

        if images is None:
            return []

        if task_data.block_nsfw:
            images = filter_nsfw(images, print_log=False)

        for i, img in enumerate(images):
            img = img.convert("RGB")
            img = resize_img(img, req.width, req.height)
            buf = img_to_buffer(img, output_format="JPEG")

            task_temp_images[i] = buf
            partial_images.append({"path": f"/image/tmp/{task_data.request_id}/{i}"})
        del images
        return partial_images

    def on_image_step(images, i, *args):
        nonlocal last_callback_time

        step_time = time.time() - last_callback_time if last_callback_time != -1 else -1
        last_callback_time = time.time()

        actual_steps = args[0].get("actual_steps", n_steps) if args and isinstance(args[0], dict) else n_steps
        progress = {"step": i, "step_time": step_time, "total_steps": actual_steps}
        if req.trajectory_program is not None and req.trajectory_program.enabled and args and isinstance(args[0], dict):
            progress["trajectory_observation"] = args[0].get("observation", {})

        if images is not None:
            progress["output"] = update_temp_img(images, task_temp_images)

        data_queue.put(json.dumps(progress))

        step_callback()

    return on_image_step
