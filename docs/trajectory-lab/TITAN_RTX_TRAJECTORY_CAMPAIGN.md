# TITAN RTX trajectory laboratory evaluation

This is the physical qualification campaign for **DIFFUSION-TRAJECTORY-LABORATORY-002**. The candidate remains **Experimental / Draft / HOLD** until this campaign and the Windows/Firefox interaction checks below have actual results. Executable CPU tests, a browser fixture and a generated request plan do not establish artistic quality, GPU memory use or physical acceptance.

## What is delivered

The source evaluator contains the cumulative application source, the opt-in trajectory editor, twelve original recipes, CPU/Node/browser tests, a Windows helper and a bounded HTTP campaign. It requires an existing compatible Easy Diffusion classic runtime and a separately supplied SD1.x checkpoint. Python, CUDA, model weights and a self-contained Windows runtime are not bundled.

`scripts/build_trajectory_evaluator.py` creates a deterministic ZIP with a complete per-file SHA-256 manifest. It accepts a clean checkout at the declared full commit SHA, or an independently supplied exact-source materialization manifest. Existing archives and partial files are preserved. Model-weight files are refused by the builder.

```powershell
python scripts/build_trajectory_evaluator.py --source-sha FULL_40_CHARACTER_SHA --output C:/FlexLabPackages/trajectory-lab.zip
```

Extract to a short local directory such as `C:/FlexLab`. Keep the entire extracted directory together. `SOURCE-MANIFEST.json` binds all packaged files to the candidate; `EVALUATOR-START-HERE.md` is the entry point. The archive's adjacent `.sha256` file allows the download itself to be checked.

## Source and hardware preflight

Record Windows 11 build, Firefox build, NVIDIA driver, CPU/RAM, exact candidate SHA and installed runtime versions. Use the owner's TITAN RTX and the existing sample policy in [AGENTS.md](../../AGENTS.md): 512 × 512, generation seeds **2, 3, 4 and 5**. Each program records its independent bend-noise seeds. Do not substitute another model, family, latent layout or sigma schedule to make a request run.

Before model work, inspect active chats/reservations and the GPU processes/utilization. A cooling pause belonging to another benchmark remains reserved. Never terminate someone else's work or change clocks/power limits. A fresh ownership record for `sample_render_policy.py` has this structure:

```json
{
  "checked_at": 1796774400,
  "titan_available": true,
  "notes": "Replace with the actual current inspection, checked chats, reservation state and reason this GPU is available."
}
```

The timestamp above is only illustrative; the policy requires a real check within the preceding five minutes. Do not manufacture this record. WDDM desktop connections and an already running validation server may only be listed using the individually verified `desktop_processes` / `idle_servers` exceptions documented in `scripts/sample_render_policy.py`. The script rechecks active compute processes before every case. A model server is never a desktop-process exception.

**Long campaigns require repeated real ownership checks.** Before every submission the campaign rereads the same ownership JSON and enforces its five-minute freshness limit. The 68 tasks can outlast that interval. After actually reinspecting the active chats/reservations and GPU occupancy, update the timestamp and inspection notes in an adjacent temporary JSON file, validate its contents, then replace the original file atomically. For example, after preparing a genuinely updated `titan-ownership.next.json` in the same directory:

```powershell
[System.IO.File]::Replace("C:/FlexLabEvidence/titan-ownership.next.json", "C:/FlexLabEvidence/titan-ownership.json", $null)
```

Do not use a timer that merely advances `checked_at`, copy old inspection notes as a new check, or declare an uninspected reservation available. Each accepted record is retained in the case evidence. If the record is stale, malformed, unavailable, or says the TITAN is reserved, the campaign halts **before the next submission** and marks that case `not-submitted`; it does not automatically renew the record or queue the remaining work. Expiry does not retroactively cancel a task already submitted under a fresh check. If ownership changes while your task is running, cancel your own task promptly. Changes to the verified desktop/server exception lists require a new full preflight and a new campaign directory. Preserve the interrupted results; there is no implicit resume or overwrite.

Verify the candidate before launch:

```powershell
powershell -File scripts/trajectory_lab_windows.ps1 -Action Verify -ExpectedSourceSha FULL_40_CHARACTER_SHA -Python C:/EasyDiffusion/installer_files/env/python.exe
```

Verification fails on a changed source file, mismatched commit, malformed manifest or unsafe relative path. For an unmodified Git checkout, the expected SHA must equal HEAD. In a kit, every manifest-listed byte is checked.

## Launch without an updater

The helper launches the source directly with an existing runtime. It does not run an installer, update dependencies, fetch models or replace installed application code. Ordinary application use still reads and writes the existing model/config/output directories, so use a disposable evaluation installation if those preferences must be isolated.

```powershell
powershell -File scripts/trajectory_lab_windows.ps1 -Action Launch -ExpectedSourceSha FULL_40_CHARACTER_SHA -EasyDiffusionPath C:/EasyDiffusion -GpuOwnershipRecord C:/FlexLabEvidence/titan-ownership.json
```

The launcher verifies the source and ownership record, exposes the policy's TITAN UUID to the child process, sets offline model-hub flags, binds to `127.0.0.1` and uses `uvicorn` directly. It refuses an occupied port and never stops another server. Preserve the console log, which records the source SHA and UI source directory. Ctrl+C stops this evaluator. The caller's temporary environment values are restored afterward.

Select the **classic** backend and restart when required by the installed application. Configure exactly one active TITAN RTX worker. No CPU worker or additional GPU worker should receive this campaign. Check that the selected checkpoint is a supported **SD1.x epsilon-prediction model with four latent channels**. SD2, SDXL, flow models, v-prediction models, img2img, ControlNet, LoRA/hypernetwork and unsupported model modifiers are refused by the new engine. Existing ordinary generation support for other families is independent.

The GPU Memory Usage selector and Auto-derate control remain available in the shared Generate/Sampler Lab editor. The campaign uses the explicit profile supplied by `-VramProfile` and sets per-request auto-derating off, so a comparison does not silently change that profile. This does not guarantee the model will fit: model weights, attention/decoder working storage, allocator state and other processes are outside the laboratory's tensor estimate.

## Plan first; inference is a separate action

The default campaign operation only compiles requests. It does not contact an HTTP server and does not import a model runtime.

```powershell
powershell -File scripts/trajectory_lab_windows.ps1 -Action Plan -ExpectedSourceSha FULL_40_CHARACTER_SHA -Python C:/EasyDiffusion/installer_files/env/python.exe -Model sd-v1-4 -OutputPath C:/FlexLabEvidence/plan-002
```

The full plan contains **68 serial single-image tasks**:

| Group | Tasks | Purpose |
|---|---:|---|
| Ordinary Euler and Heun, four generation seeds | 8 | Native-reference final images with no authored trajectory payload |
| Twelve recipes, four generation seeds | 48 | Two neutral controls and ten original artistic hypotheses |
| Every recipe repeated at seed 2 | 12 | Exact replay of all captured representations on the same runtime |

Recipes use 30 updates, sparse captures at 5, 10, 15, 20 and 25, and the first/last requested solver states. The ordinary final return remains authoritative. The capture policy requests seven intermediate images and one final image; it does not generate fictional post-final callback states.

The source recipe bank is [trajectory-program-presets.json](../../ui/media/trajectory-program-presets.json). Intent statements describe hypotheses to investigate, not already demonstrated artistic outcomes. Reference Euler and Reference Heun test neutrality. Contour relay, Pulse etching, Cobalt undertow, Split horizon, Core bloom, Edge afterimage, Glass seam, Strata current, Echo return and Tidal diptych explore solver handoffs, timed stochastic perturbations, inherited branches and spatial exchange.

Use a **different new output directory** for execution. Existing result directories are never overwritten:

```powershell
powershell -File scripts/trajectory_lab_windows.ps1 -Action Run -ExpectedSourceSha FULL_40_CHARACTER_SHA -EasyDiffusionPath C:/EasyDiffusion -Model sd-v1-4 -Checkpoint C:/EasyDiffusion/models/stable-diffusion/sd-v1-4.ckpt -GpuOwnershipRecord C:/FlexLabEvidence/titan-ownership.json -OutputPath C:/FlexLabEvidence/titan-run-002 -VramProfile balanced
```

The equivalent Python command is:

```powershell
python scripts/trajectory_lab_campaign.py --run --model sd-v1-4 --checkpoint C:/EasyDiffusion/models/stable-diffusion/sd-v1-4.ckpt --thread-check C:/FlexLabEvidence/titan-ownership.json --source-sha FULL_40_CHARACTER_SHA --server-source-sha FULL_40_CHARACTER_SHA --output C:/FlexLabEvidence/titan-run-002 --vram-profile balanced
```

`--run` is required to submit anything. The transport permits loopback HTTP only, refuses redirects and uses the actual task ID returned by the queue. Deadline/error/keyboard interruption cancellation targets only that submitted task. An unfinished model evaluation may complete before the existing application stop mechanism returns; there is no promise of instantaneous GPU preemption.

The plan can be narrowed using repeated `--preset ID` arguments. Native controls and seed-2 repetitions remain present. A fresh full campaign is required before claiming full acceptance; a narrowed run is diagnostic evidence.

## Evidence and pass conditions

The campaign saves `campaign.json`, `provenance.json`, atomic `results.json`, all returned PNGs and per-image hashes. It hashes the operator-selected checkpoint and records the server-reported model path, architecture contract and runtime versions. Corroborate that resolved model path against the selected checkpoint; a model name alone is insufficient evidence of identical weights.

For every authored task, it compares the running server's source digests for `trajectory_program.py`, `trajectory_engine.py`, `trajectory_execution.py` and `sampler_adapters.py` against the verified local source. These are active-module checks, not an attestation of every installed package or the entire server. The separate installed-server SHA remains an operator declaration and must agree with the logged launcher source.

The automated physical pass conditions are:

- Every returned image has exactly the requested 512 × 512 dimensions and generation seed.
- The server echoes the exact authored program; an old backend that ignored the field fails.
- All four active-module hashes match the evaluator source.
- Neutral Euler/Heun finals match their ordinary native references in decoded RGB pixels.
- Each seed-2 repeat matches **every** captured step and representation in decoded RGB pixels.
- No partial, cancelled or recovered image is accepted as a successful final.
- The run completes within explicit budgets without silently reducing resolution, capture steps or image count.

Raw PNG file hashes and decoded RGB hashes are both retained. Pixel equality is the neutrality/repeatability comparison: unrelated PNG metadata should not create a false pixel difference. If a check fails, preserve the result directory, the application log and the adverse response file. The campaign stops before adding further tasks, records failure and retains completed evidence.

Record GPU/RAM/latency observations independently during the run. The engine's `observed_device_allocated_bytes` measures process allocation at denoiser-return boundaries; it is **not** an isolated hardware peak, nor a complete decoder peak. A read-only `nvidia-smi` sample log can complement it:

```powershell
nvidia-smi --query-gpu=timestamp,uuid,name,memory.used,memory.total,utilization.gpu,temperature.gpu,power.draw --format=csv --loop-ms=500 --filename=C:/FlexLabEvidence/gpu-samples.csv
```

Stop only that monitor with Ctrl+C. Record other GPU processes and the sampling interval; global device memory includes them. Do not report a per-frame monitor sample as a proven instantaneous peak.

## Minimal Low and High profile follow-up

After the 68-case **Balanced** campaign, run the same checkpoint, prompt, CFG, 512 × 512 dimensions and four generation seeds under **Low**, then **High**, selecting only `reference-heun` and `core-bloom`. This is **18 tasks per profile, 36 additional tasks**: eight ordinary native controls, eight authored cases and two seed-2 repeats. It covers neutral authored Heun and the preset bank's highest planned denoiser count (Core bloom: 86 evaluations at 30 updates), including forked-state and sparse-capture memory. This is a focused profile check, not a second full artistic survey.

```powershell
python scripts/trajectory_lab_campaign.py --run --model sd-v1-4 --checkpoint C:/EasyDiffusion/models/stable-diffusion/sd-v1-4.ckpt --thread-check C:/FlexLabEvidence/titan-ownership.json --source-sha FULL_40_CHARACTER_SHA --server-source-sha FULL_40_CHARACTER_SHA --output C:/FlexLabEvidence/titan-low-002 --vram-profile low --preset reference-heun --preset core-bloom
python scripts/trajectory_lab_campaign.py --run --model sd-v1-4 --checkpoint C:/EasyDiffusion/models/stable-diffusion/sd-v1-4.ckpt --thread-check C:/FlexLabEvidence/titan-ownership.json --source-sha FULL_40_CHARACTER_SHA --server-source-sha FULL_40_CHARACTER_SHA --output C:/FlexLabEvidence/titan-high-002 --vram-profile high --preset reference-heun --preset core-bloom
```

Maintain the fresh ownership record throughout both runs. Auto-derating remains explicitly off. Confirm the requested and effective worker profile, model reload/offloading logs, exact size/seed/count, per-profile neutral equality and seed-2 repeat equality. Capture runtime, process allocation observations and the independent device-memory log; retain any OOM. Compare Low/High/Balanced images and timings, but do not assume bitwise equality **between** memory profiles: a profile can select different attention/offloading arithmetic. Within-profile neutrality and repeatability remain the automated gates. The same explicit laboratory budgets apply in all three profiles; an over-budget request must still fail without resizing or dropping captures. This TITAN campaign does not establish 4 GB GPU or 1024 × 1024 OOM acceptance.

## Windows and Firefox interaction checks

Use the actual installed app in Firefox after the source/campaign prerequisites are satisfied. The hosted Chromium fixture is software evidence for real DOM/Canvas/image-decoding behavior; it does not replace these physical checks.

| Check | Expected behavior |
|---|---|
| Generate → Sampler Lab → Generate | One shared editor/gallery, persistent ordinary parameters, no authored program or budget in ordinary Generate requests |
| Explicit enable | Trajectory rendering requires the checkbox in Sampler Lab; enabling a control elsewhere cannot bypass the workspace gate |
| Initial solver | Main Sampler and program solver must match; incompatible selections fail explicitly |
| Timelines | At an `after_step: 8` fork/handoff, update 8 precedes the change and update 9 uses it |
| Curves | Hold, linear and smoothstep modes remain independent for each lane after JSON export/import |
| Spatial regions | Weights use actual latent-cell centres; radial geometry respects nonsquare latent-grid aspect |
| Numerical progress | Completed-step, sigma, active solver, branch and execution metadata appear even when no image decodes during sampling |
| Frame scrubbing | One asynchronous image decode; rapid scrubbing or clearing cannot replace the current frame with stale work |
| Cancel this render | Cancels the selected task only; unrelated queued/running tasks remain intact |
| Persistence | Local save is explicit and includes the prompt; import restores exact seed/resolution without queueing a task |
| Evidence attachment | Export only attaches observations to a matching complete request; changing prompt, model, dimensions or budget prevents incorrect association |
| VRAM controls | High/Balanced/Low and explicit execution budgets remain accessible; no hidden size reduction or invented Ultra Low profile |

Manually request too-small tensor/capture/evaluation/time limits and verify an explicit refusal or classified stop. After a stopped experiment, run an ordinary fixed-seed generation and confirm no laboratory state leaks into it. Test cancel before a fork, during branch execution and during post-sampling decode. Keep the exact requests and task streams for each.

## Artistic review and acceptance boundary

Compare each recipe with the same-seed native reference and the other recipes at matched checkpoint, CFG, dimensions and runtime. Review early structure, later contours, local material treatment, coherence across region boundaries and any useful transient intermediate states. A spatial exchange weights latent cells; it does not confine the neural network's receptive field or attention to those cells.

Record which ten creative hypotheses produce a worthwhile effect, which collapse into an ordinary-looking result, and which destabilize or degrade it. Retain adverse examples. Equal step counts do not imply equal denoiser calls: a Heun corrector and a second branch add actual work. Compare timing alongside the recorded NFE and source-bound trace.

Successful software tests or pixel repeatability alone do not establish that the presets are artistically distinctive. Until the owner reviews the real outputs, describe the bank as executable experimental configurations. Keep the path opt-in and the PR Draft/HOLD; no ordinary-generation default promotion follows automatically from this campaign.
