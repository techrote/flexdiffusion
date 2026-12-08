# Diffusion Trajectory Laboratory 002

FlexDiffusion's trajectory laboratory authors the actual denoising computation:
which solver advances each update, when a second path forks, which private
noise stream perturbs each path, and where one completed latent exchanges
information with the other.

**Disposition: experimental / Draft / HOLD.** The new path is opt-in in
**Sampler Lab**. Ordinary Generate has no trajectory-program payload.
The executable recipe bank contains two neutral references and ten artistic
hypotheses. Trained-model images, TITAN memory behavior and physical
Windows/Firefox acceptance require the campaign below. The older PR #8
gallery predates this laboratory and is not evidence for its new recipes.

## Start here

| Goal | Entry point |
|---|---|
| Author a program or understand its JSON | [Authoring guide](TRAJECTORY_PROGRAM_AUTHORING.md) |
| Inspect numerical equations and compatibility | [Numerical methods](TRAJECTORY_NUMERICAL_METHODS.md) |
| Run the physical evaluation | [TITAN RTX campaign and Windows guide](TITAN_RTX_TRAJECTORY_CAMPAIGN.md) |
| Inspect executable recipes | [Versioned recipe bank](../../ui/media/trajectory-program-presets.json) |
| Run software qualification | [Exact-source workflow](../../.github/workflows/trajectory-laboratory.yml) |
| Understand inherited memory controls | [VRAM policy](../VRAM_SAFETY_PREFLIGHT.md) |
| Understand inherited workspace separation | [Generation workspaces](GENERATION_WORKSPACES_BLEND_LAB.md) |
| Review the integrated candidate | [Draft PR #12](https://github.com/techrote/flexdiffusion/pull/12) |

In the app, open Sampler Lab, explicitly enable Trajectory Program, choose a
recipe, and match the main sampler to the recipe's initial Euler or Heun solver.
Keep an explicit generation seed and one image per task. Inspect the resolved
timeline and resource plan before submitting. Saving or importing an experiment
does not queue a render.

The inspector can resolve a recipe without Torch, a model or a server:

```bash
python scripts/inspect_trajectory_program.py --preset glass-seam --steps 30 --width 512 --height 512
```

## Source integration

The candidate is based on PR #8's sampler branch, not a merge into main.

| Inspected source | Pinned head | Treatment |
|---|---|---|
| [PR #8](https://github.com/techrote/flexdiffusion/pull/8), sampler circuit bending | `70be959a9a1f9aab5250229a438738cb9617ff24` | Preserves native capture/bending and explicit PLMS/DDIM history modes; strengthens shared alpha-schedule validation |
| [PR #10](https://github.com/techrote/flexdiffusion/pull/10), workspaces/compositor | `f789dc7fdddbfeb99e88fb72d814385a8764ace0` | Brings forward Generate/Sampler Lab isolation and the existing Blend Lab without replacing newer PR #8 sampler work |
| [PR #11](https://github.com/techrote/flexdiffusion/pull/11), VRAM policy | `22c85c030ebd3af82892017537b2a7556129f08a` | Integrates requested-size controls and per-worker conservative profile advice; keeps launch-only backend restrictions explicit |

PR #11's browser preflight is an estimate. The worker rechecks each job on the
device that actually claims it. High, Balanced and Low remain the real available
profiles; there is no invented Ultra Low setting. An active laboratory request
still goes through this normal memory-policy boundary. The physical campaign
sets an explicit profile and disables automatic derating for controlled comparisons.

For PR #8 PLMS/DDIM mixing, matching integer timesteps alone is insufficient.
The selected alpha, previous-alpha and square-root-noise buffers must match in
shape, precision, device and value, and be finite. Pinned LDM represents previous
alphas as NumPy arrays and other buffers as Torch tensors; matching native
representations are checked without conversion. DDIM's explicit eta coefficient
may differ because it is an authored stochastic update.

## Actual execution and observation

A program is validated on the original HTTP payload before request-model
coercion, again on the owning worker, and against the loaded model and actual
sigma/latent tensors at the sampler boundary. A backend changed after queueing
is refused before model loading.

The new Euler/Heun kernel uses the native k-diffusion sigma array obtained from
the loaded classic model. Both paths use the same conditioning and original
schedule. A handoff occurs only after the named completed update. A branch
clones that actual latent once, keeps its own private noise stream, and advances
independently thereafter. Exchange occurs only after both paths reach the same
next sigma. It never treats a PLMS history, foreign latent file or arbitrary
sigma schedule as interchangeable state.

Uniform, linear, radial and band masks weight actual latent-cell centres on the
unchanged requested grid. Exchange is a bounded convex operation between the
two compatible states. It is an artistic intervention, not a claim that the
mixed state has a freshly sampled diffusion marginal. Later model attention and
convolutions can spread a local intervention outside its mask.

Each completed update records actual sigma values, active solver(s), denoiser
evaluations, churn, exchange weight, latent RMS and branch-divergence RMS.
Metadata records the program, schedule, model contract, runtime versions and
four active module digests. The final response distinguishes a completed result
from a stopped or cancelled experiment.

Live progress is numerical. Selected denoised estimates and solver-state
snapshots are retained within explicit bounds and decoded sequentially after
denoising, avoiding concurrent UNet and preview-decoder work. Browser frame
decoding is asynchronous and coalesced to one active request. Obsolete scrub
results cannot replace a newer selection.

## Compatibility contract

| Boundary | New trajectory-program policy |
|---|---|
| Backend | Classic `ed_classic` only; other ordinary generation backends remain independent |
| Model | Actual epsilon prediction, four-channel input/output, cross-attention conditioning width 768, latent scale 0.18215 |
| Generation mode | Plain txt2img, one image per task, explicit unsigned 32-bit seed |
| Initial solver | Selected native sampler must match the program's Euler or Heun solver |
| Schedule | One finite, strictly descending native sigma array terminating at zero; no conversion or resampling |
| Tensor identity | Shape, dtype and device must agree; a mixed-precision schedule is refused rather than silently cast |
| Dimensions | Positive multiples of eight; exact latent layout and final/intermediate decoded image sizes are checked |
| Unqualified features | Img2img/inpainting, alternate schedulers, reference images, ControlNet, LoRA, hypernetworks, embeddings, alternate text encoders, seamless tiling and post-filters are refused |
| Concurrent experiments | Circuit Bend and the legacy saved-trajectory recorder cannot share an active program request |
| Saved state | JSON saves recipes and evidence; imported latent-state resume is not supported |

The engine's same-run checkpoint tests preserve private RNG and branch state.
They do not expose a user-facing restart format. Checkpoints cannot be restored
into a different runner, schedule, model, conditioning or program.

## Bounds, cancellation and recovery

| Explicit limit | Default | Meaning |
|---|---:|---|
| Working tensors | 128 MiB | Conservative estimate of laboratory-owned latent working buffers |
| Retained captures | 32 MiB | Snapshot plus requested-size decoded/encoded-image reservation |
| Intermediate images | 12 | Actual requested representations; the authoritative final is separate |
| Denoiser evaluations | 256 | Includes Heun correctors and the second branch |
| Denoising time | 300 seconds | Cooperative wall-time check around every model evaluation |

A request over a known preflight limit fails explicitly; it is not resized or
silently reduced to fewer captures. Working-buffer estimates reserve 12 latent
equivalents for one path, 16 for a float32/float64 branch and 20 for a float16
branch. Model weights, attention workspaces, VAE peaks and other processes are
outside that estimate. Observed process allocation at denoiser-return boundaries
is reported with that limited scope, not called an isolated peak.

The owning task's cancellation state is checked before and after every model
evaluation, including branch and corrector work after the last progress callback.
Cancellation also surrounds retained-state and preview decoding. A running GPU
kernel cannot be preempted by these cooperative checks.

A numerical stop retains the last fully completed finite primary state, before
churn or any uncommitted predictor. A branch failure discards the corresponding
primary candidate as well. In-place backend faults cannot corrupt the owned
retained boundary. A recovered image is labeled as retained state and does not
satisfy `trajectory_success`. Cancellation discards final output; unexpected
backend failures propagate. Decoder size errors fail without resizing, and
temporary callback latent references are released on every exit.

## Reproducibility and software evidence

An experiment stores the complete request, independent noise seeds, normalized
program and execution budgets. Observations are attached only when the complete
canonical request matches; transport request/session IDs are excluded from that
identity. Changing the prompt, model, dimensions, seed or budget prevents
unrelated evidence from being attached.

The exact-source Actions workflow checks schema/admission, synthetic numerical
fixtures, Python/JavaScript mask and timeline agreement, genuine Chromium DOM
and Canvas behavior, and the pinned native solver/application runtime on Linux
and Windows. The native gate rejects every skipped selected test. The new HTTP
tests traverse the real queue, worker, backend, ContextVar dispatcher, kernel,
capture collector and result stream; checkpoint loading, conditioning and VAE
decoding are explicitly synthetic fixtures.

The numerical campaign executes all twelve programs at seeds 2–5 against a
bounded nonlinear denoiser fixture and checks exact same-runtime repeats.
Reports include source-file hashes, runtime details, actual traces and finite
output checks. NumPy, CPU Torch, Windows and Linux results have separate
provenance. They do not imply cross-device or cross-version bitwise identity.

The hosted workflow also builds a source evaluator ZIP from its clean exact
checkout, verifies the extracted manifest under PowerShell, compiles the
68-request physical plan and runs CPU qualification from the extracted kit.
The kit requires an existing compatible runtime and model. It includes neither
Python/CUDA nor model weights.

Use the workflow run and artifact associated with the candidate commit under
review. A successful earlier head is not qualification of later changes. The
physical campaign remains necessary for checkpoint loading, visual outcomes,
real VRAM/latency and Windows 11/Firefox interaction.
