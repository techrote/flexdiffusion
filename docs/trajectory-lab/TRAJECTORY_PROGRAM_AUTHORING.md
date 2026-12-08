# Trajectory Program authoring — laboratory 002

Trajectory Programs describe the actual sequence of Euler and Heun updates on a
single classic Stable Diffusion 1.x denoising schedule. They can change integration
method at a completed boundary, vary bounded noise controls over time, fork the
live latent into an independent continuation, and exchange that continuation
through an analytic spatial mask.

**Status: experimental / Draft / HOLD.** The recipe bank contains authored
experiments and artistic hypotheses. It does not contain new full-model image
results or owner acceptance. Hosted numerical/application qualification and
physical TITAN RTX evaluation are separate evidence.

## Where to start

Use the Sampler Lab's explicit trajectory-program controls. Ordinary Generate
does not enable a program. Keep the selected sampler equal to the program's
initial solver; later handoffs belong to the program.

The [preset bank](../../ui/media/trajectory-program-presets.json) contains two
reference controls and ten creative experiments. Import/export preserves the
program, independent noise seeds, requested image dimensions and generation seed.
A program hash identifies the normalized authored controls. It cannot identify
model weights, package versions or the complete inference environment.

Before using a model, inspect a plan without loading the diffusion runtime:

```powershell
python scripts/inspect_trajectory_program.py --list
python scripts/inspect_trajectory_program.py --preset glass-seam --steps 30 --width 512 --height 512
python scripts/inspect_trajectory_program.py --preset echo-return --output echo-return-plan.json
```

The inspector returns an **authored plan**, including completed-boundary
semantics, per-update parameters, the exact requested latent-grid dimensions,
mask coverage statistics and an expected number of denoiser evaluations. It does
not contact a render server or perform inference. A bare program object can be
read with `--program my-program.json`. The full experiment envelope exported by
the UI should first be reduced to its `request.trajectory_program` object for
this command.

Physical evaluation, including source custody and TITAN occupancy checks, is
described in the [TITAN RTX campaign](TITAN_RTX_TRAJECTORY_CAMPAIGN.md).
The [Windows helper](../../scripts/trajectory_lab_windows.ps1) verifies the
candidate source and exposes the CPU qualification steps. Do not treat a plan,
a preview schematic or a synthetic denoiser output as an observed artistic result.

## Compatibility and boundary semantics

The application admits this path only for the qualified classic SD1 epsilon
model contract: four-channel NCHW latents, factor-eight spatial downsampling,
cross-attention with CLIP-768 conditioning and the SD1 latent scaling. It checks
the loaded model and actual runtime state; a filename is not compatibility
evidence. Image-to-image, other model families, adapter/modifier combinations and
other sampler families remain outside this path's qualification.

Every handoff uses the **same actual sigma array**. The program cannot provide
another array, import a latent in a different format or supply a PLMS/UniPC
history. Euler and Heun are historyless here; there is no multistep history to
translate when switching them. PR #8's PLMS/DDIM Circuit Bend experiments retain
their own gate and cannot be combined into the same request.

A handoff `{"after_step": 9, "solver": "heun"}` means that updates 1–9 use the
previous solver and update 10 uses Heun. The final boundary cannot host a
handoff because there is no subsequent integration update.

A branch `"after_step": 6` forks the owned primary state **after six completed
updates**. Update 7 is the first independently integrated branch update. A fork
at zero explicitly copies the initial live state; it does not create another
generation seed. Each branch has its own solver controls and private perturbation
noise seed. Its later handoff indices are absolute completed boundaries and must
follow the fork.

This branching API does not accept a `.safetensors` filename or an arbitrary
saved latent. Old latent artefacts remain unclassified for exact resume.
The legacy persistent trajectory recorder uses different callback semantics and
is refused when a Trajectory Program is active. Use the qualified sparse
intermediate-output path and experiment JSON instead.

## Program schema and temporal curves

[`trajectory_program.py`](../../ui/easydiffusion/trajectory_program.py) contains the
strict version-1 schema. Unknown keys, unsupported solvers, duplicate or unordered
boundaries, non-finite numbers and boolean/numeric-string substitutes are refused.
The default program is disabled.

| Field | Meaning and bound |
|---|---|
| `version` | Exactly integer `1`. |
| `enabled` | Explicit boolean; defaults to `false`. |
| `name` | Nonblank label, at most 80 Unicode characters. |
| `solver` | Initial `euler` or `heun`; must match the selected sampler. |
| `handoffs` | At most 32 strictly increasing `after_step` / `solver` entries. |
| `churn` | Curve whose keyframe values are within 0–100. |
| `noise_scale` | Curve whose keyframe values are within 0–4. |
| `noise_seed` | Independent unsigned 32-bit perturbation seed. |
| `noise_memory` | Correlation control from 0 (fresh) to 1 (held). |
| `branch` | Absent/null, or one branch with its own copy of the solver/noise fields, required `after_step`, `exchange` curve and `mask`. |

A branch exchange curve is bounded to 0–1. A single constant value is represented
by one keyframe; all controls use the same format:

```json
{
  "interpolation": "smoothstep",
  "points": [
    {"at": 0.0, "value": 0.0},
    {"at": 0.35, "value": 0.0},
    {"at": 0.6, "value": 0.45},
    {"at": 1.0, "value": 0.15}
  ]
}
```

There are 1–32 strictly ordered points per curve. The coordinate is normalized
over the **actual update count**:

\[
p_n = \frac{n-1}{N-1}, \qquad n=1,\ldots,N.
\]

For a single-update request, the coordinate is zero. The first and last authored
values are held outside their respective endpoints; no extrapolation occurs.
`hold` changes at the exact next knot, `linear` interpolates straight between
knots, and `smoothstep` uses \(s^2(3-2s)\) within each segment. These interpolants
stay within the endpoint values and cannot create an overshooting control.

Branch curves use this same global coordinate, rather than silently starting a
new 0–1 clock at the fork. The branch's exchange is zero before it exists.
Churn zero is a meaningful no-added-noise control; a private noise seed does not
replace the requested generation seed.

Noise memory uses a private Gaussian AR(1) stream on active churn draws. With
memory \(\rho\), the new field combines \(\rho z_{k-1}\) with
\(\sqrt{1-\rho^2}\,\epsilon_k\). Fresh draws begin with unit marginal
variance; the coefficients preserve that marginal variance in expectation while
intentionally changing temporal correlation. No per-sample renormalization is
performed. Memory one reuses the first field exactly. A second path owns its own
random stream; equal seeds can intentionally produce correlated streams.

### Minimal worked program

This program forks after update 8. The primary remains Euler. A Heun continuation
injects a bounded, gradually increasing amount through a soft rightward mask:

```json
{
  "version": 1,
  "enabled": true,
  "name": "Rightward continuation",
  "solver": "euler",
  "noise_seed": 123,
  "branch": {
    "after_step": 8,
    "solver": "heun",
    "noise_seed": 321,
    "churn": {
      "points": [
        {"at": 0.0, "value": 0.0},
        {"at": 0.4, "value": 3.0},
        {"at": 0.8, "value": 0.0}
      ]
    },
    "noise_memory": 0.75,
    "exchange": {
      "interpolation": "smoothstep",
      "points": [
        {"at": 0.0, "value": 0.0},
        {"at": 0.3, "value": 0.0},
        {"at": 0.75, "value": 0.4},
        {"at": 1.0, "value": 0.15}
      ]
    },
    "mask": {
      "kind": "linear",
      "axis": "x",
      "start": 0.35,
      "end": 0.65
    }
  }
}
```

Use 30 steps for this example; nine or fewer leaves little or no independent
branch interval, and eight or fewer is refused. Missing fields receive the
documented schema defaults, then exports include their normalized values.

## Spatial exchange and its mathematical limits

The primary and branch first integrate to the same next sigma. The branch then
contributes to the primary with a per-cell convex coefficient:

\[
x_\mathrm{primary}
\leftarrow
x_\mathrm{primary}
+ e_n M \odot
\left(x_\mathrm{branch}-x_\mathrm{primary}\right).
\]

Here \(0\le e_n\le1\) is the authored exchange and \(0\le M\le1\) is the spatial
mask. The independently evolved branch is not modified by this exchange.
Zero/full coefficients have explicit endpoint behavior. No normalization
attempts to conceal the distribution change created by mixing correlated states.

This is an experimental latent-state operation. It is not an assertion that the
mixed state follows the ordinary diffusion marginal distribution. It is also
not regional prompting, an image compositor or a guarantee that pixels outside
the mask will remain unchanged: later denoising and VAE decoding can carry
effects across locations.

Masks are evaluated at the **actual latent cell centres**, with no pixel-image
resize, no invented channel conversion and no changed output resolution:

| Kind | Definition |
|---|---|
| `uniform` | One everywhere. Inversion gives exact zero everywhere. |
| `linear` | Smoothstep ramp from zero at `start` to one at `end` along `axis` x/y. |
| `radial` | One inside `radius` around `center_x`/`center_y`, then a smooth exterior falloff over `feather`. |
| `band` | One inside `start`–`end` along the selected axis, with smooth exterior feathering on both sides. |

All coordinate controls are finite and bounded 0–1; `start` must be below `end`
and radius must be positive. Feather zero selects an explicit hard edge for
radial/band masks. Invert complements any kind. Radial distance uses the shorter
latent side as its unit, so a circular region stays circular on a rectangular
image. The host mask allocation has an explicit 4,194,304-cell limit and fails
above that limit rather than resizing.

The analytical mask is broadcast across the identical batch/channel axes.
Both paths must retain the same shape, device, dtype, model contract and sigma.
A request cannot borrow an SDXL latent or reinterpret a PLMS epsilon history as
an Euler state.

## Recipe bank and comparison design

All recipes below use 30 steps, 512×512 and generation seeds **2, 3, 4, 5** for
the first physical campaign. Their independent noise seeds are recorded in each
program. These are hypotheses to examine, including adverse outcomes. No
aesthetic success is claimed before the model campaign.

| Recipe | Purpose | Fork after | Planned denoiser calls |
|---|---|---:|---:|
| Reference Euler | Native-equivalent control with no added noise or branch. | — | 30 |
| Reference Heun | Native-equivalent predictor/corrector control. | — | 59 |
| Contour relay | Euler composition, Heun middle development, Euler finish. | — | 44 |
| Pulse etching | Two correlated noise windows separated by quiet intervals. | — | 59 |
| Cobalt undertow | Early fork with perimeter-biased, slowly varying exchange. | 6 | 77 |
| Split horizon | Held-noise branch admitted through a vertical ramp. | 10 | 69 |
| Core bloom | Early divergent branch admitted through a feathered central disk. | 3 | 86 |
| Edge afterimage | Later peripheral continuation with a quiet final interval. | 12 | 77 |
| Glass seam | Narrow vertical exchange region with a temporal rise/fall. | 9 | 71 |
| Strata current | Horizontal exchange band and different solver handoff times. | 6 | 79 |
| Echo return | Noisy primary gradually returns toward a quiet shared-prefix continuation. | 4 | 81 |
| Tidal diptych | Three discrete exchange pulses across a soft left-right transition. | 8 | 80 |

The call counts are authored estimates, assuming the fixed schedule has one
final zero and the run is not cancelled. They are not measured timings. Equal
step counts are not equal computational budgets, especially with Heun and a
second path. Runtime metadata must retain the observed denoiser-call count.

For each creative recipe, retain the same request/model/seed and compare:

- Its initial solver without the program.
- The corresponding neutral program.
- The full recipe, repeated.
- The recipe with branch exchange zero, where a branch exists.
- A targeted ablation: remove a handoff, set churn zero, set memory zero, or use
  a uniform mask while changing nothing else.

The bundled evaluation selection is steps 5, 10, 15, 20 and 25, plus the first
and last selected raw solver-state boundaries. This is seven intermediate
representations and the ordinary final. Capture through PR #8's sparse marker;
do not enable the old persistent trajectory recorder. Generation should retain
requested size and seed when memory is limited, or refuse the request with its
explicit budget reason.

Review the final image and intermediate estimates separately. Record changed
composition, coherent structure, seams, repeated noise texture, excessive
distortion, non-finite recovery, runtime and memory. A useful result may be
abstract, but numerical failure or a mislabeled state must remain visible.
Repeat hashes establish repeatability only for the recorded model/runtime/device
conditions; they do not establish aesthetic quality or cross-GPU identity.

## Executable authoring qualification

The [authoring tests](../../tests/test_trajectory_program.py) require Python,
Pydantic and NumPy, with no model or GPU dependency:

```powershell
python -m unittest discover -s tests -p test_trajectory_program.py -v
```

They cover strict parsing and coercion refusal, interpolation endpoints and
convex bounds, one-step semantics, handoff/fork boundaries, stable canonical
identity, exact mask endpoints, radial geometry on rectangular grids, owned
mask arrays, allocation refusal, recipe-bank validity, CLI plans and atomic
output replacement.

The separate [Python/JavaScript comparison gate](../../tests/test_trajectory_cross_language.py)
also requires Node. It runs the actual browser helper against the backend's
authoring model: 128 mask samples on square/rectangular grids, all 360 updates
in the twelve preset timelines, disabled defaults and representative invalid
requests. Missing Node fails the gate instead of skipping it.

```powershell
python -m unittest discover -s tests -p test_trajectory_cross_language.py -v
```

The engine and HTTP tests separately qualify actual solver equations, state
ownership, local RNG isolation, same-sigma exchange, cancellation, numerical
divergence and application transport. A passing authoring test suite alone does
not qualify those runtime behaviors or full-model artistic outcomes. Consult
the exact candidate's CI records and the physical campaign report rather than
inferring their status from this document.
