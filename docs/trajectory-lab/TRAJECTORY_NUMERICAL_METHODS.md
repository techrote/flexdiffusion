# Trajectory numerical methods

**DIFFUSION-TRAJECTORY-LABORATORY-002 — Experimental / Draft / HOLD.**

This note explains the implemented numerical operations and the boundaries of
their evidence. Recipe construction, controls and examples are in the
[authoring guide](TRAJECTORY_PROGRAM_AUTHORING.md). Actual checkpoint inference,
artistic outcomes, physical VRAM behavior and Windows/Firefox acceptance remain
unverified for this candidate until the
[TITAN RTX campaign](TITAN_RTX_TRAJECTORY_CAMPAIGN.md) has recorded results.
No GPU inference was performed for the numerical work described here.

## State, schedule and observation boundaries

Let $x_i$ denote the primary latent after $i$ completed updates and let the
actual native schedule be

$
\sigma_0>\sigma_1>\cdots>\sigma_{S-1}>\sigma_S=0.
$

The adapter obtains this complete schedule from the loaded native denoiser,
scales the initial Gaussian once by $\sigma_0$, and gives owned copies to the
[engine](../../ui/easydiffusion/trajectory_engine.py). The engine never rebuilds
the remaining schedule, rescales a fork as initial noise, or accepts a foreign
schedule as an equivalent coordinate system. The actual values and a digest
are recorded. Schedule and latent must share their floating dtype and device;
implicit precision conversion is refused.

A handoff `after_step: N` changes the method used for update $N+1$, beginning
at the existing $(x_N,\sigma_N)$. Euler and Heun carry no derivative history
between these completed updates. Their shared coordinate system makes this
handoff well-defined; it does not make multistep or ancestral states equivalent.
Curves use the absolute update coordinate
$u_j=(j-1)/\max(1,S-1)$, including on a branch. A branch does not restart its
curves at zero.

The sampling callback follows native k-diffusion semantics: index $i$
observes the state entering update $i+1$, after any authored churn, with the
clean estimate evaluated at that state. Metadata distinguishes `before_update`
from `after_churn` and records both $\sigma_i$ and $\hat\sigma_i$. It is not
a post-update image. The actual trace is appended only after a whole update
commits; the ordinary returned tensor is authoritative only on completion.
Cancellation and numerical stops retain the preceding completed finite state.
These boundaries follow the pinned native implementation [1].

## Euler and Heun updates

Write $D_\theta(x,\sigma;c)$ for the wrapped model's predicted clean latent
with fixed conditioning $c$. After optional churn, the engine evaluates

$
d_i=\frac{\hat x_i-D_\theta(\hat x_i,\hat\sigma_i;c)}{\hat\sigma_i},
\qquad h_i=\sigma_{i+1}-\hat\sigma_i.
$

Euler commits

$
x_{i+1}=\hat x_i+h_i d_i.
$

For a nonzero next sigma, Heun first constructs the Euler predictor
$x^E=\hat x_i+h_i d_i$, then evaluates

$
d_i^{(2)}=\frac{x^E-D_\theta(x^E,\sigma_{i+1};c)}{\sigma_{i+1}},
\qquad
x_{i+1}=\hat x_i+\frac{h_i}{2}(d_i+d_i^{(2)}).
$

When $\sigma_{i+1}=0$, Heun uses the Euler update and avoids dividing by zero.
The arithmetic order follows `sample_euler`, `sample_heun` and `to_d` in
k-diffusion **0.0.12**, pinned to commit
`5b3af030dd83e0297272d861c19477735d0317ec` [1]. The engine retains its upstream
MIT notice.

An uninterrupted Euler lane uses $S$ denoiser evaluations; an uninterrupted
Heun lane uses $2S-1$. Handoffs and branches alter that count, so equal nominal
steps are not equal computational work. Planned counts are checked before
execution and actual calls are counted separately per lane. A guard refusal
before entering the denoiser does not count as an evaluation. A call that
returns after its deadline still counts, but its update is not committed.

## Churn and correlated noise

For update $j=i+1$, let $c_j$ be the authored churn and $a_j$ the noise
amplitude. The implementation uses

$
\gamma_i=\min(c_j/S,\sqrt{2}-1),\qquad
\hat\sigma_i=(1+\gamma_i)\sigma_i,
$

$
\hat x_i=x_i+a_j\eta_k\sqrt{\hat\sigma_i^2-\sigma_i^2}.
$

The positive-churn events index the private noise stream; zero churn draws no
noise. Positive churn still advances the stream when its amplitude is zero.
This is the native churn construction with explicitly authored controls [1].
The next scheduled sigma remains $\sigma_{i+1}$.

Each lane has its own seed and fixed memory $m\in[0,1]$. Starting with a fresh
standard Gaussian field, subsequent fields satisfy

$
\eta_k=m\eta_{k-1}+\sqrt{1-m^2}\,\epsilon_k,
\qquad \epsilon_k\sim\mathcal N(0,I).
$

With independent fresh fields, these coefficients preserve the standard
Gaussian marginal variance mathematically. They intentionally change temporal
correlation. At $m=0$ the fields are fresh; at $m=1$ the first field is held
without further draws. A gap containing zero-churn updates does not advance or
decay this event-indexed memory. Neither correlated noise nor nonunit amplitude
is claimed to reproduce an ordinary stochastic sampler's distribution.

Generators belong to the run, not the process-global RNG. Reproducibility
requires recording the generation seed and both authored noise seeds, together
with their controls, schedule and runtime.

## Common-prefix forks and spatial exchange

A fork after update $N$ starts with an owned copy $z_N=x_N$. The branch
shares model weights, conditioning, latent layout and exact schedule, then
advances independently using its own methods and noise stream. After both lanes
finish the same update, the primary receives

$
x_{i+1}=(1-\alpha_i M)\odot x^P_{i+1}
       +\alpha_i M\odot z_{i+1},
\qquad \alpha_i\in[0,1],\quad M\in[0,1]^{H\times W}.
$

The branch does not receive the exchanged primary state. The analytic mask is
sampled at the actual latent cell centers and broadcast across channels; no
image or latent is resized. Hard zero and one endpoints preserve their exact
source values. Float16 exchange accumulates in owned float32 temporary buffers
and returns the original dtype, preventing an intermediate overflow between
finite opposite-signed states. Its working-memory estimate includes these
temporary buffers.

This is a defined experimental latent operation, not a variance-correct reverse
diffusion transition. Even in a scalar Gaussian example with equal variances
$v$, the variance of a blend depends on correlation $\rho$:

$
\operatorname{Var}[(1-\alpha)X+\alpha Z]
=v\big[(1-\alpha)^2+\alpha^2+2\rho\alpha(1-\alpha)\big].
$

Forks are correlated and share their prefix. Treating them as independent noise
and applying an automatic variance normalization would be unjustified. The
instrument therefore exposes the exchange explicitly. Later denoising and VAE
decoding can spread effects beyond the mask; it is not a final-pixel locality
guarantee. Whether these perturbations make compelling images remains an
inference experiment, not a conclusion from scalar fixture differences.

## Compatibility and refusal contract

The adapter verifies the loaded model, rather than inferring its family from a
checkpoint filename. The complete admission and budget logic is in
[`trajectory_execution.py`](../../ui/easydiffusion/trajectory_execution.py).

| Boundary | Admitted by the new program path | Refused or left unqualified |
|---|---|---|
| Backend/model | Classic SD1 epsilon prediction; four-channel latent; CLIP-768 conditioning; latent scale `0.18215`; factor-eight spatial layout | Other backends, v-prediction, SDXL/Flux formats, hybrid/image conditioning, unverified model layouts |
| Integration | Euler and Heun on the one native finite, strictly decreasing schedule ending at zero | Foreign schedules, duplicate/nonpositive interior sigmas, implicit dtype/device conversion |
| Handoffs | After completed updates; no cross-update history to transfer | PLMS/LMS/DPM histories, ancestral RNG histories or arbitrary saved latent observations |
| Forks | One owned common-prefix state, same model/conditioning/sigma/layout, independent continuation | Cross-model/state-format exchange or a persistent checkpoint imported as a branch |
| Request | Explicit seed, one image per task, requested dimensions retained exactly, validated controls and budgets | Silent resizing, rounding, image-count reduction, unsupported transforms or simultaneous Circuit Bend/program payloads |
| Failure | Cooperative stop checks around every denoiser call; whole-update finite commit | Forced kernel preemption or labeling retained partial state as a completed final |
| Inspection | Bounded actual scalar traces and selected intermediate observations | Treating a clean estimate as a future solver state or an image decode as an exact restart checkpoint |

An in-process checkpoint probe additionally binds the owner, schedule, program,
conditioning, configuration, latent layout and private RNG state. It is not an
application-level persisted resume format. The older
[resume audit](SAMPLER_RESUME_RESEARCH.md) explains why a latent alone is
insufficient for the other sampler families.

## Existing PLMS/DDIM history experiments

PR #8's Circuit Bend path remains separate from the new program engine. Its
epsilon-prediction PLMS/DDIM pair must share actual timesteps, step count and
exact finite alpha buffers. Native Torch and NumPy buffer representations are
checked without conversion; notably the upstream `alpha_prev` buffer is NumPy.
DDIM's authored eta noise coefficient is intentionally allowed to differ from
PLMS's deterministic coefficient. See the
[current compatibility check](../../ui/easydiffusion/sampler_mixing.py) and the
[original PR #8 implementation](https://github.com/techrote/flexdiffusion/blob/70be959a9a1f9aab5250229a438738cb9617ff24/ui/easydiffusion/sampler_mixing.py).

| Existing control | Exact operational meaning |
|---|---|
| Shared history | Alternating mode appends the epsilon result from either active sampler to PLMS's rolling history. Coupled mode appends an exchange-weighted PLMS/DDIM epsilon blend. These are explicit experimental histories. |
| Stale history | Alternating DDIM updates leave PLMS's stored epsilon entries unchanged; PLMS updates advance them. Coupled mode appends the PLMS epsilon without mixing the donor epsilon. The name does not assert a valid uninterrupted PLMS history after state exchange. |
| Reset history | Alternating mode clears history when the selected sampler changes. Coupled mode clears it after a positive exchange; otherwise it appends PLMS's result. Subsequent PLMS updates rebuild their history through native warm-up. |
| Frozen history | The separate PLMS-history mode copies the first eligible three-entry history and blends it into later updates by the authored strength/window. Live history still advances; neither the latent nor model evaluation is frozen. |

These meanings follow the sampler-mixing and history-freeze code [2][3]. They
are controlled departures from an ordinary uninterrupted solver, not generic
history-conversion rules. Frozen history and `mix_history=reset` are different
controls. Seed-donor history and related options are described in
[Sampler Output and Bends](SAMPLER_OUTPUT_AND_BENDS.md).

## Evidence and reproducibility limits

The frozen engine test inventory contains **35 NumPy methods and 10 native
methods**. The initial native neutral matrix contains **48 configurations**:
two solvers, four seeds, three step counts and two dtypes. The added float16
matrix contributes eight, giving **56 current native neutral configurations**.
Final integration qualification requires the final candidate's exact-head CI;
these inventory counts do not themselves establish that result.

The executed model-free recipe campaign covered twelve recipes and four seeds,
with **48/48 exact repeated arrays and actual traces**. Thirty-update recipes
used 30–86 denoiser evaluations. Its explicit nonlinear fixture measures finite
behavior, state evolution, deterministic replay and work accounting. It is not
a trained diffusion model, image-quality assessment or VRAM benchmark. The
[campaign script](../../scripts/trajectory_numerical_campaign.py) runs NumPy or
Torch on CPU and records source, recipe and schedule digests. Final exact-head
campaign artifacts supersede earlier dirty-checkout reports.

Native tests compare against the actual pinned k-diffusion functions, including
neutral runs, handoffs, common-prefix forks and fresh seeded churn. Exact
equality is asserted within the tested runtime. NumPy and Torch have different
random generators; CPU/GPU, library versions and hardware may also differ.
No cross-backend or cross-device bitwise guarantee follows from these tests.
Strict qualification requires real runtime imports, `FLEX_REQUIRE_NATIVE=1`
and zero skipped tests, with an exact source checkout and unchanged executed
files. Model checkpoint hashes, actual images, memory observations and owner
acceptance belong to the separate TITAN campaign.

## Sources

- **[1]** Katherine Crowson, [k-diffusion 0.0.12 `sampling.py`, pinned commit](https://github.com/crowsonkb/k-diffusion/blob/5b3af030dd83e0297272d861c19477735d0317ec/k_diffusion/sampling.py): `to_d`, `sample_euler`, `sample_heun`, churn and callback placement.
- **[2]** [PR #8 sampler mixing at its CPU qualification checkpoint](https://github.com/techrote/flexdiffusion/blob/70be959a9a1f9aab5250229a438738cb9617ff24/ui/easydiffusion/sampler_mixing.py): alternating/coupled history semantics.
- **[3]** [PR #8 circuit-bend implementation at the same checkpoint](https://github.com/techrote/flexdiffusion/blob/70be959a9a1f9aab5250229a438738cb9617ff24/ui/easydiffusion/circuit_bend.py): `NoiseMemory` and `PLMSHistoryFreeze`.
- **[4]** [Pinned SDKit sampler entry and initial-noise construction](https://github.com/easydiffusion/sdkit/blob/ecdf791aab21392276171444981e726a64ee24bb/sdkit/generate/sampler/sampler_main.py), plus [its k-diffusion adapter](https://github.com/easydiffusion/sdkit/blob/ecdf791aab21392276171444981e726a64ee24bb/sdkit/generate/sampler/k_samplers.py).
