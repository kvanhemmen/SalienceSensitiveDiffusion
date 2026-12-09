# SalienceSensitiveDiffusion

Information-theoretic salience-guided diffusion sampling, on 2-D Gaussian
mixture toy problems and on Stable Diffusion v1.5.

## Theory

Given a differentiable feature map φ: ℝ^{d_in} → ℝ^{d_out}, the preattentive
saliency of a point x is defined by Loog (2005) as:

    S(x) := det( J_φ(x)ᵀ J_φ(x) )

where J_φ(x) is the Jacobian of φ at x. This is the Gram determinant of the
Jacobian, measuring how much φ stretches the local volume around x. For
numerical stability the code works with log S. When φ is scalar
(d_out = 1, as for all current φ variants), this reduces to

    log S(x) = 2 log ‖∇ₓ φ(x)‖

Salience is used to steer the reverse diffusion process in two ways:

- **Gradient guidance (main method).** At each reverse diffusion step, compute
  the feature map φ, evaluate the salience functional S_φ, differentiate it
  with respect to the current diffusion state x_t, and add the resulting
  gradient as a guidance term to the reverse update (in the style of
  classifier guidance, Dhariwal & Nichol 2021):

      μ_guided = μ_t + s · σ_t² · ∇ₓ log S(x_t)

- **Resampling.** At each step, draw K candidate next states from the DDPM
  posterior, score each by S(x), and keep the most salient.

In both cases, guidance can be applied at every step or only every n-th step
(`guidance_frequency`).

## Repository structure

```
SalienceSensitiveDiffusion/
├── diffusion/
│   ├── model.py              # MLP / ConditionalMLP denoisers and embeddings
│   └── scheduler.py          # NoiseScheduler, reverse_step, reverse_mean, predict_x0
├── salience/
│   ├── sampler.py            # PhiBase, log_salience, SalientSampler
│   ├── phi.py                # 2-D φ variants (Diversity, ScoreNorm, ScoreAlignment, Tailness)
│   └── tailness_sampler.py   # Sampling loops for the Tailness φ variants
├── sd/
│   ├── phi_sd.py             # φ variants for Stable Diffusion latents
│   └── pipeline.py           # SalienceGradSDPipeline (salience-guided SD)
├── experiments/
│   ├── gmm.py                # GaussianMixture, gmm_pdf_contour
│   ├── conditional_gmm.py    # Two-class GMM, noisy classifier, classifier guidance
│   ├── evaluation.py         # Metrics and plotting helpers
│   ├── comparison.py         # Saving samples/figures, multi-panel comparisons
│   ├── visualize_salience.py # Salience heatmaps, vector fields, trajectories
│   └── checkpoints.py        # Model loading and saving
├── notebooks/
│   ├── gmm_experiment.ipynb  # Unconditional 2-D GMM experiments
│   ├── conditional/          # Conditional GMM + classifier guidance, one notebook per φ
│   ├── submodal/             # "Submodal" GMM experiments, one notebook per φ
│   ├── image_generation/     # Stable Diffusion generation, evaluation and figures
│   ├── archive/              # Older notebooks
│   ├── interval_guidance_*.py              # SD: guidance in only half of the steps
│   ├── trajectory_comparison_baseline_generator.py  # SD: decoded intermediate steps
│   └── scorenorm_*.py        # SD: ScoreNormPhi probes (NaN, scale, timing)
├── prompts/fixed_prompts.txt # Prompt list for SD experiments
├── outputs/                  # Saved models, samples and figures
└── vendor/code               # Git submodule (anujinho/code), used by archived notebooks
```

Clone with submodules if you need `vendor/code`:

```bash
git clone --recurse-submodules https://github.com/kvanhemmen/SalienceSensitiveDiffusion
```

## Design principles

**φ is the only thing you need to change** to alter sampling behaviour.
All φ implementations inherit `PhiBase` from `salience/sampler.py` and
implement `forward(x, t, context) -> Tensor` for a single sample. φ variants
that depend on the other samples in the batch also override
`forward_batched(X, t, context)`.

The `context` dict is the mechanism for passing external state into φ —
previously generated samples for diversity, the denoising model and scheduler
for score-based and tailness φ, etc.

## Implemented φ variants

### 2-D toy data (`salience/phi.py`)

**DiversityPhi** — promotes diversity. φ is the mean dissimilarity between x
and a set of reference samples:

    φ(x) = mean( [k(x, x_1), ..., k(x, x_N)] )  ∈ ℝ

High salience when x is dissimilar from the reference set. (An earlier
version used the full vector [k(x, x_1), ..., k(x, x_N)] ∈ ℝᴺ; the mean is a
much cheaper scalar proxy.) `forward` compares against a library of earlier
samples (context keys: `"library"`, optional `"self_index"`,
`"max_library_size"`); `forward_batched` compares each sample with the rest of
the current batch, which is what particle guidance uses.

**ScoreNormPhi** — φ(x) = ‖s_θ(x, t)‖, the norm of the model's score.
High salience where the score's magnitude changes fastest.
Context keys: `"model"`, `"scheduler"`.

**ScoreAlignmentPhi** — φ(xⁱ) = mean cosine similarity between the score at
xⁱ and the scores of the other samples in the batch (batched only).
Context keys: `"model"`, `"scheduler"`.

**TailnessLooPhi** — leave-one-out tailness: high salience when a sample's
Tweedie projection is an outlier from the rest of the batch.

    φ(x^k) = -log N( x̂_0(x^k) ; μ_{-k}, Σ_{-k} )

Context keys: `"others"` (Tensor, 1 × K-1 × d_in), `"model"`, `"scheduler"`.

**TailnessGlobalPhi** — same idea but with a shared reference Gaussian fit
from all K candidates. Cheaper than leave-one-out, often sufficient.
Context keys: `"ref_pool"` (Tensor, M × d_in), `"model"`, `"scheduler"`.

### Stable Diffusion latents (`sd/phi_sd.py`)

**DiversityPhiSD**, **ScoreNormPhiSD** and **ScoreAlignmentPhiSD** are the
latent-space versions of the above. They operate on (C, H, W) latents and use
the SD UNet; see the docstrings for their context keys.

## Usage

### 2-D toy data

```python
from diffusion.scheduler import NoiseScheduler
from salience.sampler import SalientSampler
from salience.phi import DiversityPhi

model = ...  # trained MLP, e.g. experiments.checkpoints.load_model(...)
scheduler = NoiseScheduler().to(device)
phi = DiversityPhi()

sampler = SalientSampler(model, scheduler, phi, K=16, device=device)

# Particle guidance: samples in the batch repel each other via the gradient
x_0 = sampler.sample_particle_grad_guided(x_T, guidance_scale=1.0)

# Resampling against a fixed library of earlier samples
x_0 = sampler.sample_resampling_guided(x_T, context={"library": existing_samples})
```

Other sampling methods on `SalientSampler`: `sample_grad_guided`,
`sample_particle_resampling_guided` and `sample_particle_grad_classifier`
(salience guidance combined with a noisy classifier, see
`experiments/conditional_gmm.py`).

For the tailness variants, use the dedicated samplers in
`salience/tailness_sampler.py`, which manage context automatically:

```python
from salience.tailness_sampler import sample_tailness_global

x_0 = sample_tailness_global(model, scheduler, x_T, K=16)
```

### Stable Diffusion

```python
import torch
from sd.pipeline import SalienceGradSDPipeline
from sd.phi_sd import DiversityPhiSD

pipe = SalienceGradSDPipeline.from_pretrained(
    "runwayml/stable-diffusion-v1-5", torch_dtype=torch.float16,
).to("cuda")

pipe.setup_phi(DiversityPhiSD(), context={})
pipe.set_salience_scale(200.0)
pipe.set_guidance_frequency(1)

images = pipe(
    prompt="a wooden chair in a blue room",
    num_images_per_prompt=8,
    num_inference_steps=500,
    guidance_scale=5.0,
).images
```

The scripts in `notebooks/` are run from the repository root, e.g.
`PYTHONPATH=$(pwd) python notebooks/interval_guidance_experiment.py`.

The notebooks are opened from their own folder (their output paths are
relative to it) and need the repository root on the Python path, e.g. start
Jupyter with `PYTHONPATH=/path/to/SalienceSensitiveDiffusion jupyter lab`
(PyCharm adds the project root automatically). Each notebook's first cell
describes what it runs.

## Adding a new φ

Subclass `PhiBase` and implement `forward`:

```python
from salience.sampler import PhiBase
import torch
from torch import Tensor

class MyPhi(PhiBase):
    def forward(self, x: Tensor, t: int, context: dict) -> Tensor:
        # x is shape (d_in,) — a single sample, not batched
        # return shape (d_out,) — must be differentiable w.r.t. x
        ...
```

If φ depends on the other samples in the batch, also override
`forward_batched(X, t, context)` (X has shape (N, d_in); return (N, d_out)).
Then pass an instance to `SalientSampler`.
