<h1 align='center'> flowem</h1>

Minimal JAX implementations for a novel method for fitting generative models for latents given only noisy realisations of latents (i.e. density deconvolution). 

This code benchmarks this algorithm against existing methods on simple 2D datasets (e.g. spiral, moons, and circles). All methods learn an unconditional distribution from fixed noisy observations (i.e. we're not generating unrealistic amounts of noisy data during training).

<p align="center">
  <picture>
    <img src="assets/comparison.png" width=50% alt="Your image description">
  </picture>
</p>

<p align="center">
  <em> A plot showing different density deconvolution methods on a simple 2D spiral dataset. A finite and fixed noisy set of data is shown in yellow, which draws latents from the ground-truth PDF (black, background) and adds isotropic Gaussian noise to the latents. The samples drawn from the novel flow map based method (shown in red), which outperforms the existing methods (blue), even when updated with flow map architectures (green). </em>
</p>

Roughly speaking, these deconvolution methods train two models in an expectation-maximisation loop. First, a **posterior** generates possible clean points conditioned on a noisy observation. Second, a **prior** generates clean points without an observation.  A velocity teacher moves points along an ODE and a flow map learns to jump between points on that teacher's trajectory. 

### What differs between methods (in the plot above)

| Figure label (above) | Conditional inputs | Prior used during EM | Final generative model |
|---|---|---|---|
| Flow map EM (new) | residual `(x-y)/sigma` | an unconditional map refitted each round | distilled map |
| Flow matching DiffEM | clean position `x` | posterior samples of the clean latents | unconditional velocity fitted once |
| Flow map DiffEM | clean position `x` | posterior samples of the clean latents | velocity fitted once, then distilled |

DiffEM draws fresh corruption inside each training minibatch. Flow-map EM draws
a synthetic paired dataset from its current prior once per round. DiffEM teachers
use midpoint integration; the flow-map EM teachers use RK4. Each map regresses
between two points on a single teacher trajectory. Conditional map sampling uses
one call by default; teacher integration uses 32 steps.

<!-- 
The two DiffEM variants share their entire conditional-training implementation
and teacher random-key stream. Map fitting has a separate stream. For a sampler
ablation, `train_generative_model` also accepts `posterior_sampler="flow_map"` and
`prior_sampler="ode"` for either DiffEM method. Setting both to `"ode"` exactly
recovers the flow-matching baseline in the regression test.

**EMA** means exponential moving average: a smoothed copy of the trainable
parameters. After each optimizer update, the average moves a fraction
`1 - ema_decay` toward the current parameters. Validation and sampling use the
averaged model. Checkpoint restoration keeps the trainable and averaged
parameters from the same training step.

All methods use supplied Gaussian observation noise, EMA, a 90/10 inner split,
fixed validation randomness, and best-checkpoint restoration. Inner checkpoint
eligibility starts halfway through each fit. Outer selection uses only noisy
validation data: the fitted prior for flow-map EM, the reconstruction pool for
DiffEM. Clean reference samples enter only evaluation and the grey KDE background.

These are research adaptations. DiffEM here uses **flow matching**, whereas the
paper uses diffusion. Flow-map EM changes the posterior coordinates, per-round
prior fitting, and computational budget as well as the sampler; the overlay does
not isolate a causal benefit of flow maps. Its score features condition a learned
residual transport; it does not implement the talk's test-time reward-gradient
guidance equation. No exact-EM convergence guarantee is claimed. -->


### Installation

[Install uv](https://docs.astral.sh/uv/getting-started/installation/) if needed.
The project requires Python 3.11 or newer. From the project root (the directory
containing `pyproject.toml`), run

```sh
uv sync --extra notebooks
uv run --extra notebooks jupyter lab notebooks/
```

For the image experiment, open [mnist_flow_map_em.ipynb](notebooks/mnist_flow_map_em.ipynb).
It uses fixed noisy MNIST images, a convolutional residual posterior, and an
unconditional flow map refitted each EM round. The notebook contains the image
model and EM loop and reuses the shared fitting code. Set `quick_run=True` for a
small pipeline check; the full settings are intended for a GPU.

### Code setup 

```text
flowem/
  config.py       # shared data, training, stopping, and sampling settings
  data.py         # fixed noisy datasets; separate clean evaluation samples
  models.py       # velocity/map networks, losses, ODE and map samplers
  train.py        # compiled optimizer updates, EMA, validation, early stopping
  timing.py       # optional synchronized timing of EM rounds
  experiments/
    __init__.py              # method dispatch and unconditional sampling
    flow_map_em.py           # residual posterior and per-round prior fitting
    diffem_flow_matching.py  # DiffEM entry point: ODE samplers
    diffem_flow_map.py       # DiffEM entry point: distilled map samplers
    diffem.py                # shared DiffEM reconstruction/retraining loop
    shared.py                # data splits, teacher paths, noisy validation
  metrics.py      # noisy validation likelihood and clean evaluation distance
  utils.py        # shared datasets, training, and sample-saving helpers
  runner.py       # command-line entry point
notebooks/
  flow_map_em.ipynb
  mnist_flow_map_em.ipynb   # image model, fixed noisy MNIST, and Flow Map EM loop
  diffem_flow_matching.ipynb
  diffem_flow_map.ipynb
  comparison.ipynb
  em_step_benchmark.ipynb
run.py
tests/
```

<!-- ```python
import jax.random as jr
from flowem import (
    ExperimentConfig,
    create_noisy_datasets,
    train_generative_model,
    sample_clean_distribution,
)

configuration = ExperimentConfig(dataset="moons").for_quick_demo()
training_observations, validation_observations = create_noisy_datasets(configuration)
training_result = train_generative_model(
    "flow_map_em", training_observations, validation_observations, configuration
)
random_key = jr.key(42)
generated_samples = sample_clean_distribution(
    training_result, random_key, sample_count=2000, sampling_steps=1
)
``` -->

### Citations

```bibtex
@misc{hosseintabar2025diffem,
    title         = {{DiffEM}: Learning from Corrupted Data with Diffusion Models via Expectation Maximization},
    author        = {Danial Hosseintabar and Fan Chen and Giannis Daras and Antonio Torralba and Constantinos Daskalakis},
    year          = {2025},
    eprint        = {2510.12691},
    archivePrefix = {arXiv},
    primaryClass  = {cs.LG},
    url           = {https://arxiv.org/abs/2510.12691},
}
```

```bibtex
@misc{lipman2023flowmatchinggenerativemodeling,
    title         = {Flow Matching for Generative Modeling},
    author        = {Yaron Lipman and Ricky T. Q. Chen and Heli Ben-Hamu and Maximilian Nickel and Matt Le},
    year          = {2023},
    eprint        = {2210.02747},
    archivePrefix = {arXiv},
    primaryClass  = {cs.LG},
    url           = {https://arxiv.org/abs/2210.02747},
}
```

```bibtex
@misc{boffi2025buildconsistencymodellearning,
    title         = {How to build a consistency model: Learning flow maps via self-distillation},
    author        = {Nicholas M. Boffi and Michael S. Albergo and Eric Vanden-Eijnden},
    year          = {2025},
    eprint        = {2505.18825},
    archivePrefix = {arXiv},
    primaryClass  = {cs.LG},
    url           = {https://arxiv.org/abs/2505.18825},
}
```
