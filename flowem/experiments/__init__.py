"""Choose a 2D experiment and sample its learned clean distribution.

Method-specific entry points:
    flow_map_em.py: Residual posterior and per-round unconditional prior fitting.
    diffem_flow_matching.py: DiffEM using midpoint ODE sampling.
    diffem_flow_map.py: DiffEM using distilled flow-map sampling.

The two DiffEM entry points share the empirical-pool EM loop in diffem.py.
Helpers used by both EM approaches live in shared.py. All methods learn from
fixed noisy observations with a supplied Gaussian observation-noise scale.
"""

import jax.numpy as jnp
import jax.random as jr
import numpy as np

from ..models import sample_with_flow_map, sample_with_velocity_field
from .flow_map_em import _train_flow_map_em
from .diffem_flow_matching import _train_diffem_flow_matching
from .diffem_flow_map import _train_diffem_flow_map


METHODS = ("flow_map_em", "diffem_flow_matching", "diffem_flow_map")


def train_generative_model(method, training_observations, validation_observations, config, verbose=True,
                           *, posterior_sampler=None, prior_sampler=None, record_step_times=False):
    """Learn an unconditional clean-data model from fixed noisy training arrays.

    Args:
        method: "flow_map_em", "diffem_flow_matching", or "diffem_flow_map".
        training_observations: Finite (training_sample_count, 2) noisy inputs,
            with at least two rows. These real observations are never refreshed.
        validation_observations: Finite (validation_sample_count, 2) held-out
            noisy inputs, with at least two rows. No clean reference is required.
        config: ExperimentConfig containing the random seed, supplied Gaussian
            observation-noise scale, fit budgets, sampling steps, and stopping rules.
        verbose: Whether to print outer-loop progress.
        posterior_sampler: Optional DiffEM override: "ode" or "flow_map".
            Defaults to ODE for flow-matching DiffEM and maps for flow-map DiffEM.
        prior_sampler: Independent DiffEM override with the same choices/defaults.
            Flow-map EM requires maps for both samplers.
        record_step_times: If True, synchronize JAX before and after each E+M
            step and record its wall time. This includes simulation/reconstruction,
            network fitting, inner validation, and distillation; it excludes
            initialization, final DiffEM prior fitting, outer validation, and logging.

    Returns:
        A dictionary containing:
            prior, prior_teacher: EMA networks for unconditional sampling and its
                velocity teacher. Pass the whole result to sample_clean_distribution.
            prior_weights, prior_map_weights: Online/EMA checkpoints for the
                velocity teacher and map, respectively. Map weights are None
                when no prior map is trained.
            sampler, posterior_sampler, method: The selected method and samplers.
            selected_pool: DiffEM's chosen (training_sample_count, 2) empirical
                pool, or None for flow-map EM. DiffEM also returns posterior_weights
                and posterior_map_weights; the latter is None for an ODE posterior.
            validation_history, best_round: Initial and completed-round noisy
                validation losses, and the selected round (zero means initialization).
            teacher_updates, map_updates: Optimizer updates in completed fits;
                unsuccessful fits can perform additional, unreported updates.
            stopping_reason, failure_message, attempted_rounds: Outer stopping
                status ("maximum_rounds", "patience", or "nonfinite"), an optional
                failure description, and the last attempted EM round.
            em_step_seconds: Recorded complete E+M step durations, or an empty
                list when timing is disabled. Warm-up/compilation is not removed
                automatically. A timing is retained if a completed step is followed
                by an outer validation failure; incomplete steps have no timing.

        Outer selection scores the fitted prior for flow-map EM and the empirical
        reconstruction pool for DiffEM. Clean evaluation data are never used.

    Raises:
        ValueError: The method, observation shapes/values, noise scale, or sampler
            choices are invalid.
        FloatingPointError: Initialization or final prior fitting has no finite
            checkpoint/score. Nonfinite failures inside EM instead return the best
            earlier checkpoint with stopping_reason set to "nonfinite".
    """
    if method not in METHODS:
        raise ValueError(f"method must be one of {METHODS}")
    # Both arrays contain real noisy observations. The selected algorithm keeps
    # them fixed while constructing its own changing training targets.
    training_observations = jnp.asarray(training_observations, dtype=jnp.float32)
    validation_observations = jnp.asarray(validation_observations, dtype=jnp.float32)
    for observations in (training_observations, validation_observations):
        if (observations.ndim != 2 or observations.shape[1] != 2 or len(observations) < 2
                or not np.isfinite(np.asarray(observations)).all()):
            raise ValueError("Observations must be finite arrays of shape (N, 2), with N >= 2.")
    if config.observation_noise <= 0:
        raise ValueError("observation_noise must be positive.")

    # Flow-map EM refits a model of p(x) every round; the two DiffEM variants
    # update posterior samples of the clean latents in their shared loop.
    if method == "flow_map_em":
        if posterior_sampler not in (None, "flow_map") or prior_sampler not in (None, "flow_map"):
            raise ValueError("flow_map_em uses learned maps for both samplers.")
        result = _train_flow_map_em(
            training_observations, validation_observations, config, verbose,
            record_step_times=record_step_times,
        )
    else:
        # These choices are independent: posterior sampling affects reconstruction
        # during EM; prior sampling chooses the final unconditional generator.
        default_sampler = "ode" if method == "diffem_flow_matching" else "flow_map"
        posterior_sampler = default_sampler if posterior_sampler is None else posterior_sampler
        prior_sampler = default_sampler if prior_sampler is None else prior_sampler
        if posterior_sampler not in ("ode", "flow_map") or prior_sampler not in ("ode", "flow_map"):
            raise ValueError("DiffEM samplers must be 'ode' or 'flow_map'.")
        if method == "diffem_flow_matching":
            train_method = _train_diffem_flow_matching
        else:
            train_method = _train_diffem_flow_map
        result = train_method(
            training_observations, validation_observations, config, verbose,
            posterior_sampler=posterior_sampler, prior_sampler=prior_sampler,
            record_step_times=record_step_times,
        )
    result["method"] = method
    return result



def sample_clean_distribution(result, random_key, sample_count=10_000, sampling_steps=32):
    """Draw unconditional samples from a fitted model of the clean distribution.

    Args:
        result: Dictionary returned by train_generative_model. Its "prior" and
            "sampler" entries specify the EMA generator and sampling method.
        random_key: JAX key for drawing the initial standard Gaussian points.
        sample_count: Number of two-dimensional samples to generate.
        sampling_steps: Positive integer number of map calls or midpoint ODE
            steps (default 32). Each midpoint step uses two velocity evaluations.
            This controls final generation independently of the EM sampling settings.

    Returns:
        A JAX array of shape (sample_count, 2), sampled without conditioning on
        any observed data. For a distilled map, sampling_steps=1 makes one jump.
    """
    # Generate new latent points from Gaussian seeds. No noisy observation is
    # needed after the unconditional prior has been learned.
    gaussian_points = jr.normal(random_key, (sample_count, 2))
    # Zeros fill the shared network interface; unconditional models ignore them.
    unused_observations = jnp.zeros_like(gaussian_points)
    if result["sampler"] == "flow_map":
        return sample_with_flow_map(result["prior"], gaussian_points, unused_observations, sampling_steps)
    return sample_with_velocity_field(
        result["prior"], gaussian_points, unused_observations, sampling_steps, solver="midpoint",
    )

