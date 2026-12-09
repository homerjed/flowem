"""Helpers shared by flow-map EM and both empirical-pool DiffEM variants.

These functions split fitting datasets, generate frozen teacher trajectories,
and score candidate clean samples against held-out noisy observations.
The method-specific modules own the training loops and checkpoint choices.
"""

import jax
import jax.random as jr
import numpy as np

from ..metrics import noisy_data_negative_log_likelihood
from ..models import integrate_teacher_trajectories


def _split_training_validation_indices(sample_count, random_key):
    """Shuffle sample indices and split them into training and validation sets.

    Args:
        sample_count: Number of available samples; must be at least two.
        random_key: JAX key controlling the permutation.

    Returns:
        Two disjoint index arrays. Training gets floor(0.9 * sample_count)
        entries, and validation gets the remainder. No samples are discarded.
    """
    if sample_count < 2:
        raise ValueError("A fit needs at least two samples for its training/validation split.")
    # This split controls early stopping within a single network fit. The separate
    # held-out real observations are reserved for selecting an outer EM round.
    shuffled_indices = jr.permutation(random_key, sample_count)
    training_sample_count = int(0.9 * sample_count)
    return shuffled_indices[:training_sample_count], shuffled_indices[training_sample_count:]


def _create_distillation_dataset(teacher, observations, random_key, config, solver):
    """Generate frozen teacher trajectories paired with their conditioning data.

    Args:
        teacher: Velocity network to integrate; callers pass its EMA version.
        observations: Available (sample_count, 2) conditioning values. Use
            zeros for an unconditional teacher. Rows are drawn with replacement.
        random_key: JAX key for selecting observations and drawing Gaussian seeds.
        config: Supplies trajectory_count and integration_steps.
        solver: Teacher integrator, either "midpoint" or "rk4".

    Returns:
        A (trajectories, selected_observations) pair with shapes
        (trajectory_count, integration_steps + 1, 2) and (trajectory_count, 2).
        Each trajectory includes its Gaussian start and generated endpoint;
        gradients through these target trajectories are stopped.
    """
    selection_key, gaussian_key = jr.split(random_key)
    observation_indices = jr.randint(selection_key, (config.trajectory_count,), 0, len(observations))
    selected_observations = observations[observation_indices]
    # For a posterior, each observation stays fixed along its whole trajectory.
    # For a prior, observations are zero placeholders that the teacher ignores.
    # Teacher coordinates can be clean positions or standardized residuals.
    gaussian_points = jr.normal(gaussian_key, selected_observations.shape)
    trajectories = integrate_teacher_trajectories(
        teacher, gaussian_points, selected_observations,
        integration_steps=config.integration_steps, solver=solver,
    )
    # The map learns from these frozen paths; its gradients must not update the
    # teacher or propagate back through the ODE integration.
    return jax.lax.stop_gradient(trajectories), selected_observations


def _evaluate_samples_on_noisy_validation(samples, validation_observations, config):
    """Measure how well candidate clean samples explain held-out noisy data.

    Args:
        samples: (sample_count, 2) draws representing a candidate clean prior.
        validation_observations: Fixed (validation_sample_count, 2) noisy data.
        config: Supplies the Gaussian observation-noise standard deviation.

    Returns:
        Mean negative log likelihood under an equal-weight Gaussian mixture
        centered on the clean samples, with covariance sigma**2 * identity.
        Lower is better. The observation noise is integrated analytically;
        no fresh corruption is drawn for this score.

    Raises:
        FloatingPointError: Candidate samples or the resulting score are nonfinite.
    """
    if not np.isfinite(np.asarray(samples)).all():
        raise FloatingPointError("The candidate distribution contains non-finite samples.")
    # Treat samples as an empirical prior: p(y) is the average of N(y; x, sigma^2 I).
    # Score real noisy observations using the known noise scale. No clean ground
    # truth is used to choose the best EM round.
    validation_loss = noisy_data_negative_log_likelihood(samples, validation_observations, config.observation_noise)
    if not np.isfinite(validation_loss):
        raise FloatingPointError("The noisy validation NLL is non-finite.")
    return float(validation_loss)
