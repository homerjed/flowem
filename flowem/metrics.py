"""Select models using noisy data, then evaluate them using a clean reference."""

import jax.numpy as jnp
import numpy as np
from scipy.special import logsumexp
from scipy.stats import norm, qmc


def make_validation_gaussian_points(sample_count, random_seed):
    """Make fixed Gaussian points from a scrambled Sobol sequence."""
    if sample_count < 1:
        raise ValueError("sample_count must be positive")
    sequence = qmc.Sobol(2, scramble=True, seed=random_seed)
    sequence_power = int(np.ceil(np.log2(sample_count)))
    uniform_points = sequence.random_base2(sequence_power)[:sample_count]
    uniform_points = np.clip(uniform_points, 1e-7, 1 - 1e-7)
    gaussian_points = norm.ppf(uniform_points)
    return jnp.asarray(gaussian_points, dtype=jnp.float32)


def noisy_data_negative_log_likelihood(clean_samples, validation_observations, observation_noise_std):
    """Score the noisy density obtained by adding Gaussian noise to clean samples."""
    clean_samples = np.asarray(clean_samples)
    validation_observations = np.asarray(validation_observations)
    if observation_noise_std <= 0 or len(clean_samples) == 0 or len(validation_observations) == 0:
        raise ValueError("positive noise and nonempty sample sets are required")

    total_negative_log_likelihood = 0.0
    for batch_start in range(0, len(validation_observations), 256):
        observation_batch = validation_observations[batch_start:batch_start + 256]
        squared_distances = np.sum(
            (observation_batch[:, None] - clean_samples[None]) ** 2, axis=-1
        )
        gaussian_exponents = -squared_distances / (2 * observation_noise_std**2)
        log_density = (logsumexp(gaussian_exponents, axis=1) - np.log(len(clean_samples)) - np.log(2 * np.pi * observation_noise_std**2))
        total_negative_log_likelihood -= float(np.sum(log_density))
    return total_negative_log_likelihood / len(validation_observations)


def sliced_wasserstein_distance(samples, reference, random_seed=0, projection_count=128):
    """Compare equal-sized point clouds by averaging projected Wasserstein-1 distances."""
    samples = np.asarray(samples)
    reference = np.asarray(reference)
    if samples.shape != reference.shape or samples.ndim != 2 or samples.shape[1] != 2:
        raise ValueError("samples and reference must have the same (N, 2) shape")

    random_generator = np.random.default_rng(random_seed)
    projection_directions = random_generator.normal(size=(2, projection_count))
    projection_directions /= np.linalg.norm(projection_directions, axis=0)
    sorted_sample_projections = np.sort(samples @ projection_directions, axis=0)
    sorted_reference_projections = np.sort(reference @ projection_directions, axis=0)
    projection_distances = np.abs(sorted_sample_projections - sorted_reference_projections)
    return float(np.mean(projection_distances))
