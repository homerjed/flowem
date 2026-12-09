"""Create fixed noisy datasets and separate clean reference samples."""

import jax.numpy as jnp
import numpy as np
from sklearn.datasets import make_circles, make_moons, make_swiss_roll


def sample_clean_data(sample_count, random_seed, configuration):
    """Draw two-dimensional points; clean references are for evaluation only."""
    if configuration.dataset == "moons":
        clean_points, _ = make_moons(
            sample_count,
            noise=configuration.intrinsic_noise,
            random_state=random_seed,
        )
    elif configuration.dataset == "circles":
        clean_points, _ = make_circles(
            sample_count,
            noise=configuration.intrinsic_noise,
            factor=configuration.circle_factor,
            random_state=random_seed,
        )
    elif configuration.dataset == "spiral":
        clean_points, _ = make_swiss_roll(
            sample_count,
            noise=configuration.intrinsic_noise,
            random_state=random_seed,
        )
        clean_points = clean_points[:, [0, 2]]

        # Fixed population moments of (t*cos(t), t*sin(t)), with t uniform on
        # [1.5*pi, 4.5*pi]. Every dataset uses the same normalization.
        population_mean = 1 + 1 / (3 * np.pi)
        population_standard_deviation = np.sqrt(39 * np.pi**2 / 8 - population_mean**2)
        clean_points = (clean_points - population_mean) / population_standard_deviation
    else:
        raise ValueError("dataset must be 'moons', 'circles', or 'spiral'")
    return np.asarray(clean_points, dtype=np.float32)


def create_noisy_datasets(configuration):
    """Generate the training and validation observations once, using fixed seeds."""

    def sample_noisy_observations(sample_count, random_seed):
        clean_points = sample_clean_data(sample_count, random_seed, configuration)
        random_generator = np.random.default_rng(random_seed + 1000)
        standard_normal_noise = random_generator.normal(size=clean_points.shape)
        observations = clean_points + configuration.observation_noise * standard_normal_noise
        return jnp.asarray(observations, dtype=jnp.float32)

    training_observations = sample_noisy_observations(
        configuration.training_samples, configuration.seed
    )
    validation_observations = sample_noisy_observations(
        configuration.validation_samples, configuration.seed + 100
    )
    return training_observations, validation_observations
