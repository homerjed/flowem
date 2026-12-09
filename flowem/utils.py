"""Shared helpers for fixed datasets, training demos, and saving samples."""

from dataclasses import asdict
import json
from pathlib import Path

import jax.random as jr
import numpy as np

from .data import create_noisy_datasets, sample_clean_data
from .experiments import train_generative_model, sample_clean_distribution


def train_and_save_experiment(method_name, configuration, output_directory, quick=False, verbose=True):
    """Train on fixed noisy data and save generated samples and validation losses."""
    output_directory = Path(output_directory)
    dataset = load_or_create_dataset(configuration, output_directory, quick)
    training_result = train_generative_model(
        method_name,
        dataset["training_observations"],
        dataset["validation_observations"],
        configuration,
        verbose=verbose,
    )
    generated_samples = np.asarray(sample_clean_distribution(
        training_result,
        jr.key(configuration.seed + 300),
        configuration.evaluation_samples,
        configuration.evaluation_sampling_steps,
    ))
    if not np.isfinite(generated_samples).all():
        raise FloatingPointError("The final sampler produced non-finite samples.")

    sample_path = output_directory / f"{method_name}.npz"
    np.savez_compressed(
        sample_path,
        samples=generated_samples,
        validation_history=np.asarray(training_result["validation_history"]),
    )
    if verbose:
        print(f"Saved samples: {sample_path}")
    return training_result


def load_or_create_dataset(configuration, output_directory, quick=False):
    """Share one fixed dataset across methods, rejecting incompatible settings."""
    output_directory = Path(output_directory)
    output_directory.mkdir(parents=True, exist_ok=True)
    dataset_path = output_directory / "data.npz"
    settings_path = output_directory / "data.json"
    # Normalize tuples to lists so settings compare equal after saving as JSON.
    settings = json.loads(json.dumps({"config": asdict(configuration), "quick": quick}))

    if settings_path.exists():
        saved_settings = json.loads(settings_path.read_text())
        if any(saved_settings[name] != value for name, value in settings.items()):
            raise ValueError("Output directory contains a different experiment; choose a new directory.")
        with np.load(dataset_path) as saved_dataset:
            return dict(saved_dataset)

    training_observations, validation_observations = create_noisy_datasets(configuration)
    dataset = {
        "training_observations": np.asarray(training_observations),
        "validation_observations": np.asarray(validation_observations),
        # Independent clean samples are for plotting only.
        "reference": sample_clean_data(
            configuration.evaluation_samples, configuration.seed + 400, configuration
        ),
    }
    np.savez_compressed(dataset_path, **dataset)
    settings_path.write_text(json.dumps(settings, indent=2) + "\n")
    return dataset
