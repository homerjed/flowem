"""One configuration shared by the three 2D experiments."""
from dataclasses import dataclass, replace


@dataclass(frozen=True)
class ExperimentConfig:
    """Dataset sizes, fit budgets, and sampling settings for all three methods.

    Each update-budget tuple is ``(velocity teacher updates, flow map updates)``.
    Field names are also the keys written to experiment metadata.
    """

    dataset: str = "spiral"
    seed: int = 1
    training_samples: int = 100_000
    validation_samples: int = 10_000
    simulation_samples: int = 100_000
    evaluation_samples: int = 10_000
    intrinsic_noise: float = 0.04
    observation_noise: float = 0.10
    circle_factor: float = 0.5
    batch_size: int = 512
    learning_rate: float = 0.001
    ema_decay: float = 0.995
    validation_interval: int = 250
    validation_batch_size: int = 2048
    training_patience: int = 6
    improvement_tolerance: float = 0.001
    maximum_em_rounds: int = 100
    minimum_em_rounds: int = 5
    em_patience: int = 10
    trajectory_count: int = 4096
    integration_steps: int = 32
    posterior_sampling_steps: int = 1
    prior_sampling_steps: int = 1
    evaluation_sampling_steps: int = 32
    validation_draws: int = 16_384
    initial_prior_updates: tuple[int, int] = (12_000, 4_000)
    round_prior_updates: tuple[int, int] = (4_000, 2_000)
    initial_posterior_updates: tuple[int, int] = (40_000, 8_000)
    round_posterior_updates: tuple[int, int] = (4_000, 2_000)

    def for_quick_demo(self):
        """Return smaller budgets for trying the pipeline, not comparing quality."""
        return replace(
            self,
            training_samples=4096,
            validation_samples=512,
            simulation_samples=4096,
            evaluation_samples=2000,
            batch_size=128,
            validation_batch_size=256,
            validation_interval=100,
            trajectory_count=512,
            validation_draws=512,
            integration_steps=16,
            maximum_em_rounds=3,
            minimum_em_rounds=2,
            initial_prior_updates=(1000, 500),
            round_prior_updates=(500, 300),
            initial_posterior_updates=(1500, 750),
            round_posterior_updates=(500, 300),
        )
