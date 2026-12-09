"""DiffEM with flow matching and ODE sampling.

Both posterior reconstruction and final prior sampling use the learned
velocity fields, integrated with midpoint steps. No flow map is trained by
default.

The shared EM loop is in diffem.py. This entry point sets this method's
sampler defaults; explicit overrides support controlled comparisons.
"""

from .diffem import _train_diffem


def _train_diffem_flow_matching(training_observations, validation_observations, config,
                         verbose=True, *, posterior_sampler="ode", prior_sampler="ode",
                         record_step_times=False):
    """Run this DiffEM variant using its default posterior and prior samplers.

    Args:
        training_observations: Fixed noisy training array of shape (sample_count, 2).
        validation_observations: Fixed held-out noisy observations for pool selection.
        config: Shared training, noise, sampling, and early-stopping settings.
        verbose: Whether to print progress after each completed EM round.
        posterior_sampler: Reconstruction sampler; defaults to "ode".
        prior_sampler: Final generator type; defaults to "ode".
        record_step_times: Record synchronized E+M durations, excluding initialization,
            final prior fitting, outer validation, and logging.

    Returns:
        The result dictionary described by train_generative_model. The selected
        empirical pool is used to fit the unconditional prior once after EM.
        Input validation and method dispatch are handled by that public function.
    """
    # By default, the shared loop uses ODE sampling for both E-step reconstructions
    # and final prior samples, so it only needs to fit velocity networks.
    return _train_diffem(
        training_observations,
        validation_observations,
        config,
        verbose,
        posterior_sampler,
        prior_sampler,
        record_step_times=record_step_times,
    )
