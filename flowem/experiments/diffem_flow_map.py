"""DiffEM with flow matching and distilled flow-map sampling.

Both posterior reconstruction and final prior sampling use distilled flow
maps. The conditional targets, empirical-pool updates, and final prior fit
follow the same DiffEM algorithm as the ODE variant.

The shared EM loop is in diffem.py. This entry point sets this method's
sampler defaults; explicit overrides support controlled comparisons.
"""

from .diffem import _train_diffem


def _train_diffem_flow_map(training_observations, validation_observations, config,
                         verbose=True, *, posterior_sampler="flow_map", prior_sampler="flow_map",
                         record_step_times=False):
    """Run this DiffEM variant using its default posterior and prior samplers.

    Args:
        training_observations: Fixed noisy training array of shape (sample_count, 2).
        validation_observations: Fixed held-out noisy observations for pool selection.
        config: Shared training, noise, sampling, and early-stopping settings.
        verbose: Whether to print progress after each completed EM round.
        posterior_sampler: Reconstruction sampler; defaults to "flow_map".
        prior_sampler: Final generator type; defaults to "flow_map".
        record_step_times: Record synchronized E+M durations, including distillation
            but excluding initialization, final prior fitting, outer validation, and logging.

    Returns:
        The result dictionary described by train_generative_model. The selected
        empirical pool is used to fit the unconditional prior once after EM.
        Input validation and method dispatch are handled by that public function.
    """
    # By default, the shared loop distils each conditional teacher for the E-step,
    # then distils the final unconditional teacher to provide a prior map too.
    return _train_diffem(
        training_observations,
        validation_observations,
        config,
        verbose,
        posterior_sampler,
        prior_sampler,
        record_step_times=record_step_times,
    )
