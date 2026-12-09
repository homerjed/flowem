"""Flow-map EM: residual posterior sampling and a prior refitted every round.

Start with _train_flow_map_em below to follow the algorithm. Its model setup,
paired-data fitting, and prior validation helpers follow the training loop.
The DiffEM methods live in separate modules and use an empirical sample pool.
"""

from typing import NamedTuple

import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np

from ..models import (
    FlowNetwork,
    flow_map_distillation_loss,
    flow_matching_loss_on_paired_data,
    sample_with_flow_map,
)
from ..metrics import make_validation_gaussian_points
from ..train import ModelWeights, fit_network_with_early_stopping
from ..timing import EMStepTimer
from .shared import (
    _create_distillation_dataset,
    _evaluate_samples_on_noisy_validation,
    _split_training_validation_indices,
)


def _train_flow_map_em(training_observations, validation_observations, config, verbose,
                       *, record_step_times=False):
    """Fit a residual posterior and an unconditional prior over repeated EM rounds.

    Initialize the prior from the noisy training observations. Each round draws
    one synthetic clean/noisy dataset from that prior and fits a posterior to
    residual targets -noise = (clean - observed) / sigma. The E-step reconstructs
    the fixed real observations with fresh Gaussian seeds; the M-step refits the
    unconditional prior to those reconstructions. Both the prior and posterior
    are sampled using their distilled maps.

    Args:
        training_observations: Fixed (training_sample_count, 2) noisy inputs.
        validation_observations: Fixed noisy inputs used only for outer selection.
        config: Shared data, fit, sampling, and stopping settings.
        verbose: Whether to print the validation score after each completed round.
        record_step_times: Record synchronized wall time for each complete E+M
            step, including simulation, inner fit validation, and distillation.
            Initialization, outer validation, and logging are outside the timer.

    Returns:
        The result dictionary described by train_generative_model, restoring
        the prior with the lowest noisy validation loss. selected_pool is None.
        Patience counts significant improvements separately from best-checkpoint
        selection; a nonfinite fit/score inside the loop also restores the best prior.
        em_step_seconds is empty unless timing is enabled. Timings include any
        compilation; callers should discard warm-up rounds when benchmarking.
    """
    # There are two distributions to learn: an unconditional prior over x,
    # and a posterior over residuals r = (x - y) / sigma conditioned on y.
    # Each has a velocity teacher plus a map distilled from that teacher.
    update_counts = dict(teacher_updates=0, map_updates=0)
    step_timer = EMStepTimer(enabled=record_step_times)
    random_key, prior_key, posterior_key, fit_key = jr.split(jr.key(config.seed), 4)
    prior_models = _initialize_teacher_and_flow_map(prior_key, config)
    posterior_models = _initialize_teacher_and_flow_map(posterior_key, config, condition_on_observation=True)

    # Bootstrap the prior from noisy observations because clean targets are unknown.
    # Zero conditions are ignored by this unconditional model. The posterior's
    # first fit happens inside round 1, once the prior can supply synthetic pairs.
    prior_models = _fit_teacher_and_flow_map(
        prior_models, training_observations, jnp.zeros_like(training_observations),
        fit_key, config.initial_prior_updates, config, update_counts,
    )
    # Reuse these base draws in every outer validation check so changes in the
    # score reflect changes in the prior rather than newly drawn Gaussian points.
    validation_gaussians = make_validation_gaussian_points(config.validation_draws, config.seed + 200)
    initial_loss = _evaluate_prior_on_noisy_validation(
        prior_models, validation_observations, validation_gaussians, config,
    )
    if not np.isfinite(initial_loss):
        raise FloatingPointError("The initial noisy validation NLL is non-finite.")
    validation_history = [initial_loss]
    best_loss = patience_reference_loss = initial_loss
    # Round 0 is a valid fallback if later rounds worsen the noisy-data score.
    best_prior_models = prior_models
    best_round = rounds_without_improvement = attempted_rounds = 0
    stopping_reason, failure_message = "maximum_rounds", None
    if verbose:
        print(f"flow_map_em round 0: noisy prior NLL = {best_loss:.4f}", flush=True)

    # One outer round: simulate pairs -> fit posterior -> reconstruct real data
    # -> refit prior -> validate. Inner optimizer loops live in train.py.
    for em_round in range(1, config.maximum_em_rounds + 1):
        attempted_rounds = em_round
        step_timer.start(prior_models, posterior_models, training_observations, random_key)
        (random_key, prior_key, noise_key, posterior_fit_key,
         posterior_draw_key, prior_fit_key) = jr.split(random_key, 6)
        try:
            # Draw x from the current EMA prior, then simulate y = x + sigma * noise.
            # Only these synthetic pairs are refreshed; the real observations stay fixed.
            gaussian_points = jr.normal(prior_key, (config.simulation_samples, 2))
            simulated_clean_samples = sample_with_flow_map(
                prior_models.flow_map_weights.averaged_model, gaussian_points, jnp.zeros_like(gaussian_points),
                sampling_steps=config.prior_sampling_steps,
            )
            simulated_noise = jr.normal(noise_key, simulated_clean_samples.shape)
            simulated_observations = simulated_clean_samples + config.observation_noise * simulated_noise
            # The first posterior fit starts from random weights; later fits
            # continue from the previous round and use the round update budget.
            posterior_update_budgets = (
                config.initial_posterior_updates if em_round == 1 else config.round_posterior_updates
            )
            # Here r = (x - y) / sigma = -noise, which explains the minus sign.
            # The synthetic target/condition pairs stay fixed during this fit.
            posterior_models = _fit_teacher_and_flow_map(
                posterior_models, -simulated_noise, simulated_observations,
                posterior_fit_key, posterior_update_budgets, config, update_counts,
            )

            # E-step: draw one residual per real observation using fresh base Gaussians.
            # These Gaussians seed the sampler; they do not re-corrupt the real dataset.
            residual_samples = sample_with_flow_map(
                posterior_models.flow_map_weights.averaged_model,
                jr.normal(posterior_draw_key, training_observations.shape), training_observations,
                sampling_steps=config.posterior_sampling_steps,
            )
            # Convert from residual coordinates back to candidate clean points x.
            posterior_samples = training_observations + config.observation_noise * residual_samples

            # M-step: treat the reconstructed points as fixed targets for the prior.
            # stop_gradient prevents differentiation through their E-step generation.
            prior_models = _fit_teacher_and_flow_map(
                prior_models, jax.lax.stop_gradient(posterior_samples), jnp.zeros_like(posterior_samples),
                prior_fit_key, config.round_prior_updates, config, update_counts,
            )
            step_timer.stop(prior_models, posterior_models, posterior_samples, random_key)
            # Outer selection scores the new prior against held-out noisy y.
            # This differs from the inner flow-matching/distillation validation losses.
            validation_loss = _evaluate_prior_on_noisy_validation(
                prior_models, validation_observations, validation_gaussians, config,
            )
            if not np.isfinite(validation_loss):
                raise FloatingPointError("The noisy validation NLL is non-finite.")
        except FloatingPointError as error:
            # Discard this failed round; the return below uses the best saved prior.
            stopping_reason, failure_message = "nonfinite", str(error)
            break

        # Keep every numerical best, even an improvement smaller than the tolerance.
        validation_history.append(validation_loss)
        if validation_loss < best_loss:
            best_loss, best_prior_models, best_round = validation_loss, prior_models, em_round
        # Patience has a separate reference: several small improvements can add up
        # to a meaningful one. Count stalled rounds only after the minimum round count.
        if validation_loss < patience_reference_loss - config.improvement_tolerance:
            patience_reference_loss, rounds_without_improvement = validation_loss, 0
        elif em_round >= config.minimum_em_rounds:
            rounds_without_improvement += 1
        if verbose:
            print(
                f"flow_map_em round {em_round}: noisy prior NLL = {validation_loss:.4f}; best = {best_round}",
                flush=True,
            )
        if em_round >= config.minimum_em_rounds and rounds_without_improvement >= config.em_patience:
            stopping_reason = "patience"
            break

    # Every round fitted an unconditional generator, so no extra final fit is needed.
    # Fresh Gaussian draws through this selected EMA map generate x without any y.
    return dict(
        prior=best_prior_models.flow_map_weights.averaged_model,
        prior_teacher=best_prior_models.teacher_weights.averaged_model,
        sampler="flow_map",
        posterior_sampler="flow_map",
        prior_weights=best_prior_models.teacher_weights,
        prior_map_weights=best_prior_models.flow_map_weights,
        selected_pool=None,
        validation_history=validation_history,
        best_round=best_round,
        **update_counts,
        stopping_reason=stopping_reason,
        failure_message=failure_message,
        attempted_rounds=attempted_rounds,
        em_step_seconds=step_timer.seconds,
    )



class TeacherAndFlowMap(NamedTuple):
    """Keep a velocity teacher and its distilled interval map together.

    Attributes:
        teacher_weights: Online and exponential-moving-average (EMA) versions
            of the velocity network used to produce teacher trajectories.
        flow_map_weights: Online and EMA versions of the network that learns
            to jump between points on those trajectories.
    """

    teacher_weights: ModelWeights
    flow_map_weights: ModelWeights



def _initialize_teacher_and_flow_map(random_key, config, condition_on_observation=False):
    """Initialize the two networks used by flow-map EM, including their EMA copies.

    Args:
        random_key: JAX key split between the teacher and map initializations.
        config: Experiment settings, including the observation noise scale.
        condition_on_observation: If True, build a posterior in standardized
            residual coordinates (x - y) / sigma. Otherwise, build a prior
            that generates clean positions without conditioning on y.

    Returns:
        A TeacherAndFlowMap with identical online/EMA copies of each network.
        The teacher and flow map have independently initialized parameters.
    """
    teacher_key, flow_map_key = jr.split(random_key)
    teacher = FlowNetwork(
        teacher_key,
        condition_on_observation=condition_on_observation,
        use_residual_coordinates=condition_on_observation,
        observation_noise=config.observation_noise,
    )
    flow_map = FlowNetwork(
        flow_map_key,
        condition_on_observation=condition_on_observation,
        predict_endpoint=True,
        use_residual_coordinates=condition_on_observation,
        observation_noise=config.observation_noise,
    )
    # Online and EMA weights start equal. Inner fits update the online network
    # and its moving average together; sampling always uses the averaged network.
    return TeacherAndFlowMap(ModelWeights(teacher, teacher), ModelWeights(flow_map, flow_map))



def _fit_teacher_and_flow_map(models, targets, observations, random_key, update_budgets, config, update_counts):
    """Fit a flow-map EM teacher to fixed pairs, then distil its RK4 trajectories.

    Args:
        models: TeacherAndFlowMap containing the current online/EMA networks.
        targets: (sample_count, 2) clean positions for a prior, or standardized
            residuals (x - y) / sigma for a conditional posterior.
        observations: Matching noisy observations for the posterior, or zeros
            for a prior. These pairs stay fixed throughout the teacher fit.
        random_key: JAX key for data splitting, fitting, and teacher trajectories.
        update_budgets: Pair of maximum teacher and flow-map update counts.
        config: Trajectory, optimizer, EMA, and early-stopping settings.
        update_counts: Dictionary incremented in place after each successful
            stage, under "teacher_updates" and "map_updates".

    Returns:
        Updated TeacherAndFlowMap with the best eligible online/EMA pair from
        each fit. Distillation targets come from the restored EMA teacher.
    """
    split_key, teacher_key, training_path_key, validation_path_key, flow_map_key = jr.split(random_key, 5)
    # This inner split controls one network fit. It is separate from the held-out
    # real observations used to select an outer EM round.
    training_indices, validation_indices = _split_training_validation_indices(len(targets), split_key)
    training_observations = observations[training_indices]
    validation_observations = observations[validation_indices]
    training_data = targets[training_indices], training_observations
    validation_data = targets[validation_indices], validation_observations
    teacher_update_budget, flow_map_update_budget = update_budgets

    # First fit the velocity teacher. Reuse its current online/EMA weights, but
    # reset Adam for this fit. train.py performs updates, EMA, and inner stopping.
    teacher_weights, completed_updates = fit_network_with_early_stopping(
        models.teacher_weights, training_data, validation_data, teacher_key,
        flow_matching_loss_on_paired_data, teacher_update_budget, config,
    )
    update_counts["teacher_updates"] += completed_updates

    # Freeze the selected EMA teacher and integrate it with RK4 to create targets.
    # Independent Gaussian draws produce separate training and validation paths.
    training_trajectories = _create_distillation_dataset(
        teacher_weights.averaged_model, training_observations, training_path_key, config, "rk4",
    )
    validation_trajectories = _create_distillation_dataset(
        teacher_weights.averaged_model, validation_observations, validation_path_key, config, "rk4",
    )
    # Then fit the map to jump between times on those paths, with its own stopping.
    # Its regression targets are pairs of points on each frozen teacher path.
    flow_map_weights, completed_updates = fit_network_with_early_stopping(
        models.flow_map_weights, training_trajectories, validation_trajectories,
        flow_map_key, flow_map_distillation_loss, flow_map_update_budget, config,
    )
    update_counts["map_updates"] += completed_updates
    return TeacherAndFlowMap(teacher_weights, flow_map_weights)



def _evaluate_prior_on_noisy_validation(models, validation_observations, gaussian_points, config):
    """Score a flow-map EM prior using fixed Gaussian seeds and noisy validation data.

    Args:
        models: TeacherAndFlowMap whose EMA flow map represents the clean prior.
        validation_observations: Fixed held-out noisy observations.
        gaussian_points: Fixed (draw_count, 2) base samples reused across rounds.
        config: Supplies prior_sampling_steps and the observation-noise scale.

    Returns:
        Mean noisy-data negative log likelihood of the generated prior samples.
        Generation is unconditional; the likelihood accounts for observation noise.
    """
    # Generate candidate clean x unconditionally. The scoring helper convolves
    # this sample distribution with the known noise model to evaluate held-out y.
    samples = sample_with_flow_map(
        models.flow_map_weights.averaged_model, gaussian_points, jnp.zeros_like(gaussian_points),
        sampling_steps=config.prior_sampling_steps,
    )
    return _evaluate_samples_on_noisy_validation(samples, validation_observations, config)

