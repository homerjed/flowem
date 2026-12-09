"""Shared empirical-pool EM loop for DiffEM flow matching and DiffEM flow maps.

Both variants reconstruct fixed observations, re-corrupt the reconstruction pool
to update a conditional model, and fit an unconditional prior once at the end.
The diffem_flow_matching and diffem_flow_map modules select the default samplers;
this module keeps their common EM algorithm in one place. Read _train_diffem
first; its fitting and validation helpers follow below.
"""

import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np

from ..models import (
    FlowNetwork,
    flow_map_distillation_loss,
    flow_matching_loss_with_fresh_corruption,
    sample_with_flow_map,
    sample_with_velocity_field,
)
from ..train import ModelWeights, fit_network_with_early_stopping
from ..timing import EMStepTimer
from .shared import (
    _create_distillation_dataset,
    _evaluate_samples_on_noisy_validation,
    _split_training_validation_indices,
)


def _train_diffem(training_observations, validation_observations, config, verbose, posterior_sampler, prior_sampler,
                  *, record_step_times=False):
    """Update a DiffEM reconstruction pool, then fit its unconditional prior once.

    Initialize the conditional model from the noisy training pool. In each E-step,
    reconstruct the fixed real observations using the same Gaussian seeds across
    rounds. In each M-step, fit the conditional velocity to the new pool, adding
    fresh observation noise per training minibatch. Targets are clean positions,
    unlike the standardized residual targets used by flow-map EM.

    Each completed round's checkpoint pairs its E-step reconstruction pool with
    the conditional weights fitted in the subsequent M-step of that same round.

    Args:
        training_observations: Fixed (training_sample_count, 2) noisy inputs.
        validation_observations: Fixed noisy inputs used to select the best pool.
        config: Shared data, fit, sampling, and stopping settings.
        verbose: Whether to print the pool validation score each round.
        posterior_sampler: "ode" uses config.integration_steps midpoint steps;
            "flow_map" distils the conditional teacher and reconstructs using
            config.posterior_sampling_steps map calls.
        prior_sampler: "ode" returns the final unconditional velocity model;
            "flow_map" additionally distils it and returns the map.
        record_step_times: Record synchronized wall time for each complete E+M
            step, including reconstruction, inner fit validation, and distillation.
            Initialization, final unconditional fitting, outer validation, and
            logging are outside the timer.

    Returns:
        The dictionary described by train_generative_model, including the selected
        reconstruction pool and its conditional weights. The unconditional model
        is fitted once to that pool after outer stopping. Map training uses a
        separate random stream so choosing both ODE samplers recovers the baseline.
        em_step_seconds is empty unless timing is enabled. Timings include any
        compilation; callers should discard warm-up rounds when benchmarking.
    """
    update_counts = dict(teacher_updates=0, map_updates=0)
    step_timer = EMStepTimer(enabled=record_step_times)

    random_key, model_key, fit_key = jr.split(jr.key(config.seed), 3)

    conditional_model = FlowNetwork(
        model_key, condition_on_observation=True, observation_noise=config.observation_noise,
    )

    initial_teacher_updates, initial_map_updates = config.initial_posterior_updates
    round_teacher_updates, round_map_updates = config.round_posterior_updates

    # Bootstrap: treat the noisy pool as provisional latent targets, then corrupt
    # those targets again to learn a first conditional model. No true clean x is used.
    # Online weights receive gradients; their EMA copy is used for sampling.
    posterior_weights, completed_updates = _fit_velocity_field_on_pool(
        ModelWeights(conditional_model, conditional_model), training_observations,
        fit_key, initial_teacher_updates, config,
    )

    update_counts["teacher_updates"] += completed_updates

    # Distillation has its own random stream, leaving the baseline teacher's draws unchanged.
    distillation_key = jr.fold_in(jr.key(config.seed), 1_000_000)
    posterior_map_weights = None
    if posterior_sampler == "flow_map":
        # The map learns the fitted teacher's transport so the E-step can use jumps.
        posterior_flow_map = FlowNetwork(
            jr.fold_in(distillation_key, 0), condition_on_observation=True,
            predict_endpoint=True, observation_noise=config.observation_noise,
        )
        posterior_map_weights, completed_updates = _distill_teacher_into_flow_map(
            ModelWeights(posterior_flow_map, posterior_flow_map), posterior_weights.averaged_model,
            training_observations, jr.fold_in(distillation_key, 1), initial_map_updates, config,
        )
        update_counts["map_updates"] += completed_updates

    # Choose mixture components from the training reconstruction pool. These are
    # reused each round; validation_observations is a separate fixed noisy dataset.
    pool_indices = np.random.default_rng(config.seed + 200).choice(
        len(training_observations), size=min(config.validation_draws, len(training_observations)), replace=False,
    )

    # Round zero is a valid fallback if later reconstructions never improve.
    initial_loss = _evaluate_pool_on_noisy_validation(
        training_observations, validation_observations, config, pool_indices,
    )
    if not np.isfinite(initial_loss):
        raise FloatingPointError("The initial noisy validation NLL is non-finite.")
    validation_history = [initial_loss]
    best_loss = patience_reference_loss = initial_loss
    best_snapshot = posterior_weights, posterior_map_weights, training_observations
    best_round = rounds_without_improvement = attempted_rounds = 0
    stopping_reason, failure_message = "maximum_rounds", None

    # Reuse the same Gaussian seeds in every E-step, as in the DiffEM tutorials.
    # Changing the model changes reconstructions, while the real observations stay fixed.
    reconstruction_gaussians = jr.normal(jr.key(config.seed + 300), training_observations.shape)
    if verbose:
        print(f"DiffEM round 0: noisy pool NLL = {best_loss:.4f}", flush=True)

    for em_round in range(1, config.maximum_em_rounds + 1):
        attempted_rounds = em_round
        step_timer.start(
            posterior_weights, posterior_map_weights, training_observations,
            reconstruction_gaussians, random_key, distillation_key,
        )
        try:
            # E-step: sample clean reconstructions conditioned on the fixed real observations.
            # One candidate x per observed y forms the next empirical latent distribution.
            # Both sampling paths use EMA weights, rather than the last optimizer iterate.
            if posterior_sampler == "flow_map":
                reconstruction_pool = sample_with_flow_map(
                    posterior_map_weights.averaged_model, reconstruction_gaussians,
                    training_observations, config.posterior_sampling_steps,
                )
            else:
                reconstruction_pool = sample_with_velocity_field(
                    posterior_weights.averaged_model, reconstruction_gaussians,
                    training_observations, config.integration_steps, solver="midpoint",
                )
            # The next fit treats these draws as data; gradients do not cross EM rounds.
            reconstruction_pool = jax.lax.stop_gradient(reconstruction_pool)

            # M-step: learn the next conditional model from this newly reconstructed pool.
            # Targets stay fixed during this fit, but the loss draws fresh corruption
            # for each training minibatch. Continue from the existing weights.
            random_key, fit_key = jr.split(random_key)
            posterior_weights, completed_updates = _fit_velocity_field_on_pool(
                posterior_weights, reconstruction_pool, fit_key, round_teacher_updates, config,
            )
            update_counts["teacher_updates"] += completed_updates
            if posterior_sampler == "flow_map":
                # Update the map too, since its velocity teacher has just changed.
                posterior_map_weights, completed_updates = _distill_teacher_into_flow_map(
                    posterior_map_weights, posterior_weights.averaged_model, training_observations,
                    jr.fold_in(distillation_key, em_round + 1), round_map_updates, config,
                )
                update_counts["map_updates"] += completed_updates
            step_timer.stop(posterior_weights, posterior_map_weights, reconstruction_pool, random_key)
            # Score the pool's implied noisy distribution against held-out y. This is
            # outer model selection, separate from the inner flow-matching validation loss.
            validation_loss = _evaluate_pool_on_noisy_validation(
                reconstruction_pool, validation_observations, config, pool_indices,
            )
            if not np.isfinite(validation_loss):
                raise FloatingPointError("The noisy validation NLL is non-finite.")
        except FloatingPointError as error:
            # Leave the loop; the last saved best snapshot is restored below.
            stopping_reason, failure_message = "nonfinite", str(error)
            break

        # Save every numerical improvement, keeping the pool and its fitted models together.
        validation_history.append(validation_loss)
        if validation_loss < best_loss:
            best_loss, best_round = validation_loss, em_round
            best_snapshot = posterior_weights, posterior_map_weights, reconstruction_pool
        # Patience uses a separate reference: several small gains can accumulate
        # until they exceed the tolerance, even though each best checkpoint is saved.
        if validation_loss < patience_reference_loss - config.improvement_tolerance:
            patience_reference_loss, rounds_without_improvement = validation_loss, 0
        elif em_round >= config.minimum_em_rounds:
            rounds_without_improvement += 1
        if verbose:
            print(f"DiffEM round {em_round}: noisy pool NLL = {validation_loss:.4f}; best = {best_round}", flush=True)
        # The minimum round count delays patience-based stopping, not checkpoint selection.
        if em_round >= config.minimum_em_rounds and rounds_without_improvement >= config.em_patience:
            stopping_reason = "patience"
            break

    # Use the best pool, which may come from an earlier round than the final one.
    posterior_weights, posterior_map_weights, selected_pool = best_snapshot

    # Fit the unconditional model only after selecting the best empirical pool.
    # Until now the latent distribution was a pool of points. This fresh network
    # turns that pool into a generator that can draw new x without an observed y.
    random_key, model_key, fit_key = jr.split(random_key, 3)
    prior_model = FlowNetwork(model_key, observation_noise=config.observation_noise)
    prior_teacher_updates, prior_map_updates = config.initial_prior_updates
    prior_weights, completed_updates = _fit_velocity_field_on_pool(
        ModelWeights(prior_model, prior_model), selected_pool, fit_key, prior_teacher_updates, config,
    )
    update_counts["teacher_updates"] += completed_updates
    prior_map_weights = None
    if prior_sampler == "flow_map":
        # Distil the final unconditional teacher too. Zero conditions below are
        # placeholders: this prior network is configured to ignore observations.
        prior_flow_map = FlowNetwork(
            jr.fold_in(distillation_key, 2_000_000), 
            predict_endpoint=True,
            observation_noise=config.observation_noise,
        )
        prior_map_weights, completed_updates = _distill_teacher_into_flow_map(
            ModelWeights(prior_flow_map, prior_flow_map), 
            prior_weights.averaged_model,
            jnp.zeros_like(selected_pool), 
            jr.fold_in(distillation_key, 2_000_001), 
            prior_map_updates, 
            config,
        )
        update_counts["map_updates"] += completed_updates

    # Export the EMA generator corresponding to the requested final sampler.
    prior_model = prior_map_weights.averaged_model if prior_sampler == "flow_map" else prior_weights.averaged_model

    return dict(
        prior=prior_model,
        prior_teacher=prior_weights.averaged_model,
        sampler=prior_sampler,
        posterior_sampler=posterior_sampler,
        prior_weights=prior_weights,
        prior_map_weights=prior_map_weights,
        posterior_weights=posterior_weights,
        posterior_map_weights=posterior_map_weights,
        selected_pool=selected_pool,
        validation_history=validation_history,
        best_round=best_round,
        **update_counts,
        stopping_reason=stopping_reason,
        failure_message=failure_message,
        attempted_rounds=attempted_rounds,
        em_step_seconds=step_timer.seconds,
    )


def _fit_velocity_field_on_pool(weights, sample_pool, random_key, maximum_updates, config):
    """Fit a DiffEM velocity field to a fixed pool of candidate clean samples.

    Args:
        weights: Online and EMA versions of the velocity network.
        sample_pool: (sample_count, 2) targets, split 90/10 for this fit.
        random_key: JAX key for splitting data, validation draws, and training.
        maximum_updates: Upper limit on optimizer updates before early stopping.
        config: Optimizer, observation noise, EMA, and stopping settings.

    Returns:
        The best eligible ModelWeights and the number of completed updates.
        Conditional training adds fresh observation noise in every minibatch;
        unconditional training uses only the target pool. Validation randomness
        is fixed across checks within the fit.
    """
    split_key, validation_key, training_key = jr.split(random_key, 3)
    # This inner split selects a fit checkpoint; outer validation uses separate real y.
    training_indices, validation_indices = _split_training_validation_indices(len(sample_pool), split_key)
    # Each call resets Adam's state while retaining the supplied online/EMA weights.
    # The returned pair is restored to the best eligible inner-validation checkpoint.
    return fit_network_with_early_stopping(
        weights, 
        sample_pool[training_indices], 
        sample_pool[validation_indices], training_key,
        flow_matching_loss_with_fresh_corruption, 
        maximum_updates, config,
        validation_key=validation_key,
    )


def _distill_teacher_into_flow_map(weights, teacher, observations, random_key, maximum_updates, config):
    """Teach a DiffEM flow map to jump along a frozen velocity teacher's paths.

    Args:
        weights: Online and EMA versions of the flow map to update.
        teacher: Frozen EMA velocity network providing the regression targets.
        observations: (sample_count, 2) conditions; zeros for a prior map.
        random_key: JAX key for data splitting, trajectories, and optimization.
        maximum_updates: Upper limit on flow-map optimizer updates.
        config: Trajectory, optimizer, EMA, and early-stopping settings.

    Returns:
        The best eligible map ModelWeights and completed update count.
        Conditions are split 90/10 before generating separate training and
        validation trajectories, both using midpoint integration.
    """
    split_key, training_path_key, validation_path_key, fit_key, validation_key = jr.split(random_key, 5)
    training_indices, validation_indices = _split_training_validation_indices(len(observations), split_key)
    # Split observation indices, then draw independent training and validation
    # paths from the frozen EMA teacher. Only the map is optimized below.
    training_data = _create_distillation_dataset(
        teacher, observations[training_indices], training_path_key, config, "midpoint",
    )
    validation_data = _create_distillation_dataset(
        teacher, observations[validation_indices], validation_path_key, config, "midpoint",
    )
    return fit_network_with_early_stopping(
        weights, training_data, validation_data, fit_key,
        flow_map_distillation_loss, maximum_updates, config, validation_key=validation_key,
    )


def _evaluate_pool_on_noisy_validation(sample_pool, validation_observations, config, pool_indices):
    """Score a fixed subset of a DiffEM reconstruction pool against noisy data.

    Args:
        sample_pool: (sample_count, 2) candidate clean reconstructions.
        validation_observations: Fixed held-out noisy observations.
        config: Supplies the observation-noise scale.
        pool_indices: Indices chosen once for the run and reused each round.

    Returns:
        Mean noisy-data negative log likelihood from the selected pool entries,
        evaluated by _evaluate_samples_on_noisy_validation. Lower is better.
    """
    # Each selected x contributes a Gaussian p(y | x); the helper averages these
    # likelihoods, then scores the held-out observations using negative log likelihood.
    return _evaluate_samples_on_noisy_validation(sample_pool[pool_indices], validation_observations, config)
