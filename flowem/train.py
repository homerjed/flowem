"""Shared AdamW fitting with EMA, validation checkpoints, and compiled patience."""

from typing import NamedTuple

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import optax

from .config import ExperimentConfig


class ModelWeights(NamedTuple):
    """Train the online model; validate and sample with its moving average."""

    online_model: eqx.Module
    averaged_model: eqx.Module


class _OptimizationState(NamedTuple):
    """The state carried between individual gradient updates."""

    model_parameters: ModelWeights
    optimizer_state: optax.OptState
    random_key: jax.Array


class _TrainingState(NamedTuple):
    """The current fit and its best eligible validation checkpoint."""

    completed_updates: jax.Array
    model_parameters: ModelWeights
    optimizer_state: optax.OptState
    random_key: jax.Array
    best_model_parameters: ModelWeights
    best_validation_loss: jax.Array
    improvement_reference_loss: jax.Array
    checks_without_improvement: jax.Array


@eqx.filter_jit
def _fit_network_with_early_stopping(weights, training_data, validation_data, random_key,
                                    loss_function, maximum_updates,
                                    config: ExperimentConfig, validation_key=None):
    """Compiled implementation; keep the lowest eligible matching online/EMA pair."""
    model_weights = ModelWeights(*weights)
    model_parameters, static_model_parts = eqx.partition(model_weights, eqx.is_array)
    optimizer = optax.chain(optax.clip_by_global_norm(5.0), optax.adamw(config.learning_rate))
    optimizer_state = optimizer.init(model_parameters.online_model)
    if validation_key is None:
        validation_key = jr.fold_in(random_key, 1)

    def train_block(initial_state, update_count):
        def update(state, _):
            next_random_key, batch_key = jr.split(state.random_key)
            online_parameters = state.model_parameters.online_model
            online_model = eqx.combine(online_parameters, static_model_parts.online_model)
            _, gradients = eqx.filter_value_and_grad(loss_function)(
                online_model, training_data, batch_key, config.batch_size)
            parameter_updates, next_optimizer_state = optimizer.update(
                gradients, state.optimizer_state, online_parameters)
            online_parameters = eqx.apply_updates(online_parameters, parameter_updates)
            averaged_parameters = jax.tree_util.tree_map(
                lambda previous_average, current_parameters:
                    config.ema_decay * previous_average + (1 - config.ema_decay) * current_parameters,
                state.model_parameters.averaged_model, online_parameters)
            next_state = _OptimizationState(
                model_parameters=ModelWeights(online_parameters, averaged_parameters),
                optimizer_state=next_optimizer_state,
                random_key=next_random_key)
            return next_state, None

        return jax.lax.scan(update, initial_state, None, length=update_count)[0]

    def keep_training(state):
        return ((state.completed_updates < maximum_updates)
                & (state.checks_without_improvement < config.training_patience))

    def train_and_validate(state):
        current_optimization_state = _OptimizationState(
            state.model_parameters, state.optimizer_state, state.random_key)
        validation_interval = config.validation_interval
        final_block_updates = maximum_updates % validation_interval
        # JAX needs a static scan length for both full blocks and a partial final block.
        if final_block_updates:
            updated_optimization_state = jax.lax.cond(
                state.completed_updates + validation_interval <= maximum_updates,
                lambda: train_block(current_optimization_state, validation_interval),
                lambda: train_block(current_optimization_state, final_block_updates))
        else:
            updated_optimization_state = train_block(current_optimization_state, validation_interval)
        completed_updates = jnp.minimum(state.completed_updates + validation_interval, maximum_updates)
        averaged_model = eqx.combine(updated_optimization_state.model_parameters.averaged_model,
                                     static_model_parts.averaged_model)
        current_validation_loss = loss_function(
            averaged_model, validation_data, validation_key, config.validation_batch_size)

        # Save every numerical best after halfway, even a change smaller than patience's tolerance.
        eligible = completed_updates >= maximum_updates // 2
        finite_loss = jnp.isfinite(current_validation_loss)
        new_best = eligible & finite_loss & (current_validation_loss < state.best_validation_loss)
        best_model_parameters = jax.lax.cond(
            new_best, lambda: updated_optimization_state.model_parameters,
            lambda: state.best_model_parameters)
        best_validation_loss = jnp.where(new_best, current_validation_loss, state.best_validation_loss)

        # Small improvements accumulate relative to the last meaningful improvement.
        meaningful_improvement = finite_loss & (
            current_validation_loss < state.improvement_reference_loss - config.improvement_tolerance)
        improvement_reference_loss = jnp.where(
            eligible & meaningful_improvement, current_validation_loss, state.improvement_reference_loss)
        checks_without_improvement = jnp.where(
            eligible, jnp.where(meaningful_improvement, 0, state.checks_without_improvement + 1),
            state.checks_without_improvement)
        return _TrainingState(
            completed_updates=completed_updates,
            model_parameters=updated_optimization_state.model_parameters,
            optimizer_state=updated_optimization_state.optimizer_state,
            random_key=updated_optimization_state.random_key,
            best_model_parameters=best_model_parameters,
            best_validation_loss=best_validation_loss,
            improvement_reference_loss=improvement_reference_loss,
            checks_without_improvement=checks_without_improvement)

    initial_state = _TrainingState(
        completed_updates=0, model_parameters=model_parameters, optimizer_state=optimizer_state,
        random_key=random_key, best_model_parameters=model_parameters,
        best_validation_loss=jnp.inf, improvement_reference_loss=jnp.inf,
        checks_without_improvement=0)
    final_state = jax.lax.while_loop(
        keep_training, train_and_validate, initial_state)
    best_weights = eqx.combine(final_state.best_model_parameters, static_model_parts)
    return best_weights, final_state.best_validation_loss, final_state.completed_updates


def fit_network_with_early_stopping(weights, training_data, validation_data, random_key,
                                   loss_function, maximum_updates,
                                   config: ExperimentConfig, validation_key=None):
    """Reset Adam per fit, retain it across blocks, and return weights/update count.

    Checkpoints become eligible halfway through the budget. Patience tracks
    cumulative improvement, independently of the numerically best checkpoint.
    """
    model_weights = ModelWeights(*weights)
    best_weights, best_validation_loss, completed_updates = _fit_network_with_early_stopping(
        model_weights, training_data, validation_data, random_key, loss_function,
        maximum_updates, config, validation_key)
    if not np.isfinite(float(best_validation_loss)):
        raise FloatingPointError("Training produced no finite validation checkpoint.")
    return best_weights, int(completed_updates)
