"""Two-dimensional velocity fields, distilled maps, and their training losses."""

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr


def encode_time(time_value):
    """Give the network both time itself and smooth periodic time features."""
    return jnp.array([time_value, jnp.sin(jnp.pi * time_value), jnp.cos(jnp.pi * time_value),
                      jnp.sin(2 * jnp.pi * time_value), jnp.cos(2 * jnp.pi * time_value)])


class FlowNetwork(eqx.Module):
    """Predict a velocity, or the endpoint of a finite-time flow interval."""

    network: eqx.nn.MLP
    condition_on_observation: bool = eqx.field(static=True)
    predict_endpoint: bool = eqx.field(static=True)
    use_residual_coordinates: bool = eqx.field(static=True)
    observation_noise: float = eqx.field(static=True)

    def __init__(self, random_key, condition_on_observation=False, predict_endpoint=False,
                 use_residual_coordinates=False, observation_noise=0.1):
        self.condition_on_observation = condition_on_observation
        self.predict_endpoint = predict_endpoint
        self.use_residual_coordinates = use_residual_coordinates
        self.observation_noise = float(observation_noise)
        feature_count = (4 if condition_on_observation else 2) + (15 if predict_endpoint else 5)
        self.network = eqx.nn.MLP(
            in_size=feature_count, out_size=2,
            width_size=128 if condition_on_observation else 64,
            depth=3 if condition_on_observation else 2,
            activation=jax.nn.silu, key=random_key)

    def __call__(self, position, start_time, end_time, observation):
        spatial_features = position
        if self.condition_on_observation:
            if self.use_residual_coordinates:
                candidate_clean_position = observation + self.observation_noise * position
                # The negative residual is the scaled Gaussian likelihood score.
                spatial_features = jnp.concatenate([candidate_clean_position, -position])
            else:
                spatial_features = jnp.concatenate([position, observation])
        time_features = encode_time(start_time)
        if self.predict_endpoint:
            time_features = jnp.concatenate([time_features, encode_time(end_time),
                                             encode_time(end_time - start_time)])
        prediction = self.network(jnp.concatenate([spatial_features, time_features]))
        if self.predict_endpoint:
            return position + (end_time - start_time) * prediction
        return prediction


@eqx.filter_jit
def sample_with_flow_map(flow_map, gaussian_points, observations, sampling_steps=1):
    """Compose learned interval maps from time zero to one."""
    assert isinstance(sampling_steps, int) and sampling_steps >= 1

    def jump(positions, step_index):
        positions = jax.vmap(flow_map, in_axes=(0, None, None, 0))(
            positions, step_index / sampling_steps, (step_index + 1) / sampling_steps,
            observations)
        return positions, None

    return jax.lax.scan(jump, gaussian_points, jnp.arange(sampling_steps))[0]


def _take_ode_step(teacher, positions, observations, start_time, step_size, solver):
    """Take one midpoint or fourth-order Runge–Kutta step with a frozen teacher."""
    def evaluate_velocity(points, current_time):
        return jax.vmap(teacher, in_axes=(0, None, None, 0))(
            points, current_time, current_time, observations)

    first_velocity = evaluate_velocity(positions, start_time)
    second_velocity = evaluate_velocity(
        positions + step_size * first_velocity / 2, start_time + step_size / 2
    )
    if solver == "midpoint":
        return positions + step_size * second_velocity
    third_velocity = evaluate_velocity(
        positions + step_size * second_velocity / 2, start_time + step_size / 2
    )
    fourth_velocity = evaluate_velocity(
        positions + step_size * third_velocity, start_time + step_size
    )
    return positions + step_size * (first_velocity + 2 * second_velocity + 2 * third_velocity + fourth_velocity) / 6


@eqx.filter_jit
def sample_with_velocity_field(teacher, gaussian_points, observations,
                               sampling_steps=32, solver="midpoint"):
    """Integrate a velocity field without retaining intermediate trajectories."""
    assert isinstance(sampling_steps, int) and sampling_steps >= 1
    assert solver in ("midpoint", "rk4")
    step_size = 1.0 / sampling_steps

    def integrate(positions, step_index):
        positions = _take_ode_step(
            teacher, 
            positions, 
            observations,
            step_index * step_size, 
            step_size, 
            solver
        )
        return positions, None

    return jax.lax.scan(integrate, gaussian_points, jnp.arange(sampling_steps))[0]


@eqx.filter_jit
def integrate_teacher_trajectories(teacher, gaussian_points, observations,
                                   integration_steps=32, solver="midpoint"):
    """Return matched teacher paths of shape (samples, steps + 1, 2)."""
    assert isinstance(integration_steps, int) and integration_steps >= 1
    assert solver in ("midpoint", "rk4")
    step_size = 1.0 / integration_steps

    def integrate(positions, step_index):
        positions = _take_ode_step(
            teacher, 
            positions, 
            observations,
            step_index * step_size, 
            step_size, 
            solver
        )
        return positions, positions

    _, trajectories = jax.lax.scan(integrate, gaussian_points, jnp.arange(integration_steps))

    return jnp.concatenate([gaussian_points[None], trajectories]).transpose(1, 0, 2)


def flow_matching_loss_on_paired_data(model, paired_data, random_key, sample_count):
    """Flow matching on fixed targets/conditions, including score-jump residuals."""
    targets, observations = paired_data

    sample_index_key, gaussian_key, time_key = jr.split(random_key, 3)

    sample_indices = jr.randint(sample_index_key, (sample_count,), 0, len(targets))
    endpoints = targets[sample_indices]

    gaussian_points = jr.normal(gaussian_key, endpoints.shape)
    interpolation_times = jr.uniform(time_key, (sample_count,))

    positions = ((1 - interpolation_times[:, None]) * gaussian_points + interpolation_times[:, None] * endpoints)
    predictions = jax.vmap(model)(
        positions, 
        interpolation_times, 
        interpolation_times,
        observations[sample_indices]
    )

    return jnp.mean(jnp.sum((predictions - (endpoints - gaussian_points)) ** 2, axis=-1))


def flow_matching_loss_with_fresh_corruption(model, target_pool, random_key, sample_count):
    """DiffEM flow matching: draw fresh corruption of the frozen target pool."""
    sample_index_key, corruption_key, gaussian_key, time_key = jr.split(random_key, 4)

    targets = target_pool[jr.randint(sample_index_key, (sample_count,), 0, len(target_pool))]

    if model.condition_on_observation: 
        observations = targets + model.observation_noise * jr.normal(corruption_key, targets.shape)
    else:
        observations = jnp.zeros_like(targets)

    gaussian_points = jr.normal(gaussian_key, targets.shape)

    interpolation_times = jr.uniform(time_key, (sample_count,))

    positions = ((1 - interpolation_times[:, None]) * gaussian_points + interpolation_times[:, None] * targets)
    predictions = jax.vmap(model)(positions, interpolation_times, interpolation_times, observations)

    return jnp.mean(jnp.sum((predictions - (targets - gaussian_points)) ** 2, axis=-1))


def flow_map_distillation_loss(flow_map, trajectory_data, random_key, sample_count):
    """Distil two positions on one teacher trajectory; 25% are full jumps."""
    trajectories, observations = trajectory_data

    integration_steps = trajectories.shape[1] - 1
    sample_index_key, start_time_key, end_time_key, full_jump_key = jr.split(random_key, 4)

    trajectory_indices = jr.randint(sample_index_key, (sample_count,), 0, len(trajectories))
    start_indices = jr.randint(start_time_key, (sample_count,), 0, integration_steps)
    end_indices = jr.randint(end_time_key, (sample_count,), start_indices + 1, integration_steps + 1)

    full_jumps = jr.bernoulli(full_jump_key, 0.25, (sample_count,))
    start_indices = jnp.where(full_jumps, 0, start_indices)
    end_indices = jnp.where(full_jumps, integration_steps, end_indices)

    predictions = jax.vmap(flow_map)(
        trajectories[trajectory_indices, start_indices], 
        start_indices / integration_steps,
        end_indices / integration_steps, 
        observations[trajectory_indices]
    )

    interval_lengths = (end_indices - start_indices)[:, None] / integration_steps
    target_positions = trajectories[trajectory_indices, end_indices]

    return jnp.mean(jnp.sum(((predictions - target_positions) / interval_lengths) ** 2, axis=-1))
