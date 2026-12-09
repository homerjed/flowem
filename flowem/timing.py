"""Optional timing for EM rounds, including JAX's queued computation."""

from time import perf_counter

import equinox as eqx
import jax


class EMStepTimer:
    """Record completed rounds; disabled timers do no synchronization or clock reads."""

    def __init__(self, enabled=False):
        self.enabled = enabled
        self.seconds = []

    def start(self, *state):
        """Wait for input arrays before starting the clock for a new round."""
        if self.enabled:
            jax.block_until_ready(eqx.filter(state, eqx.is_array))
            self.start_time = perf_counter()

    def stop(self, *state):
        """Wait for output arrays, then record time since the matching start."""
        if self.enabled:
            jax.block_until_ready(eqx.filter(state, eqx.is_array))
            self.seconds.append(perf_counter() - self.start_time)
