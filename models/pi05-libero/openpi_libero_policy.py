"""Prepare one LIBERO observation in a single JAX dispatch for pinned OpenPI."""

import jax
import jax.numpy as jnp
import numpy as np
from openpi.models.model import Observation


@jax.jit
def _prepare_inputs(key, inputs, normalized_pixels):
    batched = jax.tree.map(lambda value: value[None], inputs)
    batched["image"] = {
        name: normalized_pixels[image] for name, image in batched["image"].items()
    }
    next_key, sample_key = jax.random.split(key)
    return next_key, sample_key, Observation.from_dict(batched)


class LiberoPolicy:
    """Reuse the trained policy's sampler and input and output transforms."""

    def __init__(self, policy):
        self._policy = policy
        self._rng = policy._rng
        # Evaluate OpenPI's three float operations separately, as in its eager
        # uint8 conversion. Fusing the arithmetic changes some values by one ULP.
        pixels = jnp.arange(256, dtype=jnp.float32)
        self._normalized_pixels = pixels / 255.0 * 2.0 - 1.0

    def infer(self, observation):
        policy = self._policy
        inputs = policy._input_transform(jax.tree.map(lambda x: x, observation))
        self._rng, sample_key, prepared = _prepare_inputs(
            self._rng, inputs, self._normalized_pixels
        )
        actions = policy._sample_actions(sample_key, prepared, **policy._sample_kwargs)
        return policy._output_transform(
            {
                "state": np.asarray(inputs["state"], dtype=prepared.state.dtype),
                "actions": np.asarray(actions)[0],
            }
        )
