"""Run with the OpenPI worker's Python environment."""

import copy
import importlib.util
import unittest
from types import SimpleNamespace

import numpy as np


@unittest.skipUnless(importlib.util.find_spec("openpi"), "requires the OpenPI worker")
class TestLiberoPolicy(unittest.TestCase):
    def test_every_pixel_and_random_key_match_openpi(self):
        import jax
        import jax.numpy as jnp
        from openpi.models.model import Observation

        from openpi_libero_policy import LiberoPolicy

        pixels = np.arange(256, dtype=np.uint8).reshape(16, 16, 1)
        inputs = {
            "image": {"camera": np.repeat(pixels, 3, axis=-1)},
            "image_mask": {"camera": np.array(True)},
            "state": np.zeros(8, dtype=np.float32),
        }
        reference = Observation.from_dict(
            jax.tree.map(lambda x: jnp.asarray(x)[None], inputs)
        )
        initial_key = jax.random.key(9)
        expected_next, expected_sample = jax.random.split(initial_key)

        def sample(key, prepared):
            np.testing.assert_array_equal(
                prepared.images["camera"], reference.images["camera"]
            )
            np.testing.assert_array_equal(
                jax.random.key_data(key), jax.random.key_data(expected_sample)
            )
            return jnp.zeros((1, 10, 7))

        policy = LiberoPolicy(
            SimpleNamespace(
                _rng=initial_key,
                _input_transform=lambda x: x,
                _sample_actions=sample,
                _sample_kwargs={},
                _output_transform=lambda x: x,
            )
        )
        copy.copy(policy).infer(inputs)
        self.assertEqual(policy.infer(inputs)["actions"].shape, (10, 7))
        np.testing.assert_array_equal(
            jax.random.key_data(policy._rng), jax.random.key_data(expected_next)
        )
