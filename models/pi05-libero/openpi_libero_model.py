"""LIBERO-specific camera encoding for the pinned OpenPI JAX model."""

from dataclasses import dataclass

import einops
import jax
import jax.numpy as jnp
from flax import nnx
from openpi.models.model import Observation
from openpi.models.pi0 import Pi0
from openpi.models.pi0_config import Pi0Config
from openpi.shared import array_typing as at
from typing_extensions import override


class LiberoPi0(Pi0):
    def __init__(self, config: "LiberoPi0Config", rngs: nnx.Rngs):
        super().__init__(config, rngs)
        self.right_wrist_available = config.right_wrist_available

    def _encode_image(self, image):
        tokens, _ = self.PaliGemma.img(image, train=False)
        return tokens

    @override
    @at.typecheck
    def embed_prefix(
        self, obs: Observation
    ) -> tuple[
        at.Float[at.Array, "b s emb"], at.Bool[at.Array, "b s"], at.Bool[at.Array, " s"]
    ]:
        camera_names = ("base_0_rgb", "left_wrist_0_rgb", "right_wrist_0_rgb")
        # OpenPI resizes both cameras to the same resolution before this call.
        # SigLIP encodes each image independently, so combine the camera batches.
        base, wrist = (obs.images[name] for name in camera_names[:2])
        base_tokens, wrist_tokens = jnp.split(
            self._encode_image(jnp.concatenate((base, wrist), axis=0)), 2, axis=0
        )
        # Keep the masked right-camera positions in the attention layout.
        right_tokens = jnp.zeros_like(wrist_tokens)
        right_name = camera_names[2]
        if self.right_wrist_available:
            right_tokens = jax.lax.cond(
                jnp.any(obs.image_masks[right_name]),
                self._encode_image,
                lambda _: jnp.zeros_like(wrist_tokens),
                obs.images[right_name],
            )
        tokens = [base_tokens, wrist_tokens, right_tokens]
        masks = [
            einops.repeat(obs.image_masks[name], "b -> b s", s=frame.shape[1])
            for name, frame in zip(camera_names, tokens, strict=True)
        ]

        if obs.tokenized_prompt is not None:
            tokens.append(self.PaliGemma.llm(obs.tokenized_prompt, method="embed"))
            masks.append(obs.tokenized_prompt_mask)

        prefix = jnp.concatenate(tokens, axis=1)
        return (
            prefix,
            jnp.concatenate(masks, axis=1),
            jnp.zeros(prefix.shape[1], dtype=jnp.bool_),
        )


@dataclass(frozen=True)
class LiberoPi0Config(Pi0Config):
    # The LIBERO input transform always masks the absent right wrist.
    right_wrist_available: bool = False

    @override
    def create(self, rng: at.KeyArrayLike) -> LiberoPi0:
        return LiberoPi0(self, rngs=nnx.Rngs(rng))
