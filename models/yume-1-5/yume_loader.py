"""Load the pinned YUME sampler's single-GPU components from local weights."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import TYPE_CHECKING

import torch
from safetensors import safe_open
from wan23 import Yume
from wan23.modules.model import WanModel
from wan23.modules.t5 import T5EncoderModel
from wan23.modules.vae2_2 import Wan2_2_VAE

if TYPE_CHECKING:
    from easydict import EasyDict

logger = logging.getLogger(__name__)


class SingleGPUYume(Yume):
    """Use the upstream sampler with one low-memory load of its DiT."""

    def __init__(
        self, config: EasyDict, checkpoint: Path, device_id: int, dit_dtype: torch.dtype
    ) -> None:
        self.config = config
        self.device = torch.device(f"cuda:{device_id}")
        self.rank = 0
        self.t5_cpu = False
        self.init_on_cpu = True
        self.num_train_timesteps = config.num_train_timesteps
        self.param_dtype = config.param_dtype
        self.vae_stride = config.vae_stride
        self.patch_size = config.patch_size
        self.sp_size = 1
        self.sample_neg_prompt = config.sample_neg_prompt

        self.text_encoder = T5EncoderModel(
            text_len=config.text_len,
            dtype=config.t5_dtype,
            device=torch.device("cpu"),
            checkpoint_path=str(checkpoint / config.t5_checkpoint),
            tokenizer_path=str(checkpoint / config.t5_tokenizer),
        )
        self.vae = Wan2_2_VAE(
            vae_pth=str(checkpoint / config.vae_checkpoint), device=self.device
        )

        # Diffusers casts each parameter to the sampler's storage dtype as it
        # loads it, so a fully materialized float32 DiT need not fit in host RAM.
        logger.info("Loading YUME transformer from %s", checkpoint)
        self.model = WanModel.from_pretrained(
            checkpoint,
            local_files_only=True,
            low_cpu_mem_usage=True,
            torch_dtype=dit_dtype,
        )
        with safe_open(
            checkpoint / "diffusion_pytorch_model.safetensors", framework="pt"
        ) as weights:
            checkpoint_keys = set(weights.keys())
        model_keys = set(self.model.state_dict())
        if checkpoint_keys != model_keys:
            raise ValueError(
                "YUME transformer checkpoint keys differ from the source model. "
                f"Missing: {sorted(model_keys - checkpoint_keys)}. "
                f"Unexpected: {sorted(checkpoint_keys - model_keys)}."
            )
        logger.info("Loaded YUME transformer")
