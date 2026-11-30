"""Load native DreamX components without retaining float32 parameter copies."""

from __future__ import annotations

from pathlib import Path

import torch
from accelerate import init_empty_weights
from safetensors import safe_open
from utils.wan_wrapper import WanDiffusionCameraWrapper, WanTextEncoder
from wan.modules.t5 import umt5_xxl
from wan.modules.tokenizers import HuggingfaceTokenizer


def load_generator(
    checkpoint: Path, dtype: torch.dtype, **settings: object
) -> WanDiffusionCameraWrapper:
    """Build the native camera generator and scheduler, then load its weights."""
    # Restrict meta initialization to parameters. The scheduler and the
    # transformer's unregistered RoPE frequencies are ordinary CPU tensors.
    with init_empty_weights(include_buffers=False):
        generator = WanDiffusionCameraWrapper(**settings)
    with safe_open(checkpoint, framework="pt", device="cpu") as weights:
        names = weights.keys()
        state = {
            f"model.{name}": weights.get_tensor(name).to(dtype=dtype) for name in names
        }
    generator.load_state_dict(state, strict=True, assign=True)
    return generator


class DreamXTextEncoder(WanTextEncoder):
    """Use native UMT5 inference with directly loaded checkpoint parameters."""

    def __init__(self, checkpoint: Path, tokenizer: Path, dtype: torch.dtype) -> None:
        torch.nn.Module.__init__(self)
        self.text_encoder = (
            umt5_xxl(
                encoder_only=True,
                return_tokenizer=False,
                dtype=dtype,
                device=torch.device("meta"),
            )
            .eval()
            .requires_grad_(False)
        )
        weights = torch.load(
            checkpoint, map_location="cpu", weights_only=True, mmap=True
        )
        # The pinned encoder is already BF16, the pipeline's inference dtype.
        state = {name: value.to(dtype=dtype) for name, value in weights.items()}
        self.text_encoder.load_state_dict(state, strict=True, assign=True)
        self.tokenizer = HuggingfaceTokenizer(
            name=str(tokenizer), seq_len=512, clean="whitespace"
        )
