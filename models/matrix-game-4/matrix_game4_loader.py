"""Load the native Matrix-Game text encoder without duplicate host weights."""

import torch

from matrix_game.inference.wan.modules.t5 import umt5_xxl
from matrix_game.inference.wan.modules.tokenizers import HuggingfaceTokenizer
from matrix_game.inference.wrappers import WanTextEncoder


class MatrixGame4TextEncoder(WanTextEncoder):
    def __init__(self, checkpoint, tokenizer, dtype):
        torch.nn.Module.__init__(self)
        self.text_encoder = umt5_xxl(
            encoder_only=True, return_tokenizer=False, dtype=dtype,
            device=torch.device("meta"),
        ).eval().requires_grad_(False)
        weights = torch.load(
            checkpoint, map_location="cpu", weights_only=True, mmap=True,
        )
        self.text_encoder.load_state_dict(weights, strict=True, assign=True)
        self.tokenizer = HuggingfaceTokenizer(
            name=str(tokenizer), seq_len=512, clean="whitespace",
        )
