"""LiveAvatar as a talking avatar: a :class:`ReactorAvatarApp` over LiveAvatar's model half.

The runtime's :class:`ReactorAvatarApp` runs everything around the renderer: the replies arriving on
``agent_audio``, what each call renders, the playout clock, interrupts, the playback reports, the portrait and
LiveKit's avatar protocol. This module only declares LiveAvatar's pacing, builds the model from ``config.yml`` and
the mounted weights, and hands each call to it.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import yaml
from PIL import Image
from reactor_runtime import get_logger, get_weights_path, session_started
from reactor_runtime.apps.avatar import AvatarInput, AvatarOutput, ReactorAvatarApp

from liveavatar_assets import prepare_weights
from liveavatar_engine import BLOCK_FRAMES, FPS
from liveavatar_model import DEFAULT_LISTENING_PROMPT, DEFAULT_PROMPT, LiveAvatarModel

logger = get_logger(__name__)

#: The pinned upstream LiveAvatar checkout in the image.
SOURCE = Path(os.environ.get("LIVEAVATAR_SOURCE", "/opt/liveavatar-source"))


class LiveAvatar(ReactorAvatarApp):
    """A talking avatar from one portrait, lip-synced live to the speech a voice agent streams to it."""

    fps = FPS
    frames_per_call = BLOCK_FRAMES
    default_portrait = str(SOURCE / "examples" / "livestream_1.png")

    def load(self, config_path: Path | None) -> None:
        """Load LiveAvatar on the GPU from the mounted weights and render its warm-up blocks.

        ``config.yml`` keys: ``prompt``, ``listening_prompt``, ``audio_context_s``, ``seed``, ``width`` and
        ``height``, ``fp8``, ``warmup_blocks``.
        """
        config = yaml.safe_load(config_path.read_text()) if config_path else {}
        self.liveavatar = LiveAvatarModel()
        self.liveavatar.load(
            prepare_weights(get_weights_path(), SOURCE),
            source=SOURCE,
            width=int(config.get("width", 512)),
            height=int(config.get("height", 512)),
            prompt=str(config.get("prompt") or DEFAULT_PROMPT),
            listening_prompt=config.get("listening_prompt", DEFAULT_LISTENING_PROMPT)
            or None,
            audio_context_s=float(config.get("audio_context_s", 4.0)),
            seed=int(config.get("seed", 420)),
            fp8=bool(config.get("fp8", True)),
            warmup_portrait=_read_portrait(Path(self.default_portrait)),
            warmup_blocks=int(config.get("warmup_blocks", 12)),
        )
        logger.info(
            "LiveAvatar loaded",
            fp8=bool(config.get("fp8", True)),
            size=self.liveavatar.size,
        )

    def generate(self, input: AvatarInput) -> AvatarOutput:
        """Render one call: a 0.48 s block, on the listening prompt when it carries no speech."""
        frames = self.liveavatar.generate(
            input.audio, listening=input.kind != "speech", portrait=input.portrait
        )
        return AvatarOutput(frames=frames)

    @session_started
    async def fresh_clip(self) -> None:
        """Forget the last session's portrait; the session's first call brings its own."""
        self.liveavatar.reset()


def _read_portrait(path: Path) -> np.ndarray:
    with Image.open(path) as image:
        return np.asarray(image.convert("RGB"), dtype=np.uint8)
