"""AURA-1.3B as a talking avatar: a :class:`ReactorAvatarApp` over AURA's model half.

The runtime's :class:`ReactorAvatarApp` runs everything around the renderer: the replies arriving on
``agent_audio``, what each call renders, the playout clock, interrupts, the playback reports, the portrait and
LiveKit's avatar protocol. This module only declares AURA's pacing, builds the model from ``config.yml`` and the
mounted weights, and hands each call to it.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import yaml
from PIL import Image
from reactor_runtime import get_logger, get_weights_path, session_started
from reactor_runtime.apps.avatar import AvatarInput, AvatarOutput, ReactorAvatarApp

from aura_assets import prepare_weights
from aura_model import BLOCK_FRAMES, DEFAULT_PROMPT, FPS, AuraModel

logger = get_logger(__name__)


class AuraAvatar(ReactorAvatarApp):
    """A talking avatar from one portrait, lip-synced live to the speech a voice agent streams to it."""

    fps = FPS
    chunk_frames = BLOCK_FRAMES
    default_portrait = "portrait.jpg"

    def load(self, config_path: Path | None) -> None:
        """Load AURA-1.3B on the GPU from the mounted weights and render its warm-up chunks.

        ``config.yml`` keys: ``prompt``, ``seed``, ``audio_context_s``, ``compile`` and ``warmup_blocks``.
        """
        config = yaml.safe_load(config_path.read_text()) if config_path else {}
        self.aura = AuraModel()
        self.aura.load(
            prepare_weights(get_weights_path()),
            prompt=str(config.get("prompt") or DEFAULT_PROMPT),
            seed=int(config.get("seed", 42)),
            audio_context_s=float(config.get("audio_context_s", 4.0)),
            compile_dit=bool(config.get("compile", True)),
            warmup_portrait=_read_portrait(Path(__file__).parent / "portrait.jpg"),
            warmup_blocks=int(config.get("warmup_blocks", 6)),
        )
        logger.info("AURA-1.3B loaded", compile=bool(config.get("compile", True)))

    def generate(self, input: AvatarInput) -> AvatarOutput:
        """Render one call: 16 frames, 1.0 s of video, or 13 on the first call of a session.

        The session's first call carries the portrait, and the description the starting input gave with it, which
        the clip renders under.
        """
        return AvatarOutput(
            frames=self.aura.generate(
                input.audio,
                portrait=input.portrait,
                description=input.portrait_description,
            )
        )

    @session_started
    def on_session_started(self) -> None:
        """Forget the last session's portrait; the session's first call brings its own."""
        self.aura.reset()


def _read_portrait(path: Path) -> np.ndarray:
    with Image.open(path) as image:
        return np.asarray(image.convert("RGB"), dtype=np.uint8)
