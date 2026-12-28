"""Reactor application for the Pi0.5 LIBERO policy."""

from pathlib import Path

import numpy as np
from reactor_runtime import (
    ApplicationError,
    ReactorApp,
    StepOutcome,
    get_weights_path,
    session_ended,
)

from pi05_libero_model import Pi05LiberoInput, Pi05LiberoModel, Pi05LiberoResult
from pi05_libero_types import ActionPrediction, Pi05LiberoMedia, Pi05LiberoState


class Pi05Libero(ReactorApp):
    """Consume one observation and emit one action prediction per step."""

    media: Pi05LiberoMedia
    state: Pi05LiberoState

    def __init__(self) -> None:
        super().__init__()
        self._engine = Pi05LiberoModel()

    def load(self, config_path: Path | None) -> None:
        self._engine.load(config_path, get_weights_path())

    @session_ended
    def on_session_ended(self) -> None:
        self._engine.reset()

    async def process_input(self) -> Pi05LiberoInput:
        prompt = self.state.prompt.strip()
        proprioception = np.asarray(self.state.proprioception, dtype=np.float64)
        agentview = self.media.agentview.try_read(1)
        wrist = self.media.wrist.try_read(1)
        # Consume inputs even when a step is refused. A subsequent prediction
        # must carry a complete new observation.
        self.state.prompt = ""
        self.state.proprioception = None
        if not prompt:
            raise ApplicationError("Supply a non-empty prompt with each observation.")
        if (
            proprioception.shape != (8,)
            or not np.isfinite(proprioception).all()
            or np.max(np.abs(proprioception)) > np.finfo(np.float32).max
        ):
            raise ApplicationError("Supply eight finite proprioception values.")
        if not agentview or not wrist:
            raise ApplicationError("Supply an agentview frame and a wrist frame.")
        images = agentview[0].data, wrist[0].data
        if any(
            image.dtype != np.uint8
            or image.ndim != 3
            or image.shape[2] != 3
            or min(image.shape[:2]) <= 3
            for image in images
        ):
            raise ApplicationError("Supply both camera frames as uint8 RGB images.")
        return Pi05LiberoInput(prompt, proprioception.astype(np.float32), *images)

    def generate(self, input: Pi05LiberoInput) -> Pi05LiberoResult:
        return self._engine.generate(input)

    async def process_output(self, outcome: StepOutcome) -> None:
        if outcome.error is not None:
            raise outcome.error
        await self.send(ActionPrediction(action=outcome.result.actions.tolist()))
