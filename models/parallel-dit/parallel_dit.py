"""Parallel DiT, the application half.

The ``ReactorApp`` the runtime drives. It holds a ``DistributedRunner`` that
starts one copy of the model half per GPU, builds each step's input from the
client's state, and sends the frames and a ``step_timing`` message.
"""

from __future__ import annotations

import zlib
from pathlib import Path

from reactor_runtime import ReactorApp, StepOutcome, get_logger, session_ended
from reactor_runtime.distributed import DistributedRunner

from parallel_dit_config import DiTSettings
from parallel_dit_model import DiTInput, DiTResult, ParallelDiTModel
from parallel_dit_types import DiTOutput, DiTState, StepTiming

logger = get_logger(__name__)

TIMING_EVERY = 24


class ParallelDiT(ReactorApp):
    """Generates frames from a prompt, with each step split across the instance's GPUs."""

    state: DiTState

    def load(self, config_path: Path | None) -> None:
        """Start one model worker per GPU, as parallel_dit.yaml says."""
        self.settings = DiTSettings.read(config_path)
        self._start_engine()
        self.elapsed: list[float] = []
        logger.info("parallel dit loaded", strategy=self.settings.strategy, gpus=self.settings.world_size)

    async def process_input(self) -> DiTInput:
        s = self.state
        s._step += 1
        prompt_id = zlib.crc32(s.prompt.encode()) % 1_000_000 + 1
        return DiTInput(prompt_id=prompt_id, guidance=s.guidance, seed=s._step)

    def generate(self, input: DiTInput) -> DiTResult:
        return self.engine.generate(input)

    async def process_output(self, outcome: StepOutcome) -> DiTOutput | None:
        if outcome.error is not None:
            # End the session. If the error left the runner unusable, the session
            # end starts a new one for the next session.
            raise outcome.error
        self.elapsed.append(outcome.elapsed)
        if len(self.elapsed) == TIMING_EVERY:
            mean_ms = 1000 * sum(self.elapsed) / len(self.elapsed)
            await self.send(StepTiming(strategy=self.settings.strategy, gpus=self.settings.world_size, mean_ms=round(mean_ms, 1)))
            self.elapsed.clear()
        return DiTOutput(main_video=outcome.result.frames)

    @session_ended
    def on_session_ended(self) -> None:
        self.output.flush()
        self.elapsed.clear()
        if self.engine.healthy:
            self.engine.reset()
        else:
            # A crash, a timeout, or ranks that disagree leave the runner unusable.
            self.engine.shutdown()
            self._start_engine()

    def _start_engine(self) -> None:
        """Start one model worker per GPU and wait until every rank has loaded."""
        self.engine = DistributedRunner(
            ParallelDiTModel, world_size=self.settings.world_size, load_kwargs={"settings": self.settings}
        )
        self.engine.start()
