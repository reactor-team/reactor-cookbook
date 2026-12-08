"""Parallel DiT, the model half: one generation step, split across the GPUs of the instance.

Plain Python around ``parallel_dit_backend``. It imports nothing from the
runtime. ``DistributedRunner`` starts one copy per GPU and sets ``rank``,
``world_size`` and ``device`` before ``load()``; used directly, it runs on one
device.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from parallel_dit_config import DiTSettings


@dataclass(frozen=True)
class DiTInput:
    """What one step needs: the prompt, the guidance scale, and the seed of its noise."""

    prompt_id: int  # 0 is the empty prompt
    guidance: float
    seed: int


@dataclass(frozen=True)
class DiTResult:
    """One step's frames. Rank 0 returns them; the other ranks return none."""

    frames: np.ndarray | None  # uint8 (frames, H, W, 3)


class ParallelDiTModel:
    """The DiT, split across ranks the way its settings say."""

    def __init__(self) -> None:
        # DistributedRunner sets these before load(); direct use stays on one device.
        self.rank = 0
        self.world_size = 1
        self.device = "cpu"
        self._settings: DiTSettings | None = None
        self._net = None
        self._plan = None
        self._dtype = None

    def load(self, settings: DiTSettings) -> None:
        """Make the process groups, build this rank's part of the network, and warm it up."""
        import torch

        from parallel_dit_backend import build, make_plan

        if settings.world_size != self.world_size:
            raise ValueError(
                f"settings ask for {settings.world_size} GPUs but the runner started {self.world_size}"
            )
        self._settings = settings
        self._dtype = torch.bfloat16 if self.device.startswith("cuda") else torch.float32
        self._plan = make_plan(settings, self.rank)
        self._net = build(settings, self._plan, self.device, self._dtype)
        self.generate(DiTInput(prompt_id=1, guidance=4.0, seed=0))

    def generate(self, input: DiTInput) -> DiTResult:
        """Run one step on every rank. Rank 0's result holds the frames."""
        from parallel_dit_backend import generate_frames

        if self._net is None:
            raise RuntimeError("load() has not run")
        frames = generate_frames(
            self._net, self._plan, input.prompt_id, input.guidance, input.seed, self.device, self._dtype
        )
        return DiTResult(frames if self.rank == 0 else None)

    def reset(self) -> None:
        """Nothing to clear: each step's input holds everything the step needs."""
