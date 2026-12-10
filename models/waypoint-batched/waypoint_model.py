"""Waypoint 1.5 for several sessions at once, the model half.

Plain Python around the batched engine in ``waypoint_backend.py``. Nothing in
this file knows about clients, tracks, commands, or the runtime, and nothing
here imports ``reactor_runtime``. :class:`WaypointModel` holds one world per
row of a batch: ``load`` puts the weights on the GPU once, with a row for every
session; ``generate`` steps the worlds that asked, together, in one forward
pass; ``reset`` empties one row. The model server (``waypoint_server.py``)
constructs it and gives each session its own row.

The step input and the step result are the contract between the halves. Both
are plain dataclasses the files agree on; the runtime never reads their fields.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from waypoint_assets import WaypointConfig, WaypointWeights


@dataclass(frozen=True)
class WaypointInput:
    """What one session's step needs.

    Attributes:
        buttons: Pressed Owl-Control VK keycodes.
        mouse: Mouse velocity for this step, as ``(dx, dy)``.
        scroll_wheel: Scroll direction for this step: ``-1`` down, ``0`` none, ``1`` up.
        seed: The frame the world starts from, uint8 ``(H, W, 3)``, or ``None``
            when the application has no new seed to offer.
        seed_id: Identifies the seed. A step whose ``seed_id`` differs from the
            one the model last applied starts a new world from ``seed``; the
            application sends ``seed`` on that step and leaves it ``None`` on
            every other.
    """

    buttons: frozenset[int]
    mouse: tuple[float, float]
    scroll_wheel: int
    seed: np.ndarray | None
    seed_id: int


@dataclass(frozen=True)
class WaypointResult:
    """What one session's step produced.

    Attributes:
        frames: Four frames, uint8 ``(4, H, W, 3)``, on the CPU.
        index: The model's own count of this step within the current world,
            starting at 0 on the step that takes the seed.
        seed_id: The id of the seed the world was started from. The application
            reads it to know which seed the model holds.
    """

    frames: np.ndarray
    index: int
    seed_id: int


@dataclass(frozen=True)
class RowStep:
    """What one row asks of a batched step: a seed to start a world from, or the controls for its next frame."""

    seed: np.ndarray | None = None
    buttons: frozenset[int] = frozenset()
    mouse: tuple[float, float] = (0.0, 0.0)
    scroll_wheel: int = 0


class MissingEngine(RuntimeError):
    """The image has no ``world_engine``: it was built without requirements.txt."""


class NotSeeded(Exception):  # noqa: N818 (the model's own error, named for the state)
    """The row holds no world to step and the step input carries no seed to start one."""


@dataclass
class _World:
    """What the model knows of one row's world: the seed it started from and its next step's index."""

    seed_id: int | None = None
    index: int = 0


class WaypointModel:
    """Waypoint 1.5 behind ``load`` / ``generate`` / ``reset``, one world per row.

    Every step runs the whole batch: a row that does not ask for a step costs
    the same GPU time as one that does, and keeps its world as it was. The
    frames a step returns for a row are the ones its previous step generated,
    because the engine decodes them on a side stream while it runs the next
    step; each frame arrives one step (about 55 ms on a B200) later.
    """

    def __init__(self) -> None:
        self.engine: Any = None
        self.worlds: list[_World] = []

    @property
    def rows(self) -> int:
        """How many worlds the model holds, one per row."""
        return len(self.worlds)

    def load(self, config_path: Path | None, weights_root: Path, rows: int) -> None:
        """Construct the batched engine on the GPU with *rows* rows and warm up its compiled kernels.

        Reads ``quant``, ``device``, and ``warmup_steps`` from the YAML at
        *config_path*. The heavy imports happen here, so the module imports on
        a machine without a GPU. Every file comes from the weights folder,
        including the autoencoder the checkpoint's config names.

        Args:
            config_path: The file ``runtime.config`` in ``reactor.yaml`` names,
                or ``None`` for the defaults.
            weights_root: The folder ``prepare_weights.py`` builds.
            rows: How many worlds one step holds, at least 1.

        Raises:
            MissingWeights: A file the engine reads is not in *weights_root*.
            MissingEngine: The image has no ``world_engine``.
        """
        weights = WaypointWeights.at(weights_root)
        config = WaypointConfig.read(config_path)
        engine_cls = _backend()
        self.engine = engine_cls(
            weights.checkpoint, weights.autoencoder, rows=rows, quant=config.quant, device=config.device
        )
        self.worlds = [_World() for _ in range(rows)]
        self.engine.warmup(config.warmup_steps)

    def generate(self, inputs: dict[int, WaypointInput]) -> dict[int, WaypointResult | NotSeeded]:
        """Step the worlds of the rows in *inputs* together, and return each row's outcome.

        A row whose ``seed_id`` is not the one it last applied starts a new
        world from its ``seed``. The world starts on the next frame the model's
        long-range memory keeps, at most seven steps later; until then, and on
        the step that applies it, the row's frames are the seed itself, and its
        controls are ignored. A row asking for a new world without a seed gets
        :class:`NotSeeded` and takes no part in the step; the others step.

        Args:
            inputs: Each asking row's step input, by row.

        Returns:
            Each row's result, or the :class:`NotSeeded` it failed with.

        Raises:
            RuntimeError: ``load`` has not run.
        """
        if self.engine is None:
            raise RuntimeError("load() has not run")
        outcomes: dict[int, WaypointResult | NotSeeded] = {}
        work: dict[int, RowStep] = {}
        for row, input in inputs.items():
            world = self.worlds[row]
            if input.seed_id != world.seed_id:
                if input.seed is None:
                    outcomes[row] = NotSeeded("no seed frame to start a world from")
                    continue
                work[row] = RowStep(seed=input.seed)
                world.seed_id, world.index = input.seed_id, 0
            else:
                work[row] = RowStep(buttons=input.buttons, mouse=input.mouse, scroll_wheel=input.scroll_wheel)
        frames = self.engine.step(work) if work else {}
        for row in work:
            world = self.worlds[row]
            assert world.seed_id is not None
            outcomes[row] = WaypointResult(frames=frames[row], index=world.index, seed_id=world.seed_id)
            world.index += 1
        return outcomes

    def reset(self, row: int) -> None:
        """Empty *row*: no world, no seed, index at zero. The next step on it applies whatever seed it carries."""
        if self.engine is not None:
            self.engine.reset_row(row)
        self.worlds[row] = _World()


# What world_engine installs, and the batched engine imports.
_ENGINE_PACKAGES = {"world_engine", "torch", "tensordict", "einops", "taehv"}


def _backend() -> Any:
    """Import the batched engine on first use.

    It needs torch and ``world_engine``, GPU-side dependencies installed in the
    model image, not on a machine that only imports this module to read the
    contract or run tests.
    """
    try:
        from waypoint_backend import BatchedEngine
    except ModuleNotFoundError as exc:
        if (exc.name or "").split(".")[0] not in _ENGINE_PACKAGES:
            raise
        raise MissingEngine(
            "world_engine is not installed in this image; rebuild it with `reactor build` "
            "or `reactor deploy`, which install requirements.txt"
        ) from exc
    return BatchedEngine
