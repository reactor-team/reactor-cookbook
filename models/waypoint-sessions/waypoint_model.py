"""Waypoint 1.5, the model half.

Plain Python around the upstream ``world_engine`` package. Nothing in this file
knows about clients, tracks, commands, or the runtime's loop, and nothing here
imports ``reactor_runtime``. :class:`WaypointModel` has three methods: ``load``
puts the weights on the GPU, ``generate`` runs one step, ``reset`` returns to
the default state. The application half (``waypoint.py``) constructs it, calls
``load`` once, and calls ``generate`` once per step.

The step input and the step result are the contract between the two halves.
Both are plain dataclasses the two files agree on; the runtime never reads
their fields.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from waypoint_assets import WaypointConfig, WaypointWeights


@dataclass(frozen=True)
class WaypointInput:
    """What one step needs.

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
    """What one step produced.

    Attributes:
        frames: The frames this step generated, uint8 ``(4, H, W, 3)``, on the CPU.
        index: The model's own count of this step within the current world,
            starting at 0 after a seed is applied.
        seed_id: The id of the seed the world was started from. The application
            reads it to know which seed the model holds.
    """

    frames: np.ndarray
    index: int
    seed_id: int


@dataclass
class World:
    """One world, parked off the engine while another world steps.

    The engine holds one world at a time: its KV cache, its frame counter, and
    the autoencoder's streaming decoder. A model that serves several sessions
    keeps one :class:`World` per session and moves it on and off the engine
    with :meth:`WaypointModel.save_world` and :meth:`WaypointModel.load_world`.
    The tensors stay on the GPU.

    Attributes:
        kv: Each attention layer's cache and its written mask.
        frozen: Whether the cache takes new frames.
        frame_ts: The engine's frame counter.
        decoder: The autoencoder's streaming decoder, with the frames it holds.
        seed_id: The seed this world was started from, or ``None``.
        index: The next step's index within this world.
    """

    kv: list[tuple[Any, Any]]
    frozen: bool
    frame_ts: Any
    decoder: Any
    seed_id: int | None
    index: int


class MissingEngine(RuntimeError):
    """The image has no ``world_engine``: it was built without requirements.txt."""


class NotSeeded(Exception):  # noqa: N818 (the model's own error, named for the state)
    """The model holds no world to step and the step input carries no seed to start one."""


class WaypointModel:
    """Waypoint 1.5 behind ``load`` / ``generate`` / ``reset``.

    Holds the engine, the id of the seed it applied, and its step index. The
    engine's KV cache is the world; ``reset`` clears it and forgets the seed,
    so the next ``generate`` applies whatever seed its input carries.
    """

    def __init__(self) -> None:
        self.engine: Any = None
        self.seed_id: int | None = None
        self.index = 0

    def load(self, config_path: Path | None, weights_root: Path) -> None:
        """Construct the engine on the GPU and warm up its compiled kernels.

        Reads ``quant``, ``device``, and ``warmup_steps`` from the YAML at
        *config_path*. The heavy imports happen here, so the module imports on
        a machine without a GPU. Every file comes from the weights folder,
        including the autoencoder the checkpoint's config names.

        Args:
            config_path: The file ``runtime.config`` in ``reactor.yaml`` names,
                or ``None`` for the defaults.
            weights_root: The folder ``prepare_weights.py`` builds.

        Raises:
            MissingWeights: A file the engine reads is not in *weights_root*.
        """
        weights = WaypointWeights.at(weights_root)
        config = WaypointConfig.read(config_path)
        _, world_engine_cls, _ = _backend()
        self.engine = world_engine_cls(
            str(weights.checkpoint),
            quant=config.quant,
            device=config.device,
            # The checkpoint names its autoencoder by a Hugging Face id; read
            # the copy in the weights folder instead.
            model_config_overrides={"ae_uri": str(weights.autoencoder)},
        )
        self.reset()
        self._warmup(config.warmup_steps)

    def generate(self, input: WaypointInput) -> WaypointResult:
        """Run one step of the world.

        Applies ``input.seed`` first when ``input.seed_id`` is not the seed this
        model last applied: the cache is cleared and the seed frame becomes the
        world's first frame. Then generates four frames from the controls. The
        result reports the seed the world holds, so the application knows when
        to send the next one.

        Args:
            input: The controls and the seed for this step.

        Returns:
            The four frames and the step's index within the current world.

        Raises:
            NotSeeded: A new world is asked for and the step carries no seed.
            RuntimeError: ``load`` has not run.
        """
        if self.engine is None:
            raise RuntimeError("load() has not run")
        torch, _, ctrl_input = _backend()

        if input.seed_id != self.seed_id:
            if input.seed is None:
                raise NotSeeded("no seed frame to start a world from")
            self.engine.reset()
            seed_x4 = torch.from_numpy(np.repeat(input.seed[None], 4, axis=0))
            self.engine.append_frame(seed_x4)
            self.seed_id = input.seed_id
            self.index = 0

        ctrl = ctrl_input(
            button=set(input.buttons), mouse=input.mouse, scroll_wheel=input.scroll_wheel
        )
        with torch.no_grad():
            frames = self.engine.gen_frame(ctrl=ctrl).cpu().numpy()
        index = self.index
        self.index += 1
        return WaypointResult(frames=frames, index=index, seed_id=input.seed_id)

    def reset(self) -> None:
        """Return to the default state: no world, no seed, index at zero."""
        if self.engine is not None:
            self.engine.reset()
        self.seed_id = None
        self.index = 0

    def save_world(self, into: World | None = None) -> World:
        """Copy the engine's world out, into *into*'s tensors when given.

        Reusing a parked world's tensors keeps a step from allocating a new
        cache. Pair it with :meth:`load_world` for the world that steps next.
        """
        if self.engine is None:
            raise RuntimeError("load() has not run")
        torch, _, _ = _backend()
        cache = self.engine.kv_cache
        with torch.inference_mode():
            if into is None:
                into = World(
                    kv=[(torch.empty_like(layer.kv), torch.empty_like(layer.written)) for layer in cache.layers],
                    frozen=True,
                    frame_ts=torch.empty_like(self.engine.frame_ts),
                    decoder=None,
                    seed_id=None,
                    index=0,
                )
            for layer, (kv, written) in zip(cache.layers, into.kv):
                kv.copy_(layer.kv)
                written.copy_(layer.written)
            into.frame_ts.copy_(self.engine.frame_ts)
        into.frozen = cache._is_frozen
        into.decoder = self.engine.vae.streaming_ae_model
        into.seed_id = self.seed_id
        into.index = self.index
        return into

    def load_world(self, world: World) -> None:
        """Put *world* on the engine, so the next :meth:`generate` steps it."""
        if self.engine is None:
            raise RuntimeError("load() has not run")
        torch, _, _ = _backend()
        cache = self.engine.kv_cache
        with torch.inference_mode():
            for layer, (kv, written) in zip(cache.layers, world.kv):
                layer.kv.copy_(kv)
                layer.written.copy_(written)
            self.engine.frame_ts.copy_(world.frame_ts)
        cache._is_frozen = world.frozen
        self.engine.vae.streaming_ae_model = world.decoder
        self.seed_id = world.seed_id
        self.index = world.index

    def _warmup(self, steps: int) -> None:
        """Run *steps* idle steps so the compiled kernels are built before a client waits."""
        if steps <= 0:
            return
        torch, _, ctrl_input = _backend()

        with torch.no_grad():
            for _ in range(steps):
                self.engine.gen_frame(ctrl=ctrl_input())
        self.engine.reset()


def _backend() -> tuple[Any, Any, Any]:
    """Import torch and the engine on first use.

    Both are GPU-side dependencies installed in the model image, not on a
    machine that only imports this module to read the contract or run tests.
    """
    try:
        import torch  # type: ignore[ty:unresolved-import]  # installed in the image only
        from world_engine import CtrlInput, WorldEngine  # type: ignore[ty:unresolved-import]  # same
    except ImportError as exc:
        raise MissingEngine(
            "world_engine is not installed in this image; rebuild it with `reactor build` "
            "or `reactor deploy`, which install requirements.txt"
        ) from exc
    return torch, WorldEngine, CtrlInput
