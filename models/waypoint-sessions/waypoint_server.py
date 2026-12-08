"""Waypoint 1.5, the model server: one engine shared by every session of an instance.

A thin adapter between the runtime's :class:`ModelServer` and the model half.
It loads :class:`WaypointModel` once and keeps one :class:`World` per session,
by slot. Before a step it puts that session's world on the engine, so each
session explores its own world while the weights stay loaded once.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path

from reactor_runtime import get_weights_path
from reactor_runtime.core import Health, HealthStatus
from reactor_runtime.model_server import ModelServer, ServerRequest

from waypoint_model import NotSeeded, WaypointInput, WaypointModel, WaypointResult, World

log = logging.getLogger(__name__)

REPORT_EVERY = 10.0  # seconds between the step-time lines in the log


class WaypointServer(ModelServer[WaypointInput, WaypointResult]):
    """Steps each session's own world on one engine."""

    def __init__(self) -> None:
        super().__init__()
        self.model = WaypointModel()
        # A slot maps to its parked world, or to None until its first step.
        self.worlds: dict[int, World | None] = {}
        self.current: int | None = None
        # The engine failure that left the GPU unusable, reported by health().
        self.broken: str | None = None
        self._since = time.monotonic()
        self._steps = 0
        self._busy = 0.0

    def load(self, config_path: Path | None) -> None:
        self.model.load(config_path, get_weights_path())
        self._since = time.monotonic()

    def session_opened(self, slot: int, generation: int) -> None:
        self.worlds[slot] = None
        log.info("session runtime %d opened (generation %d)", slot, generation)

    def session_closed(self, slot: int, generation: int) -> None:
        self.worlds.pop(slot, None)
        if self.current == slot:
            self.current = None
        log.info("session runtime %d closed (generation %d)", slot, generation)

    def step(self, requests: list[ServerRequest[WaypointInput]]) -> list[WaypointResult | Exception]:
        if self.broken is not None:
            raise RuntimeError(f"the engine failed and the model server is restarting: {self.broken}")
        start = time.monotonic()
        results: list[WaypointResult | Exception] = []
        for request in requests:
            try:
                self._use(request.slot)
                results.append(self.model.generate(request.payload))
            except NotSeeded as exc:
                results.append(exc)  # fails this session's request alone
            except Exception as exc:
                # A failure inside the engine, such as a CUDA error, leaves it
                # unusable for every session: report it so the deployment
                # restarts the model server.
                self.broken = repr(exc)
                raise
        self._report(start, time.monotonic())
        return results

    def health(self) -> Health:
        if self.broken is not None:
            return Health(HealthStatus.UNHEALTHY, self.broken)
        return Health.healthy()

    def _use(self, slot: int) -> None:
        """Put *slot*'s world on the engine, parking the world it holds."""
        if self.current == slot:
            return
        if self.current is not None:
            self.worlds[self.current] = self.model.save_world(self.worlds[self.current])
        world = self.worlds.get(slot)
        if world is None:
            self.model.reset()  # the session's first step starts from an empty world
        else:
            self.model.load_world(world)
        self.current = slot

    def _report(self, start: float, end: float) -> None:
        """Log the mean step time and the share of time the GPU was busy, every 10 seconds."""
        self._steps += 1
        self._busy += end - start
        window = end - self._since
        if window < REPORT_EVERY:
            return
        log.info(
            "%d steps in %.0f s: mean step %.1f ms, busy %.0f%%",
            self._steps,
            window,
            1000 * self._busy / self._steps,
            100 * self._busy / window,
        )
        self._since, self._steps, self._busy = end, 0, 0.0
