"""Waypoint 1.5, the model server: every session's world stepped in one batch.

A thin adapter between the runtime's :class:`ModelServer` and the model half.
It loads :class:`WaypointModel` once, with one row per request a step can
take, and gives each session the row of its slot. A step hands the model every
waiting session's input at once, and the model steps those worlds in one
forward pass.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path

from reactor_runtime import get_weights_path
from reactor_runtime.core import Health, HealthStatus
from reactor_runtime.model_server import ModelServer, ServerRequest

from waypoint_model import WaypointInput, WaypointModel, WaypointResult

log = logging.getLogger(__name__)

REPORT_EVERY = 10.0  # seconds between the step-time lines in the log


class WaypointServer(ModelServer[WaypointInput, WaypointResult]):
    """Steps every session's own world, one row each, in one forward pass."""

    def __init__(self) -> None:
        super().__init__()
        self.model = WaypointModel()
        # The engine failure that left the GPU unusable, reported by health().
        self.broken: str | None = None
        self._since = time.monotonic()
        self._steps = 0
        self._requests = 0
        self._busy = 0.0

    def load(self, config_path: Path | None) -> None:
        """Load the weights once, with a row for each request a step can take (``max_batch``)."""
        self.model.load(config_path, get_weights_path(), rows=self.max_batch)
        self._since = time.monotonic()

    def session_opened(self, slot: int, generation: int) -> None:
        """Give the session its slot's row, with no world in it.

        Raises:
            ValueError: The slot has no row: the session count is above ``max_batch``.
        """
        if slot >= self.model.rows:
            raise ValueError(
                f"slot {slot} has no row: runtime.model_server.max_batch is {self.model.rows}, "
                "and model.resources.sessions.count must not be above it"
            )
        self.model.reset(slot)
        log.info("session runtime %d opened (generation %d)", slot, generation)

    def session_closed(self, slot: int, generation: int) -> None:
        """Empty the slot's row."""
        if slot < self.model.rows:
            self.model.reset(slot)
        log.info("session runtime %d closed (generation %d)", slot, generation)

    def step(self, requests: list[ServerRequest[WaypointInput]]) -> list[WaypointResult | Exception]:
        """Step every requesting session's world together; a request with no seed to start from fails alone."""
        if self.broken is not None:
            raise RuntimeError(f"the engine failed and the model server is restarting: {self.broken}")
        start = time.monotonic()
        try:
            outcomes = self.model.generate({request.slot: request.payload for request in requests})
        except Exception as exc:
            # A failure inside the engine, such as a CUDA error, leaves it
            # unusable for every session: report it so the deployment
            # restarts the model server.
            self.broken = repr(exc)
            raise
        self._report(len(requests), start, time.monotonic())
        return [outcomes[request.slot] for request in requests]

    def health(self) -> Health:
        if self.broken is not None:
            return Health(HealthStatus.UNHEALTHY, self.broken)
        return Health.healthy()

    def _report(self, requests: int, start: float, end: float) -> None:
        """Log the step rate, the sessions per step, and the share of time the GPU was busy, every 10 seconds."""
        self._steps += 1
        self._requests += requests
        self._busy += end - start
        window = end - self._since
        if window < REPORT_EVERY:
            return
        log.info(
            "%d steps in %.0f s: %.1f sessions per step, mean step %.1f ms, busy %.0f%%",
            self._steps,
            window,
            self._requests / self._steps,
            1000 * self._busy / self._steps,
            100 * self._busy / window,
        )
        self._since, self._steps, self._requests, self._busy = end, 0, 0, 0.0
