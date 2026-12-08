"""Waypoint 1.5, the application half, serving one session per session runtime.

The :class:`ReactorApp` the runtime drives. It owns ``process_input`` and
``process_output`` and the commands. Under ``self.engine`` it holds a
:class:`ModelClient` to the instance's model server (``waypoint_server.py``),
which holds the model half from ``waypoint_model.py`` for every session. The two files meet on two
dataclasses: the app builds a :class:`WaypointInput` from the client's state,
and reads a :class:`WaypointResult` back. ``waypoint_types.py`` declares what
the client sees.
"""

from __future__ import annotations

import asyncio
import io
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
from reactor_runtime import (
    ApplicationError,
    ClientInfo,
    CommandError,
    InputField,
    ReactorApp,
    StepOutcome,
    TrackPayload,
    UploadedFile,
    connected,
    event,
    get_logger,
    session_ended,
    session_started,
)
from reactor_runtime.model_server import ModelClient, ResetRequired

from waypoint_model import WaypointInput, WaypointResult
from waypoint_types import WaypointOutput, WaypointState, WaypointStatus

logger = get_logger(__name__)

WIDTH, HEIGHT = 1280, 720

class Waypoint(ReactorApp):
    """An explorable world seeded from an uploaded frame and driven by controls."""

    state: WaypointState

    def load(self, config_path: Path | None) -> None:
        """Connect to the instance's model server, which holds the model half.

        A lost model server ends this session runtime, and the deployment
        starts it again.
        """
        self.engine: ModelClient[WaypointInput, WaypointResult] = ModelClient.connect(
            on_lost=self.crash
        )
        self.progress_interval = 50
        self.last_index = -1

    # -- the step -------------------------------------------------------------

    async def process_input(self) -> WaypointInput:
        """Refuse while paused or before a seed; otherwise say what the model gets."""
        if self.state.paused:
            raise ApplicationError("paused")
        if self.state._seed is None:
            raise ApplicationError("no seed image")
        # The seed rides on the step input only when the model has not applied
        # this id yet; the step result reports which id the model holds.
        new_seed = self.state._seed_id != self.state._applied_seed_id
        return WaypointInput(
            buttons=self.state.button_set(),
            mouse=(self.state.mouse_x, self.state.mouse_y),
            scroll_wheel=self.state.scroll_wheel,
            seed=self.state._seed if new_seed else None,
            seed_id=self.state._seed_id,
        )

    def generate(self, input: WaypointInput) -> WaypointResult:
        """One step of the world. The model server does the work."""
        return self.engine.step(input)

    async def process_output(self, outcome: StepOutcome) -> WaypointOutput | None:
        """Tag the frames with their step and report progress on a cadence."""
        if isinstance(outcome.error, ResetRequired):
            # The model server holds no world for this session: a reset that did
            # not finish dropped it. Start a new world from the seed on the next
            # step, as the reset command does.
            await asyncio.to_thread(self.engine.reset)
            self.state._applied_seed_id = None
            return None
        if outcome.error is not None:
            # Anything else ends the session: NotSeeded would be a bug in this
            # file, since process_input() refuses a step without a seed; a GPU
            # failure is not something a reset repairs, and the model server
            # reports itself unhealthy so the deployment restarts it; and a lost
            # or timed-out model server leaves no world to serve. Re-raising
            # ends the session with an error rather than a dead world.
            raise outcome.error
        result: WaypointResult = outcome.result
        self.state._applied_seed_id = result.seed_id
        self.last_index = result.index
        if result.index % self.progress_interval == 0:
            await self.send(WaypointStatus.of(self.state, result.index))
        metadata = [{"step": result.index}] * result.frames.shape[0]
        return WaypointOutput(main_video=TrackPayload(result.frames, metadata=metadata))

    # -- commands and hooks ---------------------------------------------------

    @event(
        name="set_image",
        description=(
            "Upload the seed frame. The next step starts a new world from it. "
            "PNG or JPEG; the image is fitted to 1280x720. Replies with and "
            "broadcasts `waypoint_status`. Fails with "
            "`unsupported_media` when the upload is not an image, or "
            "`undecodable_image` when it cannot be decoded."
        ),
    )
    async def set_image(
        self, image: UploadedFile = InputField(description="The seed frame.", moderate=True)
    ) -> WaypointStatus:
        """Decode and fit the upload off the loop, then make it the seed."""
        if not image.mime_type.startswith("image/"):
            raise CommandError("unsupported_media", f"{image.name} is not an image.")
        try:
            decoded = await asyncio.to_thread(_decode, image.data)
        except UNDECODABLE as exc:
            raise CommandError("undecodable_image", "The file is not a decodable image.") from exc
        seed = await asyncio.to_thread(_fit, decoded)
        self.state._seed = seed
        self.state._seed_id += 1
        self.output.flush()
        logger.info("seed accepted", name=image.name, seed_id=self.state._seed_id)
        status = WaypointStatus.of(self.state, -1)
        await self.send(status)
        return status

    @event(
        name="reset",
        description=(
            "Restart the world from the current seed frame. Replies with and "
            "broadcasts `waypoint_status`."
        ),
    )
    async def reset(self) -> WaypointStatus:
        """Forget the world. The next step sends the seed again."""
        await asyncio.to_thread(self.engine.reset)
        self.state._applied_seed_id = None
        self.output.flush()
        self.last_index = -1
        status = WaypointStatus.of(self.state, -1)
        await self.send(status)
        return status

    @session_started
    def on_session_started(self) -> None:
        """A new session starts from an empty world on the model server."""
        self.engine.reset()

    @connected
    async def on_connect(self, client: ClientInfo) -> None:
        """Hand a joining client the current snapshot."""
        await client.send(WaypointStatus.of(self.state, self.last_index))

    @session_ended
    def on_session_ended(self) -> None:
        """Clear the playout. The next session's start resets its world on the model server."""
        self.output.flush()
        self.last_index = -1


# What Pillow raises for bytes it cannot decode: not an image, truncated or
# corrupt data, or an image too large to decode safely. Anything else is a
# fault, and reaches the client as an internal error.
UNDECODABLE = (OSError, ValueError, Image.DecompressionBombError)


def _decode(data: bytes) -> Image.Image:
    """Decode an upload to RGB, honouring its EXIF orientation."""
    return ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert("RGB")


def _fit(image: Image.Image) -> np.ndarray:
    """Fit a decoded image to the world's size."""
    return np.asarray(ImageOps.fit(image, (WIDTH, HEIGHT)), dtype=np.uint8)
