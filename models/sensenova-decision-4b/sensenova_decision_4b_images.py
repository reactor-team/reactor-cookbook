"""Keep the last few seconds of the camera as an evenly sampled clip."""

from collections import deque
import math

import numpy as np
from PIL import Image

from sensenova_decision_4b_model import VideoClip

CLIP_FRAMES = 16
MIN_CLIP_FRAMES = 4
# The model's own video limits: 131,072 pixels a frame, on a grid of 32.
FRAME_PIXELS = 131_072
GRID = 32
# A longer step back in time means the sender's clock restarted. A shorter one is a late frame.
CLOCK_RESTART_US = 1_000_000
ASPECT_TOLERANCE = 0.05
_NOBODY = object()


def clip_frame_size(width: int, height: int) -> tuple[int, int]:
    """Fill the pixel budget at the camera's shape, whatever resolution arrives."""
    scale = math.sqrt(FRAME_PIXELS / (width * height))
    wide, high = (max(GRID, int(side * scale) // GRID * GRID) for side in (width, height))
    # Raising a thin picture's short side to the grid can pass the budget. Only the long side gives.
    if wide >= high:
        return min(wide, FRAME_PIXELS // high // GRID * GRID), high
    return wide, min(high, FRAME_PIXELS // wide // GRID * GRID)


class VideoWindow:
    """At most CLIP_FRAMES samples from the last `seconds` of one connection's frames.

    A sender is a connection id, not a camera. If a connection republishes or reconnects under the
    same id, the runtime gives no sign of it, so the window can mix frames from before and after.
    """

    def __init__(self, seconds: float, received: int) -> None:
        self._span_us = round(seconds * 1_000_000)
        self._interval_us = self._span_us // CLIP_FRAMES
        self._received = received
        self._sender: object = _NOBODY
        self._clear()

    @property
    def sender_unknown(self) -> bool:
        """Whether the newest frame came without a sender, which keeps the window empty."""
        return self._sender is None

    @property
    def source_id(self) -> int | None:
        """The connection that sent the newest frame. None before the first one, or if unknown."""
        return None if self._sender is _NOBODY else self._sender

    def _clear(self) -> None:
        self._samples: deque[tuple[int, np.ndarray]] = deque(maxlen=CLIP_FRAMES)
        self._changed = False
        self._newest_us: int | None = None
        self._due_us = 0
        self._captured = True
        self._size = (0, 0)
        self._aspect = 0.0

    def extend(self, frames: list, received: int, now: float) -> bool:
        """Take the track's queued frames, oldest first, and say if the sender changed.

        Each entry is a frame and its sender. `received` is the track's running frame count and
        `now` is the time of this read in seconds. Frames from two senders never share a window.
        A sender of None is unknown. Two unknown senders look the same, so those frames empty the
        window and never enter it.
        """
        if received < self._received:
            # The track restarted, so its frames don't follow the ones held here.
            self._clear()
        self._received = received
        sender_changed = False
        for index, (frame, sender) in enumerate(frames):
            if sender != self._sender:
                sender_changed |= self._sender is not _NOBODY
                self._sender = sender
                self._clear()
            if sender is None:
                continue
            if frame.capture_time_us is not None:
                self._add(frame.data, frame.capture_time_us, captured=True)
            elif index == len(frames) - 1:
                # Nothing says when the queued frames before this one were taken, so they are left
                # out. This one gets the time it was read, which is later than its capture.
                self._add(frame.data, round(now * 1_000_000), captured=False)
        return sender_changed

    def _add(self, frame: np.ndarray, time_us: int, *, captured: bool) -> None:
        height, width = frame.shape[:2]
        aspect = width / height
        if self._newest_us is not None and (
            captured != self._captured
            or time_us < self._newest_us - CLOCK_RESTART_US
            or abs(aspect / self._aspect - 1) > ASPECT_TOLERANCE
        ):
            self._clear()
        if self._newest_us is None:
            self._captured, self._aspect = captured, aspect
            self._size = clip_frame_size(width, height)
            self._due_us = time_us
        elif time_us <= self._newest_us:
            return
        self._newest_us = time_us
        if time_us < self._due_us:
            return

        self._due_us += self._interval_us
        if self._due_us <= time_us:
            self._due_us = time_us + self._interval_us
        while self._samples and self._samples[0][0] <= time_us - self._span_us:
            self._samples.popleft()
        image = Image.fromarray(frame).resize(self._size, Image.Resampling.BICUBIC)
        self._samples.append((time_us, np.asarray(image)))
        self._changed = True

    def take(self) -> VideoClip | None:
        """Return the clip if it has enough samples and one is new since the last call."""
        if not self._changed or len(self._samples) < MIN_CLIP_FRAMES:
            return None
        self._changed = False
        times, frames = zip(*self._samples)
        return VideoClip(
            frames=frames,
            timestamps=tuple((time - times[0]) / 1_000_000 for time in times),
            # Nothing after the last frame has been seen, so the clip ends there.
            duration=(times[-1] - times[0]) / 1_000_000,
            start_us=times[0] if self._captured else None,
            end_us=times[-1] if self._captured else None,
        )
