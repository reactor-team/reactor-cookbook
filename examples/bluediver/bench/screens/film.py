"""Film a run of the simulated applications: the screen, where the model acted, and what was said.

The picture is the application as the model was sent it, with a pointer and a
ring drawn where each action landed. A strip under it names the task and says
what is happening: the model's own note on each action, a question it had to
ask, what was spoken to it, what it heard, and how the task ended. Needs
``ffmpeg`` on the path.
"""

from __future__ import annotations

import asyncio
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

from computers import to_pixels
from screens import HEIGHT, WIDTH, Stage, font

FPS = 20
STRIP = 112
RING_S = 0.5
DARK, PALE, DIM, GOOD, BAD, MARK = (22, 22, 26), (240, 240, 244), (150, 150, 160), (60, 200, 110), (240, 90, 80), (255, 150, 30)


class Film:
    """Write a video of a :class:`screens.Stage` while a run goes on.

    Args:
        path: The video file to write, such as ``run.mp4``.
        stage: The stage being run.
        caption: A line shown throughout, such as which model is driving.
    """

    def __init__(self, path: Path, stage: Stage, caption: str = "") -> None:
        if shutil.which("ffmpeg") is None:
            raise SystemExit("--video needs ffmpeg on the path")
        self.stage = stage
        self.caption = caption
        self.task = ""
        self.line = ""
        self.colour = PALE
        self._pointer: tuple[int, int] | None = None
        self._clicked_at = 0.0
        self._frames = 0
        self._started = time.monotonic()
        self._encoder = subprocess.Popen(
            ["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{WIDTH}x{HEIGHT + STRIP}",
             "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", str(path)],
            stdin=subprocess.PIPE,
        )

    def begin(self, name: str, instruction: str | None) -> None:
        """A task starts."""
        self.task = f"{name}: {instruction}" if instruction else f"{name}: the instruction is spoken"
        self.say("")
        self._pointer = None

    def say(self, line: str, colour: tuple[int, int, int] = PALE) -> None:
        """Show ``line`` under the picture until the next one."""
        self.line, self.colour = line, colour

    def acted(self, action: dict[str, Any]) -> None:
        """An action ran: move the pointer there, or say what was typed or pressed."""
        if "x" in action:
            self._pointer = (to_pixels(action.get("x2", action["x"]), WIDTH), to_pixels(action.get("y2", action["y"]), HEIGHT))
            self._clicked_at = time.monotonic()
        elif action["kind"] == "type":
            self.say(f"Model types: {action['text']!r}")
        elif action["kind"] == "key":
            self.say(f"Model presses: {action['keys']}")

    def event(self, kind: str, data: dict[str, Any]) -> None:
        """Say what the client reported, in the words a viewer needs."""
        if kind == "note" and data.get("text"):
            self.say(f"Model: {data['text']}")
        elif kind == "confirm":
            self.say(f"The client asks first, because {data['reason']}", MARK)
        elif kind == "spoken":
            self.say(f"The user says: “{data['text']}”", MARK)
        elif kind == "hearing":
            self.say(f"The model is hearing: \u201c{data.get('text', '')}\u201d", MARK)
        elif kind == "transcript":
            self.say(f"The model heard: “{data.get('text', '')}”", MARK)
        elif kind == "paused":
            self.say("Paused: the user is speaking", MARK)

    async def roll(self) -> None:
        """Write frames at a steady rate until cancelled."""
        while True:
            due = int((time.monotonic() - self._started) * FPS) + 1
            if due > self._frames:
                frame = self._frame().tobytes()
                for _ in range(due - self._frames):
                    self._encoder.stdin.write(frame)  # type: ignore[union-attr]
                self._frames = due
            await asyncio.sleep(1 / FPS)

    def close(self) -> None:
        """Finish the file."""
        self._encoder.stdin.close()  # type: ignore[union-attr]
        self._encoder.wait()

    def _frame(self) -> np.ndarray:
        image = Image.new("RGB", (WIDTH, HEIGHT + STRIP), DARK)
        image.paste(Image.fromarray(self.stage.grab()), (0, 0))
        draw = ImageDraw.Draw(image)
        if self._pointer is not None:
            x, y = self._pointer
            age = time.monotonic() - self._clicked_at
            if age < RING_S:
                radius = 10 + 26 * age / RING_S
                draw.ellipse((x - radius, y - radius, x + radius, y + radius), outline=MARK, width=4)
            draw.polygon(((x, y), (x, y + 20), (x + 5, y + 15), (x + 9, y + 24), (x + 12, y + 22), (x + 8, y + 14), (x + 15, y + 14)), (0, 0, 0), (255, 255, 255))
        draw.text((24, HEIGHT + 14), self.task, PALE, font(20))
        draw.text((24, HEIGHT + 48), self.line, self.colour, font(20))
        draw.text((24, HEIGHT + 84), self.caption, DIM, font(15))
        draw.text((WIDTH - 24, HEIGHT + 84), f"{time.monotonic() - self._started:5.1f} s", DIM, font(15), anchor="ra")
        return np.asarray(image)



class Filmed(Stage):
    """A stage that tells a :class:`Film` about each action carried out."""

    film: Film | None = None

    def act(self, action: dict[str, Any]) -> None:
        super().act(action)
        if self.film is not None:
            self.film.acted(action)
