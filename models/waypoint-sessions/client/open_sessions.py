# /// script
# requires-python = ">=3.10"
# dependencies = ["reactor-sdk>=1.14.0,<2", "pillow>=10.1"]
# ///
"""Open several Waypoint sessions on one deployment and report the frame rate each receives.

    REACTOR_API_KEY=rk_... uv run open_sessions.py your-org/waypoint --sessions 2

Each session gets its own seed image and walks forward, so each explores its
own world. The sessions start one second apart. An account can create at most
3 sessions back-to-back; at the default limit it can create one more about
every 6 seconds, and a refused session gets ``quota_exceeded`` with
``Retry-After``. To open more than 3 sessions, space them that far apart.
"""

from __future__ import annotations

import argparse
import asyncio
import io
import os
import sys
import time

from PIL import Image
from reactor_sdk import Reactor, ReactorStatus

COLOURS = [(40, 110, 200), (200, 90, 40), (60, 160, 80), (170, 60, 170)]


def seed_image(index: int) -> bytes:
    """A plain 1280x720 PNG in its own colour, so the worlds differ."""
    base = COLOURS[index % len(COLOURS)]
    image = Image.new("RGB", (1280, 720), base)
    sky = Image.new("RGB", (1280, 300), tuple(min(255, c + 60) for c in base))
    image.paste(sky, (0, 0))
    out = io.BytesIO()
    image.save(out, format="PNG")
    return out.getvalue()


class Session:
    """One client session and the arrival time of every frame it receives."""

    def __init__(self, index: int, model: str, api_key: str) -> None:
        self.index = index
        self.reactor = Reactor(model_name=model, api_key=api_key)
        self.arrivals: list[float] = []
        self.ready = asyncio.Event()

        @self.reactor.on_status(ReactorStatus.READY)
        def on_ready(status: object) -> None:
            self.ready.set()

        # Raw frames skip the NumPy conversion: the script only counts them.
        @self.reactor.track("main_video").on_raw_frame
        async def on_frame(*frame: object) -> None:
            self.arrivals.append(time.monotonic())

    async def start(self) -> None:
        await self.reactor.connect()
        await asyncio.wait_for(self.ready.wait(), timeout=300)
        seed = await self.reactor.upload_file(seed_image(self.index), name=f"seed-{self.index}.png")
        await self.reactor.send_command("set_image", {"image": seed})
        await self.reactor.send_command("set_action", {"action": "forward"})
        await self.reactor.send_command("set_mouse_x", {"mouse_x": 0.1 * (self.index + 1)})

    def report(self, since: float) -> str:
        frames = [t for t in self.arrivals if t >= since]
        if len(frames) < 2:
            return f"session {self.index}: {len(frames)} frames"
        span = frames[-1] - frames[0]
        gap = max(b - a for a, b in zip(frames, frames[1:]))
        fps = (len(frames) - 1) / span
        return f"session {self.index}: {fps:5.1f} fps, longest gap {1000 * gap:4.0f} ms"


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("model", help="your deployed model, as owner/name, for example your-org/waypoint")
    parser.add_argument("--sessions", type=int, default=2, help="sessions to open (default 2)")
    parser.add_argument("--seconds", type=float, default=20.0, help="how long to measure (default 20)")
    args = parser.parse_args()
    if "/" not in args.model:
        sys.exit(f"name the model as owner/name, for example your-org/{args.model}")
    api_key = os.environ.get("REACTOR_API_KEY")
    if not api_key:
        sys.exit("set REACTOR_API_KEY to an API key of the account that owns the model")

    sessions = [Session(i, args.model, api_key) for i in range(args.sessions)]
    try:
        starts = []
        for s in sessions:
            starts.append(asyncio.create_task(s.start()))
            await asyncio.sleep(1.0)
        await asyncio.gather(*starts)
        print(f"{args.sessions} sessions connected and seeded; waiting for every first frame")
        async def first_frames() -> None:
            while not all(s.arrivals for s in sessions):
                await asyncio.sleep(0.1)

        await asyncio.wait_for(first_frames(), timeout=120)
        await asyncio.sleep(3)  # let the streams settle
        since = time.monotonic()
        print(f"measuring for {args.seconds:.0f} s")
        await asyncio.sleep(args.seconds)
        for s in sessions:
            print(s.report(since))
    finally:
        await asyncio.gather(*(s.reactor.disconnect() for s in sessions), return_exceptions=True)


if __name__ == "__main__":
    asyncio.run(main())
