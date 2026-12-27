"""Measure the two waits a person feels: from asking to the first click, and from something appearing to the click on it.

Both are taken on drawn applications with other things to look at, not on a
blank screen, through the real loop: client, session, model.

**Asked to clicked.** One instruction that takes one click, such as "Open the
email from Priya Shah", on a fresh screen each time. The time runs from sending
the instruction to the client carrying out the first action.

**Appeared to clicked.** A task that watches an inbox for a notice and clicks
its Dismiss button. The time runs from the first frame that shows a notice to
the click on its button. It is taken twice: with the next notice appearing at
once, and with it appearing after a pause of one to three seconds, when the
pilot has nothing to do in between.

    export REACTOR_API_KEY=... BLUEDIVER_MODEL=your-org/bluediver-flashcua
    uv run --extra bench --project clients/python python bench/timing/run.py
    ... run.py --local --asks 5 --notices 5          # against `reactor run`
"""

from __future__ import annotations

import argparse
import asyncio
import json
import random
import statistics
import sys
import time
from pathlib import Path
from typing import Any

from PIL import ImageDraw

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "clients" / "python"), str(ROOT / "bench" / "screens")]

from bluediver_client import BlueDiverClient  # noqa: E402
from screens import GREY, INK, PAPER, Calculator, Checklist, Control, Mail, Reply, Screen, Settings, Stage, font  # noqa: E402

#: Instructions that take one click: the application, the words, and the control that click should land on.
ASKS: tuple[tuple[type[Screen], str, str], ...] = (
    (Mail, "Open the email from Priya Shah.", "Priya Shah"),
    (Settings, "Open the Sound page.", "Sound"),
    (Checklist, "Tick pasta on the shopping list.", "Pasta"),
    (Calculator, "Press 7 on the calculator.", "7"),
    (Mail, "Open the email from Billing.", "Billing"),
    (Settings, "Open the Network page.", "Network"),
    (Checklist, "Tick butter on the shopping list.", "Butter"),
    (Reply, "Click in the message field.", "Message"),
    (Mail, "Open the email from Nora Lind.", "Nora Lind"),
    (Settings, "Open the Appearance page.", "Appearance"),
    (Checklist, "Tick salt on the shopping list.", "Salt"),
    (Calculator, "Press 4 on the calculator.", "4"),
)

WATCH = (
    "A notice will appear over this window from time to time. Each time one appears, click its Dismiss button. "
    "Do nothing else, and keep watching until told to stop."
)


class Notices(Mail):
    """An inbox over which a notice appears, in a different place each time, and goes when its button is clicked.

    Args:
        pause: The least and most seconds between one notice going and the next appearing.

    Attributes:
        reactions: For each notice dismissed, when a frame first showed it and
            when its button was clicked, in ``time.monotonic`` seconds.
    """

    key, title = "notices", "Inbox"
    instruction = WATCH
    places = ((300, 210), (650, 330), (430, 480), (690, 190), (250, 400), (610, 520))
    size = (330, 124)

    def __init__(self, pause: tuple[float, float] = (0.0, 0.0), seed: int = 0) -> None:
        super().__init__()
        self.pause = pause
        self.place: tuple[int, int] | None = None
        self.shown = 0
        self.reactions: list[tuple[float, float]] = []
        self._random = random.Random(seed)
        self._shown_at = 0.0
        self._due = time.monotonic() + self._random.uniform(*pause)

    def grab(self) -> Any:
        if self.place is None and time.monotonic() >= self._due:
            self.place = self._random.choice([place for place in self.places if place != self.place])
            self.shown += 1
            self._shown_at = time.monotonic()
        return super().grab()

    def controls(self) -> list[Control]:
        controls = super().controls()
        if self.place is not None:
            left, top = self.place
            width, height = self.size
            controls.append(Control("notice", (left, top, width, height), "notice"))
            controls.append(Control("Dismiss", (left + width - 108, top + height - 44, 92, 30), "primary", "Dismiss"))
        return controls

    def clicked(self, name: str) -> None:
        if name == "Dismiss":
            self.reactions.append((self._shown_at, time.monotonic()))
            self.place = None
            self._due = time.monotonic() + self._random.uniform(*self.pause)
        elif name != "notice":
            super().clicked(name)

    def _draw_control(self, draw: ImageDraw.ImageDraw, control: Control, caret: bool) -> None:
        if control.kind != "notice":
            return super()._draw_control(draw, control, caret)
        left, top, width, height = control.box
        draw.rounded_rectangle((left + 3, top + 4, left + width + 3, top + height + 4), 10, (170, 174, 184))
        draw.rounded_rectangle((left, top, left + width, top + height), 10, PAPER, (150, 150, 158))
        draw.text((left + 18, top + 16), f"Sync finished ({self.shown})", INK, font(15))
        draw.text((left + 18, top + 44), "Your mailboxes are up to date.", GREY, font(13))


class Timed(Stage):
    """A stage that notes when each action was carried out."""

    def __init__(self, screen: Screen) -> None:
        super().__init__(screen)
        self.acted_at: list[float] = []

    def act(self, action: dict[str, Any]) -> None:
        self.acted_at.append(time.monotonic())
        super().act(action)


def summary(milliseconds: list[float]) -> str:
    """The middle, the slow end and the worst of some times."""
    ordered = sorted(milliseconds)
    return (
        f"median {statistics.median(ordered):.0f} ms, p90 {ordered[min(len(ordered) - 1, int(len(ordered) * 0.9))]:.0f} ms, "
        f"range {ordered[0]:.0f} to {ordered[-1]:.0f} ms"
    )


class Runner:
    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.stage = Timed(Mail())
        self.thoughts: list[str] = []
        self.waits: list[int] = []
        self.client = BlueDiverClient(self.stage, model=args.model, local=args.local, fps=args.fps, show=self.show)
        self.report: dict[str, Any] = {}

    def show(self, kind: str, data: dict[str, Any]) -> None:
        if kind == "thought":
            self.thoughts.append(data["text"])
        elif kind == "wait":
            self.waits.append(data["ms"])

    async def show_screen(self, screen: Screen) -> None:
        """Put a screen up and let it reach the model before anything is asked about it."""
        self.stage.screen = screen
        self.stage.acted_at = []
        self.thoughts, self.waits = [], []
        await asyncio.sleep(0.7)

    async def end_task(self, task: asyncio.Task[Any]) -> None:
        """Stop the task if it is still running, and wait for it to be over."""
        if not task.done():
            try:
                await self.client.reactor.send_command("stop", {})
            except Exception:  # noqa: BLE001 - it ended by itself between the check and the command
                pass
        try:
            await task
        except TimeoutError:
            pass

    async def asked_to_clicked(self) -> None:
        rows = []
        for trial in range(self.args.asks):
            kind, instruction, wanted = ASKS[trial % len(ASKS)]
            screen = kind()
            await self.show_screen(screen)
            asked = time.monotonic()
            task = asyncio.create_task(self.client.run(instruction, timeout_s=20))
            while not self.stage.acted_at and not task.done():
                await asyncio.sleep(0.002)
            await self.end_task(task)
            if not self.stage.acted_at:
                rows.append({"instruction": instruction, "ms": None, "hit": None})
                print(f"  no action        {instruction}", flush=True)
                continue
            action, hit = screen.actions[0]
            row = {
                "instruction": instruction, "ms": round((self.stage.acted_at[0] - asked) * 1000), "kind": action["kind"],
                "hit": hit, "right": hit == wanted, "reasoning_chars": len(self.thoughts[0]) if self.thoughts else 0,
            }
            rows.append(row)
            print(f"  {row['ms']:5} ms  {'ok  ' if row['right'] else 'MISS'}  {row['reasoning_chars']:4} chars of reasoning  {instruction}", flush=True)
        times = [row["ms"] for row in rows if row["ms"] is not None]
        self.report["asked_to_clicked"] = rows
        if times:
            print(f"asked to clicked: {summary(times)}; {sum(1 for r in rows if r.get('right'))} of {len(rows)} on the right control")

    async def appeared_to_clicked(self, name: str, pause: tuple[float, float]) -> None:
        screen = Notices(pause)
        await self.show_screen(screen)
        task = asyncio.create_task(self.client.run(WATCH, timeout_s=self.args.timeout))
        while len(screen.reactions) < self.args.notices and not task.done():
            await asyncio.sleep(0.02)
        await self.end_task(task)
        times = [round((clicked - shown) * 1000) for shown, clicked in screen.reactions]
        waits = list(self.waits)
        strays = [hit for action, hit in screen.actions if action["kind"] == "click" and hit != "Dismiss"]
        self.report[name] = {
            "pause_s": pause, "ms": times, "notices_shown": screen.shown, "waits_ms": waits, "other_clicks": strays,
            "reasoning_steps": len(self.thoughts), "actions": len(screen.actions),
        }
        if times:
            print(f"appeared to clicked, {name}: {summary(times)}; {len(times)} of {screen.shown} notices dismissed")
        else:
            print(f"appeared to clicked, {name}: no notice was dismissed of {screen.shown} shown")
        print(f"  in between: {len(waits)} waits" + (f" of {min(waits)} to {max(waits)} ms" if waits else "")
              + f", {len(strays)} clicks elsewhere, {len(self.thoughts)} steps with reasoning, {len(screen.actions)} clicks and keys in all", flush=True)

    async def run(self) -> None:
        async with self.client:
            await self.asked_to_clicked()
            await self.appeared_to_clicked("at once", (0.0, 0.0))
            await self.appeared_to_clicked("after a pause", (1.0, 3.0))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", help="The deployment as owner/name, or a short name from $BLUEDIVER_MODELS.")
    parser.add_argument("--local", action="store_true")
    parser.add_argument("--asks", type=int, default=24, help="How many one-click instructions to time.")
    parser.add_argument("--notices", type=int, default=20, help="How many notices to time in each of the two runs.")
    parser.add_argument("--fps", type=float, default=15.0)
    parser.add_argument("--timeout", type=float, default=120.0, help="Seconds each notice run may take.")
    parser.add_argument("--out", type=Path, help="Write every time and what was done to this JSON file.")
    args = parser.parse_args()
    runner = Runner(args)
    try:
        asyncio.run(runner.run())
    finally:
        if args.out:
            args.out.write_text(json.dumps(runner.report, indent=1))


if __name__ == "__main__":
    main()
