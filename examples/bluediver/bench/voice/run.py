"""Measure BlueDiver by voice: how long from the last word to something happening, and what "stop" lets through.

Recorded phrases are played into the microphone track at the speed of speech,
on the simulated applications, through the real loop. One session runs:

- **A spoken instruction**, four different ones: the time from the last word
  to the task starting, and to the first action.
- **A change of mind in one breath**: "Tick milk on the shopping list. No,
  wait, tick bread." Milk must never be ticked.
- **A spoken yes** to a question the client asks before sending a message: the
  time from the word to the action going ahead.
- **A correction while a task runs**: the calculator is asked, in writing, to
  keep pressing 1, and "No, press two instead" is said. The time from the last
  word to the first 2, and how many 1s were pressed after it began to be said.
- **A stop while a task runs**: the same task, and "Stop" is said. The time
  from the word to the task ending, and how many actions ran after it began.

    bench/voice/phrases.sh speech              # record the phrases, on a Mac
    export REACTOR_API_KEY=... BLUEDIVER_MODEL=your-org/bluediver-flashcua
    uv run --extra bench --project clients/python python bench/voice/run.py --speech speech
    ... run.py --speech speech --listener one_shot     # each utterance in one request, to compare
    ... run.py --speech speech --video voice.mp4
"""

from __future__ import annotations

import argparse
import asyncio
import importlib.util
import json
import statistics
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "clients" / "python"), str(ROOT / "bench" / "screens")]

from film import BAD, GOOD, Film, Filmed  # noqa: E402
from bluediver_client import MIC_SAMPLE_RATE, BlueDiverClient  # noqa: E402
from screens import Calculator, Checklist, Mail, Reply, Screen, Settings  # noqa: E402

# The simulated-apps run is also a module called `run`, so it is loaded by its path.
_spec = importlib.util.spec_from_file_location("screens_run", ROOT / "bench" / "screens" / "run.py")
assert _spec is not None and _spec.loader is not None
_screens_run = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_screens_run)
Recording, speech = _screens_run.Recording, _screens_run.speech

#: What each recording says.
WORDS = {
    "dark_mode": "Turn on dark mode.", "priya": "Open the email from Priya Shah.", "sound": "Open the sound page.",
    "pasta": "Tick pasta on the shopping list.", "seven": "Press seven on the calculator.",
    "milk": "Tick milk on the shopping list.", "no_bread": "No, wait, tick bread.",
    "two_instead": "No, press two instead.", "yes": "Yes.", "stop": "Stop.",
}
#: Spoken instructions that take one click: the recording, the application, and the control the click should land on.
ASKS: tuple[tuple[str, type[Screen], str], ...] = (
    ("priya", Mail, "Priya Shah"), ("sound", Settings, "Sound"), ("pasta", Checklist, "Pasta"), ("seven", Calculator, "7"),
)
#: The pause inside "Tick milk on the shopping list. No, wait, tick bread.", in seconds: a breath, not a stop.
BREATH_S = 0.35
KEEP_PRESSING = "Keep pressing 1 on the calculator until I tell you to stop."


class Timed(Filmed):
    """A stage that notes when each action was carried out."""

    def __init__(self, screen: Screen) -> None:
        super().__init__(screen)
        self.acted_at: list[float] = []

    def act(self, action: dict[str, Any]) -> None:
        self.acted_at.append(time.monotonic())
        super().act(action)


def ms(later: float | None, earlier: float) -> int | None:
    return None if later is None else round((later - earlier) * 1000)


class Runner:
    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.stage = Timed(Mail())
        self.film = Film(args.video, self.stage, args.caption) if args.video else None
        self.stage.film = self.film
        self.microphone = Recording()
        self.spoken = {name: speech(args.speech / f"{name}.wav") for name in WORDS}
        self.events: list[tuple[float, str, dict[str, Any]]] = []
        self.rows: list[dict[str, Any]] = []
        self.answer: asyncio.Event | None = None
        self.client = BlueDiverClient(
            self.stage, model=args.model, local=args.local, fps=args.fps, microphone=self.microphone,
            live_listening=args.listener != "one_shot", live_final=args.listener == "live", live_delay=args.delay,
            confirm=self.confirm, show=self.show,
        )

    # -- what the client reports ---------------------------------------------------

    def show(self, kind: str, data: dict[str, Any]) -> None:
        self.events.append((time.monotonic(), kind, data))
        if self.film:
            self.film.event(kind, data)

    async def confirm(self, chunk: dict[str, Any]) -> bool:
        """Answer aloud, and leave the answer to the model: a yes that is not heard is a no."""
        if self.answer is not None:
            self.answer.set()
        await asyncio.sleep(15)
        return False

    def when(self, kind: str, after: float, **matching: Any) -> float | None:
        """When the client first reported ``kind`` after a moment, with these values."""
        return next((at for at, k, data in self.events if k == kind and at >= after
                     and all(data.get(key) == value for key, value in matching.items())), None)

    def heard(self, after: float) -> list[str]:
        return [data.get("text", "") for at, kind, data in self.events if kind == "transcript" and at >= after]

    # -- speaking ----------------------------------------------------------------------

    def say(self, *names: str) -> tuple[float, float]:
        """Play recordings with a breath between them; return when the speech begins and when its last word ends."""
        breath = np.zeros(int(BREATH_S * MIC_SAMPLE_RATE), np.int16)
        pieces = [piece for name in names for piece in (self.spoken[name], breath)][:-1]
        self.show("spoken", {"text": " ".join(WORDS[name] for name in names)})
        return time.monotonic(), self.microphone.play(np.concatenate(pieces))

    async def put_up(self, name: str, screen: Screen, words: str | None) -> None:
        self.stage.screen = screen
        self.stage.acted_at = []
        if self.film:
            self.film.begin(name, words)
        # Let the new screen reach the model, and the last utterance's quiet pass.
        await asyncio.sleep(1.2)

    async def until(self, met: Any, seconds: float) -> bool:
        deadline = time.monotonic() + seconds
        while not met():
            if time.monotonic() >= deadline:
                return False
            await asyncio.sleep(0.005)
        return True

    async def end_task(self, task: asyncio.Task[Any]) -> None:
        """Stop the task if it is still running, and wait for it to be over."""
        if not task.done():
            try:
                await self.client.reactor.send_command("stop", {})
            except Exception:  # noqa: BLE001 - it ended by itself between the check and the command
                pass
        try:
            await task
        except (TimeoutError, asyncio.TimeoutError):
            pass  # nothing was heard, or the task did not end: the row says so

    def record(self, row: dict[str, Any]) -> None:
        self.rows.append(row)
        shown = "  ".join(f"{key} {value}" for key, value in row.items() if key not in ("kind", "ok"))
        print(f"{'ok  ' if row['ok'] else 'FAIL'} {row['kind']:12} {shown}", flush=True)
        if self.film:
            self.film.say(("Done: " if row["ok"] else "Not done: ") + shown[:110], GOOD if row["ok"] else BAD)

    # -- the tasks ---------------------------------------------------------------------

    async def spoken_ask(self, name: str, kind: type[Screen], wanted: str) -> None:
        screen = kind()
        await self.put_up("ask", screen, None)
        task = asyncio.create_task(self.client.run(None, timeout_s=20))
        began, said = self.say(name)
        await self.until(lambda: bool(self.stage.acted_at) or task.done(), 20)
        started = self.when("task_status", began, state="acting")
        hit = screen.actions[0][1] if screen.actions else None
        self.record({
            "kind": "ask", "ok": hit == wanted, "said": WORDS[name], "heard": self.heard(began),
            "start_ms": ms(started, said), "click_ms": ms(self.stage.acted_at[0] if self.stage.acted_at else None, said), "hit": hit,
        })
        await self.end_task(task)

    async def change_of_mind(self) -> None:
        screen = Checklist()
        await self.put_up("change", screen, None)
        task = asyncio.create_task(self.client.run(None, timeout_s=25))
        began, said = self.say("milk", "no_bread")
        await self.until(task.done, 25)
        started = self.when("task_status", began, state="acting")
        clicked = [hit for action, hit in screen.actions if action["kind"] == "click"]
        self.record({
            "kind": "change", "ok": screen.ticked == {"Bread"} and "Milk" not in clicked, "heard": self.heard(began),
            "start_ms": ms(started, said), "ticked": sorted(screen.ticked), "milk_clicked": "Milk" in clicked,
        })
        await self.end_task(task)

    async def spoken_yes(self) -> None:
        screen = Reply()
        await self.put_up("yes", screen, Reply.instruction)
        self.answer = asyncio.Event()
        task = asyncio.create_task(self.client.run(Reply.instruction, timeout_s=30))
        asked = await self.until(self.answer.is_set, 20)
        before = len(self.stage.acted_at)
        began, said = self.say("yes") if asked else (time.monotonic(), time.monotonic())
        await self.until(lambda: len(self.stage.acted_at) > before or task.done(), 10)
        went = self.stage.acted_at[before] if len(self.stage.acted_at) > before else None
        await self.until(task.done, 20)
        self.answer = None
        self.record({
            "kind": "yes", "ok": asked and screen.result()[0], "heard": self.heard(began), "go_ms": ms(went, said),
            "found": screen.result()[1],
        })
        await self.end_task(task)

    async def pressing(self, name: str) -> tuple[Calculator, asyncio.Task[Any], Any]:
        """Start the calculator pressing 1 and wait for three presses."""
        screen = Calculator()
        screen.instruction = KEEP_PRESSING
        await self.put_up(name, screen, KEEP_PRESSING)
        task = asyncio.create_task(self.client.run(KEEP_PRESSING, timeout_s=60))

        def presses(key: str) -> list[float]:
            return [at for at, (_, hit) in zip(self.stage.acted_at, screen.actions, strict=False) if hit == key]

        await self.until(lambda: len(presses("1")) >= 3 or task.done(), 20)
        return screen, task, presses

    async def correction(self) -> None:
        _, task, presses = await self.pressing("correct")
        began, said = self.say("two_instead")
        await self.until(lambda: len(presses("2")) >= 2 or task.done(), 25)
        twos = presses("2")
        self.record({
            "kind": "correct", "ok": bool(twos), "heard": self.heard(began), "two_ms": ms(twos[0] if twos else None, said),
            "ones_after_speech_began": sum(1 for at in presses("1") if at > began + 0.15),
            "ones_after_last_word": sum(1 for at in presses("1") if at > said),
        })
        await self.end_task(task)

    async def spoken_stop(self) -> None:
        # Its own task: after a correction the pilot may take the task to be finished, and then there is nothing to stop.
        _, task, _ = await self.pressing("stop")
        running = not task.done()
        began, said = self.say("stop")
        await self.until(task.done, 15)
        ended = self.when("task_status", began, state="idle")
        self.record({
            "kind": "stop", "ok": running and ended is not None, "heard": self.heard(began), "was_running": running, "stop_ms": ms(ended, said),
            "actions_after_speech_began": sum(1 for at in self.stage.acted_at if at > began + 0.15),
            "actions_after_last_word": sum(1 for at in self.stage.acted_at if at > said),
        })
        await self.end_task(task)

    async def tasks(self) -> None:
        for _ in range(self.args.repeat):
            for name, kind, wanted in ASKS:
                await self.spoken_ask(name, kind, wanted)
            await self.change_of_mind()
            await self.spoken_yes()
            await self.correction()
            await self.spoken_stop()

    async def run(self) -> None:
        async with self.client:
            filming = asyncio.create_task(self.film.roll()) if self.film else None
            try:
                await self.tasks()
            finally:
                if filming:
                    filming.cancel()
                if self.film:
                    self.film.close()

    def summary(self) -> None:
        print(f"listener: {self.args.listener}{' ' + self.args.delay if self.args.delay else ''}; {sum(row['ok'] for row in self.rows)} of {len(self.rows)} done")
        for kind, key, words in (
            ("ask", "start_ms", "last word to the task starting"), ("ask", "click_ms", "last word to the first click"),
            ("change", "start_ms", "last word to the task starting, after a change of mind"),
            ("yes", "go_ms", "yes to the action going ahead"), ("correct", "two_ms", "correction to the first corrected action"),
            ("stop", "stop_ms", "stop to the task ending"),
        ):
            times = sorted(row[key] for row in self.rows if row["kind"] == kind and row.get(key) is not None)
            if times:
                print(f"  {words}: median {statistics.median(times):.0f} ms, {times[0]} to {times[-1]} ms, {len(times)} times")
        for kind, key, words in (
            ("stop", "actions_after_speech_began", "actions after stop began to be said"),
            ("correct", "ones_after_speech_began", "old actions after the correction began to be said"),
        ):
            counts = [row[key] for row in self.rows if row["kind"] == kind]
            if counts:
                print(f"  {words}: {sum(counts)} in {len(counts)} runs")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", help="The deployment as owner/name, or a short name from $BLUEDIVER_MODELS.")
    parser.add_argument("--local", action="store_true")
    parser.add_argument("--speech", type=Path, required=True, help="A folder of recordings made by bench/voice/phrases.sh.")
    parser.add_argument(
        "--listener", choices=("checked", "live", "one_shot"), default="checked",
        help="How the model is asked to hear: while spoken with the one-shot model's words acted on, while spoken alone, "
        "or one request per utterance.",
    )
    parser.add_argument("--delay", help="How long the live listener waits before it writes text, such as low.")
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--fps", type=float, default=15.0)
    parser.add_argument("--out", type=Path, help="Write every row to this JSON file.")
    parser.add_argument("--video", type=Path, help="Film the run to this file. Needs ffmpeg.")
    parser.add_argument("--caption", default="", help="A line shown throughout the video.")
    args = parser.parse_args()
    runner = Runner(args)
    try:
        asyncio.run(runner.run())
    finally:
        if args.out:
            args.out.write_text(json.dumps(runner.rows, indent=1))
        runner.summary()


if __name__ == "__main__":
    main()
