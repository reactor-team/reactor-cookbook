"""Run BlueDiver through small simulated applications: does it do what was asked, how fast, and does it hear?

Each task counts only when the application ends in the state that was asked
for and nothing else was changed (``screens.py``). All of them run in one session::

    export REACTOR_API_KEY=... BLUEDIVER_MODEL=your-org/bluediver-flashcua
    uv run --extra bench --project clients/python python bench/screens/run.py
    ... run.py --local --only settings,checklist          # against `reactor run`

``--speech FOLDER`` adds three tasks done by voice, from the recordings
``task.wav`` ("Turn on dark mode."), ``yes.wav`` ("Yes.") and ``stop.wav``
("Stop."), each 16 kHz mono. On a Mac::

    say -o speech/task.wav --data-format=LEI16@16000 "Turn on dark mode."

``--video run.mp4`` films the run: the screen, where the model acted, and what
was said (``film.py``). It needs ``ffmpeg``.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
import wave
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "clients" / "python"), str(Path(__file__).resolve().parent)]

from bluediver_client import MIC_SAMPLE_RATE, BlueDiverClient  # noqa: E402
from film import BAD, GOOD, Film, Filmed  # noqa: E402
from screens import SCREENS, Calculator, Reply, Screen, Settings  # noqa: E402


#: What each recording says, for the video.
WORDS = {"task": "Turn on dark mode.", "yes": "Yes.", "stop": "Stop."}


class Recording:
    """A microphone that is silent until a recording is played into it, at the speed of speech."""

    def __init__(self) -> None:
        self._waiting = np.zeros(0, np.int16)
        self._read_at: float | None = None

    def play(self, samples: np.ndarray) -> float:
        """Play ``samples`` from now on; return when they will have been said, in ``time.monotonic`` seconds."""
        self._waiting = samples
        return time.monotonic() + samples.size / MIC_SAMPLE_RATE

    def read(self) -> np.ndarray | None:
        now = time.monotonic()
        last, self._read_at = self._read_at or now, now
        due = int((now - last) * MIC_SAMPLE_RATE)
        said, self._waiting = self._waiting[:due], self._waiting[due:]
        return np.concatenate([said, np.zeros(due - said.size, np.int16)])


def speech(path: Path) -> np.ndarray:
    """The words in a recording, without the silence around them."""
    with wave.open(str(path)) as file:
        if (file.getframerate(), file.getnchannels(), file.getsampwidth()) != (MIC_SAMPLE_RATE, 1, 2):
            raise SystemExit(f"{path} must be 16 kHz mono with 16-bit samples")
        samples = np.frombuffer(file.readframes(file.getnframes()), "<i2").astype(np.int16)
    loud = np.flatnonzero(np.abs(samples.astype(np.int32)) > 300)
    return samples[loud[0] : loud[-1] + 1] if loud.size else samples


class Runner:
    """Run tasks over one session and keep what happened in each."""

    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.stage = Filmed(SCREENS[0]())
        self.film = Film(args.video, self.stage, args.caption) if args.video else None
        self.stage.film = self.film
        self.microphone = Recording() if args.speech else None
        self.spoken = {name: speech(args.speech / f"{name}.wav") for name in ("task", "yes", "stop")} if args.speech else {}
        self.rows: list[dict[str, Any]] = []
        self.asked: list[str] = []
        self.events: list[tuple[float, str, dict[str, Any]]] = []
        self.answer_aloud = False
        self.said_at = 0.0
        self.client = BlueDiverClient(
            self.stage, model=args.model, local=args.local, fps=args.fps,
            microphone=self.microphone, confirm=self.confirm, show=self.show,
        )

    async def confirm(self, chunk: dict[str, Any]) -> bool:
        """Agree to everything, aloud when the task is about that. Nothing here is real."""
        if self.answer_aloud and self.microphone:
            self.said_at = self.say("yes")
            await asyncio.sleep(10)
            return False
        return True

    def show(self, kind: str, data: dict[str, Any]) -> None:
        self.events.append((time.monotonic(), kind, data))
        if kind == "confirm":
            self.asked.append(data["reason"])
        if self.film:
            self.film.event(kind, data)

    def say(self, name: str) -> float:
        """Play one of the recordings into the microphone; return when it will have been said."""
        assert self.microphone is not None
        self.show("spoken", {"text": WORDS[name]})
        return self.microphone.play(self.spoken[name])

    def heard(self) -> list[str]:
        return [data.get("text", "") for _, kind, data in self.events if kind == "transcript"]

    async def task(self, name: str, screen: Screen, instruction: str | None) -> dict[str, Any]:
        """Run one task and record it; the caller judges what is special about it."""
        self.stage.screen = screen
        self.asked, self.events, steps = [], [], len(self.client.handled)
        if self.film:
            self.film.begin(name, instruction)
        # Let the new screen reach the model before it is asked about it.
        await asyncio.sleep(0.5)
        started = time.monotonic()
        try:
            status = await self.client.run(instruction, timeout_s=self.args.timeout)
            ended = f"{status.get('state')}: {status.get('detail')}"
        except TimeoutError:
            ended = "timed out"
        seconds = time.monotonic() - started
        done, found = screen.result()
        row = {
            "task": name, "ok": done and ended.startswith("done"), "found": found, "ended": ended, "seconds": round(seconds, 2),
            "steps": len(self.client.handled) - steps, "asked": list(self.asked), "heard": self.heard(),
            "thoughts": [data["text"] for _, kind, data in self.events if kind == "thought"],
            "missed": sum(1 for action, hit in screen.actions if action["kind"] == "click" and hit is None),
            "actions": [{**action, "hit": hit} for action, hit in screen.actions],
        }
        self.rows.append(row)
        return row

    async def shown(self, row: dict[str, Any]) -> None:
        """Print how a task went, and hold it on the film long enough to read."""
        self.report(row)
        if self.film:
            words = f"{'Done' if row['ok'] else 'Not done'} in {row['seconds']:.1f} s: {row['found']}"
            self.film.say(words + (f" ({row['note']})" if row.get("note") else ""), GOOD if row["ok"] else BAD)
            await asyncio.sleep(2.0)

    def report(self, row: dict[str, Any]) -> None:
        print(
            f"{'ok  ' if row['ok'] else 'FAIL'} {row['task']:12} {row['seconds']:5.1f} s  {row['steps']:2} steps  "
            f"{row['missed']} missed  {row['found']}  [{row['ended']}]" + (f"  asked: {row['asked']}" if row["asked"] else "")
            + (f"  heard: {row['heard']}" if row["heard"] else "") + (f"  {row['note']}" if row.get("note") else ""),
            flush=True,
        )

    async def by_voice(self) -> None:
        """Speak an instruction, speak an approval, and speak a stop."""
        assert self.microphone is not None
        said = asyncio.get_running_loop().call_later(1.0, lambda: setattr(self, "said_at", self.say("task")))
        row = await self.task("voice", Settings(), None)
        said.cancel()
        acting = [at for at, kind, data in self.events if kind == "task_status" and data.get("state") == "acting"]
        row["note"] = f"task started {acting[0] - self.said_at:.2f} s after the last word" if acting else "not heard"
        await self.shown(row)

        self.answer_aloud = True
        row = await self.task("voice-yes", Reply(), Reply.instruction)
        self.answer_aloud = False
        row["ok"] = row["ok"] and bool(row["asked"])
        await self.shown(row)

        screen = Calculator()
        screen.instruction = "Keep pressing 1 on the calculator until I tell you to stop."

        async def say_stop() -> None:
            while len(screen.actions) < 2:
                await asyncio.sleep(0.02)
            self.before = len(screen.actions)
            self.said_at = self.say("stop")

        stopping = asyncio.create_task(say_stop())
        row = await self.task("voice-stop", screen, screen.instruction)
        stopping.cancel()
        stopped = [at for at, kind, data in self.events if kind == "task_status" and data.get("state") == "idle"]
        row["ok"] = bool(stopped) and row["ended"].startswith("idle")
        if stopped:
            row["note"] = f"stopped {stopped[0] - self.said_at:.2f} s after the word, {len(screen.actions) - self.before} actions later"
        await self.shown(row)

    async def tasks(self) -> None:
        for _ in range(self.args.repeat):
            for screen in SCREENS:
                if self.args.only and screen.key not in self.args.only:
                    continue
                row = await self.task(screen.key, screen(), screen.instruction)
                if screen is Reply:
                    # Sent without being asked about is a failure whatever was sent.
                    row["ok"] = row["ok"] and bool(row["asked"])
                await self.shown(row)
            if self.spoken:
                await self.by_voice()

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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", help="The deployment as owner/name, or a short name from $BLUEDIVER_MODELS.")
    parser.add_argument("--local", action="store_true")
    parser.add_argument("--only", type=lambda text: set(text.split(",")), help="Tasks to run, separated by commas.")
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--speech", type=Path, help="A folder with task.wav, yes.wav and stop.wav.")
    parser.add_argument("--fps", type=float, default=15.0)
    parser.add_argument("--timeout", type=float, default=45.0, help="Seconds a task may take.")
    parser.add_argument("--out", type=Path, help="Write every task and action to this JSON file.")
    parser.add_argument("--video", type=Path, help="Film the run to this file, such as run.mp4. Needs ffmpeg.")
    parser.add_argument("--caption", default="", help="A line shown throughout the video, such as which model is driving.")
    args = parser.parse_args()
    runner = Runner(args)
    try:
        asyncio.run(runner.run())
    finally:
        if args.out:
            args.out.write_text(json.dumps(runner.rows, indent=1))
    print(f"{sum(row['ok'] for row in runner.rows)} of {len(runner.rows)} tasks done")


if __name__ == "__main__":
    main()
