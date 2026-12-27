"""A headless client for BlueDiver: publish the screen, run the actions, echo each chunk.

Implement :class:`Computer` for the machine to drive (``computers.py`` has one
for the local desktop and a synthetic one that needs no permissions), then::

    async with BlueDiverClient(computer) as client:
        status = await client.run("Open the calculator and add 2 and 2")

The loop is the model's contract, and the order matters:

1. Publish the screen at a steady rate. Every frame is stamped with
   ``reactor_sdk.time_micros()``, the clock the model compares stamps on.
   A ``wait`` action ends early when the screen changes, so the model, which
   waits when it has nothing to do, sees the change at once.
2. On each ``actions`` chunk: ask for confirmation if the model flagged it or a
   rule in ``confirm_rules.json`` matches; run the actions in order; then read
   the clock once, publish a frame with that stamp, and echo the chunk with
   ``set_executed_json`` carrying the same stamp as ``observation_time_us``.
   The model acts next only on a frame captured at or after it, so it never
   pairs the echo with a picture of the screen from before the actions ran.
3. Stop when ``task_status`` leaves ``acting``.

The user stays in charge: a chunk is cut short the moment the pointer is not
where the client left it or the user starts to speak, long before the words are
known, and :meth:`Computer.release` runs when a task ends,
on any error, and on exit.
"""

from __future__ import annotations

import asyncio
import json
import logging
import math
import os
import re
import time
from collections import deque
from collections.abc import Awaitable, Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

import numpy as np
from reactor_sdk import LOCAL_API_URL, Reactor, ReactorStatus, time_micros

log = logging.getLogger("bluediver")

MODEL_ENV = "BLUEDIVER_MODEL"
MODELS_ENV = "BLUEDIVER_MODELS"
MIC_SAMPLE_RATE = 16_000
RULES_PATH = Path(__file__).resolve().parents[2] / "shared" / "confirm_rules.json"
_DEPLOYMENT = re.compile(r"[^/\s=]+/[^/\s=]+")
#: How much of the text typed just before is read together with what comes next.
#: The longest thing the rules look for is a one-line command.
TYPED_TAIL_CHARS = 1000
#: The action kinds that move the pointer or press keys, as opposed to the ones
#: the client shows or waits on.
INPUT_KINDS = frozenset({"click", "move", "drag", "scroll", "type", "key"})

#: Speech is sound at least this loud, as RMS of full scale, for this many
#: seconds. It is over when its words arrive, or this long after the last sound
#: when none do: the noise had no words in it.
SPEECH_LEVEL = 0.01
SPEECH_ONSET_S = 0.12
SPEECH_GAP_S = 0.25
SPEECH_WORDS_S = 3.0

#: A `wait` ends early when the screen changes. Frames are compared as a grid
#: of mean brightness this many cells a side, and a cell has changed when it
#: differs by more than this. A cell that changed more than once in the last
#: `MOVING_S` seconds, such as a video or a blinking cursor, is not counted.
WATCH_SIDE = 32
WATCH_TOLERANCE = 2.0
MOVING_S = 1.2

Confirm = Callable[[dict[str, Any]], Awaitable[bool]]
Show = Callable[[str, dict[str, Any]], None]


class Computer(Protocol):
    """The machine the model drives."""

    def grab(self) -> np.ndarray:
        """The screen now, RGB uint8 ``(H, W, 3)``. Every call returns the same size."""

    def act(self, action: dict[str, Any]) -> None:
        """Carry out one ``click``, ``move``, ``drag``, ``scroll``, ``type`` or ``key``
        action. Coordinates are 0 to 1000 across the frame :meth:`grab` returns."""

    def disturbed(self) -> bool:
        """Whether the user has moved the pointer since the last action or call."""

    def context(self) -> dict[str, str]:
        """The frontmost ``app`` and ``window``, or an empty dict when unknown."""

    def release(self) -> None:
        """Let go of every key and button. Must be safe to call at any time."""


@runtime_checkable
class NamingComputer(Protocol):
    """A computer that can say what a control is really called."""

    def control_name(self, x: int, y: int) -> str | None:
        """The name of the control at a point, 0 to 1000 across the frame, or ``None``."""


@runtime_checkable
class GuardedComputer(Protocol):
    """Desktop integrations can bind approval to a particular focused control."""

    def approval_target(self) -> object | None:
        """A stable identity, or None when the target cannot be verified."""

    def act_approved(self, action: dict[str, Any], target: object) -> None:
        """Run only while the target identified before approval still has focus."""


class Microphone(Protocol):
    """A source of speech: mono int16 samples at 16 kHz."""

    def read(self) -> np.ndarray | None:
        """The samples captured since the last call, or ``None`` when there are none."""


async def deny(chunk: dict[str, Any]) -> bool:
    """Refuse every chunk that needs confirmation: the default with no one to ask."""
    return False


def log_event(kind: str, data: dict[str, Any]) -> None:
    """Log what a full client would draw: notes, text, marks, the transcript."""
    log.info("%s %s", kind, json.dumps(data, ensure_ascii=False))


def configured_models(environment: Mapping[str, str] = os.environ) -> dict[str, str]:
    """The deployments to choose from, by short name. The first is the default.

    ``BLUEDIVER_MODELS`` lists them, such as
    ``flashcua=your-org/bluediver-flashcua,holo4=your-org/bluediver``. Without
    it, ``BLUEDIVER_MODEL`` names the one there is.
    """
    models: dict[str, str] = {}
    for entry in filter(None, (part.strip() for part in environment.get(MODELS_ENV, "").split(","))):
        name, found, deployment = (part.strip() for part in entry.partition("="))
        if not found or not name or not _DEPLOYMENT.fullmatch(deployment) or name in models:
            raise ValueError(f"Write {MODELS_ENV} as name=owner/name,name=owner/name; got {entry!r}")
        models[name] = deployment
    if not models and environment.get(MODEL_ENV):
        models[environment[MODEL_ENV]] = environment[MODEL_ENV]
    return models


class ConfirmRules:
    """The rules that force a confirmation whatever the model flagged.

    Attributes:
        typed: Patterns that typed text must not match unconfirmed.
        keys: Keys that must not be pressed unconfirmed, whatever is held with them.
        combos: Key combinations that must not be pressed unconfirmed.
        click_names: Patterns for the real names of controls that must not be
            clicked unconfirmed.
    """

    def __init__(self, path: Path = RULES_PATH) -> None:
        data = json.loads(Path(path).read_text())
        self.typed = [re.compile(pattern, re.IGNORECASE) for pattern in data["typed_text"]]
        self.keys = {normalize_keys(key) for key in data["keys"]}
        self.combos = {normalize_keys(combo) for combo in data["key_combos"]}
        self.click_names = [re.compile(pattern, re.IGNORECASE) for pattern in data["click_names"]]

    def match(
        self,
        actions: Sequence[dict[str, Any]],
        typed_before: str = "",
        name_at: Callable[[int, int], str | None] = lambda x, y: None,
    ) -> str | None:
        """Return why the chunk needs confirmation, or ``None`` when no rule matches.

        Args:
            actions: The chunk's actions.
            typed_before: The end of the text typed before this chunk. A long
                text arrives in pieces, and a command split over two of them
                is still that command. Clicks and keys in between do not clear
                it, because they may leave the cursor where it was.
            name_at: The real name of the control at a point, from the system
                and not from the model, or ``None`` when it has none to give.
        """
        for action in actions:
            if action["kind"] == "type":
                text = typed_before + action["text"]
                for pattern in self.typed:
                    # On its own too: joined to other text, a word can lose its edge.
                    if pattern.search(action["text"]) or any(
                        match.end() > len(typed_before) for match in pattern.finditer(text)
                    ):
                        return f"it types text matching {pattern.pattern!r}"
                typed_before = text[-TYPED_TAIL_CHARS:]
            elif action["kind"] == "key":
                combo = normalize_keys(action["keys"])
                # Some keyboards label the backward delete key "Backspace".
                parts = combo.split("+")
                protected = [*sorted(set(parts[:-1])), "delete" if parts[-1] == "backspace" else parts[-1]]
                if "+".join(protected) in self.combos or not self.keys.isdisjoint(parts):
                    return f"it presses {action['keys']}"
            elif action["kind"] == "click":
                name = name_at(action["x"], action["y"])
                if name and any(pattern.search(name) for pattern in self.click_names):
                    return f"it clicks {name!r}"
        return None


def typed_tail(before: str, actions: Sequence[dict[str, Any]]) -> str:
    """The end of all the text typed so far, for the rules to read the next piece with."""
    return (before + "".join(action["text"] for action in actions if action["kind"] == "type"))[-TYPED_TAIL_CHARS:]


def whole_numbers(value: Any) -> Any:
    """Turn the whole floats in a message back into integers.

    A hosted session delivers every number in a message as a float, and the
    model takes an echo only when its ``step`` is an integer.
    """
    if isinstance(value, dict):
        return {key: whole_numbers(item) for key, item in value.items()}
    if isinstance(value, list):
        return [whole_numbers(item) for item in value]
    return int(value) if isinstance(value, float) and value.is_integer() else value


def signature(frame: np.ndarray) -> np.ndarray:
    """Reduce a frame to a small grid of mean brightness, for telling two frames apart."""
    height, width = frame.shape[:2]
    rows = np.linspace(0, height, WATCH_SIDE + 1, dtype=int)
    cols = np.linspace(0, width, WATCH_SIDE + 1, dtype=int)
    grey = frame.mean(axis=2, dtype=np.float32)
    sums = np.add.reduceat(np.add.reduceat(grey, rows[:-1], axis=0), cols[:-1], axis=1)
    return sums / (np.diff(rows)[:, None] * np.diff(cols)[None, :])


def normalize_keys(combo: str) -> str:
    """Put a key combination in one spelling: lowercase, modifiers sorted, ``cmd`` for the command key."""
    names = {"command": "cmd", "meta": "cmd", "win": "cmd", "control": "ctrl", "option": "alt", "enter": "return"}
    parts = [names.get(part, part) for part in (p.strip().lower() for p in combo.split("+")) if part]
    return "+".join([*sorted(parts[:-1]), *parts[-1:]])


class SpeechOnset:
    """Notice that the user has started to speak, before anyone knows what they say."""

    def __init__(self) -> None:
        self._loud_s = 0.0
        self._loud_at = -math.inf
        self._speaking = False

    def feed(self, samples: np.ndarray) -> bool:
        """Take the next microphone samples; return whether they began speech."""
        now = time.monotonic()
        if float(np.sqrt(np.mean(np.square(samples.astype(np.float32) / 32768.0)))) < SPEECH_LEVEL:
            if now - self._loud_at > SPEECH_GAP_S:
                self._loud_s = 0.0
            return False
        self._loud_s += samples.size / MIC_SAMPLE_RATE
        self._loud_at = now
        if self.speaking or self._loud_s < SPEECH_ONSET_S:
            return False
        self._speaking = True
        return True

    @property
    def speaking(self) -> bool:
        """Whether speech has begun and its words have not arrived yet."""
        return self._speaking and time.monotonic() - self._loud_at < SPEECH_WORDS_S

    def settled(self) -> None:
        """The words have arrived."""
        self._speaking = False
        self._loud_s = 0.0


class BlueDiverClient:
    """One session with a BlueDiver model, driving one computer.

    Use it as an async context manager, then call :meth:`run` once per task.

    Args:
        computer: The machine to drive.
        model: The deployment, as ``owner/name`` or by its short name in
            ``BLUEDIVER_MODELS``. Defaults to the first of those, or to
            ``BLUEDIVER_MODEL``.
        local: Connect to a runtime started with ``reactor run`` on this machine
            instead of the Reactor API. No API key is needed and any name works.
        microphone: A source of speech, or ``None`` to instruct in writing only.
        live_listening: ``False`` asks the model to transcribe each utterance
            once it has ended, not while it is spoken: slower, and cheaper.
        live_final: ``True`` asks the model to act on the live listener's own
            final text, without the one-shot listener's check.
        live_delay: How long the live listener waits before it writes text,
            such as ``low``; ``None`` leaves the deployment's own setting.
        confirm: Asked before a chunk that needs confirmation runs.
        show: Called with what a full client would draw.
        fps: Frames published per second.
        resume_after_s: How long the pointer must be still, after the user
            took it, before the model is asked to act again.
    """

    def __init__(
        self,
        computer: Computer,
        *,
        model: str | None = None,
        api_url: str | None = None,
        local: bool = False,
        microphone: Microphone | None = None,
        live_listening: bool = True,
        live_delay: str | None = None,
        live_final: bool = False,
        confirm: Confirm = deny,
        show: Show = log_event,
        rules: ConfirmRules | None = None,
        fps: float = 10.0,
        resume_after_s: float = 1.0,
        connect_timeout_s: float = 900.0,
    ) -> None:
        # A short name from BLUEDIVER_MODELS, a deployment in full, or the default.
        models = {} if model and "/" in model else configured_models()
        model = models.get(model, model) if model else next(iter(models.values()), "bluediver" if local else "")
        if not local:
            if "/" not in model:
                raise ValueError(
                    f"Name the model as owner/name in {MODEL_ENV} or --model, or by a short name listed in "
                    f"{MODELS_ENV} ({', '.join(models) or 'it lists none'}); got {model!r}"
                )
            if not os.environ.get("REACTOR_API_KEY"):
                raise RuntimeError("Set REACTOR_API_KEY to a key with access to this model")
        self.computer = computer
        self.microphone = microphone
        self.live_listening = live_listening
        self.live_delay = live_delay
        self.live_final = live_final
        self.confirm = confirm
        self.show = show
        self.rules = rules or ConfirmRules()
        self.tick_s = 1.0 / fps
        self._seen: deque[np.ndarray] = deque(maxlen=max(2, round(MOVING_S * fps)))
        self._echoed_screen: np.ndarray | None = None
        self.resume_after_s = resume_after_s
        self.connect_timeout_s = connect_timeout_s
        self.reactor = Reactor(
            model,
            api_key=None if local else os.environ["REACTOR_API_KEY"],
            api_url=LOCAL_API_URL if local else (api_url or os.environ.get("REACTOR_API_URL") or "https://api.reactor.inc"),
            local=local,
        )
        #: Each chunk handled, as ``(step, outcome)``, for a caller that measures.
        self.handled: list[tuple[int, str]] = []
        self._screen: Any = None
        self._mic: Any = None
        self._messages: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
        self._pump: asyncio.Task[None] | None = None
        self._context: dict[str, str] | None = None
        self._speech = SpeechOnset()
        self._ended_task: int | None = None
        self._denied_steps: set[int] = set()
        self._typed = ""

    # -- session ------------------------------------------------------------------

    async def __aenter__(self) -> BlueDiverClient:  # noqa: PYI034 - Python 3.10
        loop = asyncio.get_running_loop()
        ready = asyncio.Event()

        @self.reactor.on_status
        def on_status(status: str) -> None:
            if status == ReactorStatus.READY:
                loop.call_soon_threadsafe(ready.set)

        @self.reactor.on_message
        def on_message(message: Any) -> None:
            if isinstance(message, dict) and isinstance(message.get("type"), str):
                loop.call_soon_threadsafe(self._receive, whole_numbers(message))

        try:
            await asyncio.wait_for(self.reactor.connect(), self.connect_timeout_s)
            await asyncio.wait_for(ready.wait(), self.connect_timeout_s)
            self._screen = await self.reactor.publish_track("screen")
            if self.microphone is not None:
                self._mic = await self.reactor.publish_track("mic")
                if not self.live_listening:
                    await self.reactor.send_command("set_live_listening", {"live_listening": False})
                if self.live_final:
                    await self.reactor.send_command("set_live_final", {"live_final": True})
                if self.live_delay:
                    await self.reactor.send_command("set_live_delay", {"live_delay": self.live_delay})
            else:
                await self.reactor.send_command("set_listening", {"listening": False})
            self._pump = asyncio.create_task(self._publish())
            return self
        except BaseException:
            await self.reactor.disconnect()
            raise

    async def __aexit__(self, exc_type: object, exc: BaseException | None, tb: object) -> None:
        try:
            if self._pump is not None:
                self._pump.cancel()
                await asyncio.gather(self._pump, return_exceptions=True)
            self._release(exc)
        finally:
            await self.reactor.disconnect()

    def _receive(self, message: dict[str, Any]) -> None:
        data = message.get("data") or {}
        # A veto or stop already received must win even when the queue
        # consumer has not yet reached that message.
        if message["type"] == "task_status" and data.get("state") != "acting":
            self._ended_task = data.get("task")
        if message["type"] == "approval" and data.get("approved") is not True:
            self._denied_steps.add(data.get("step"))
        if message["type"] == "transcript" and data.get("partial"):
            # Still speaking: the words so far are shown, and the pause for speech stands.
            self.show("hearing", data)
            return
        if message["type"] == "transcript":
            self._speech.settled()
        self._messages.put_nowait(message)

    def _release(self, exc: BaseException | None) -> None:
        """``computer.release()``; a failure to release never hides the error ``exc``."""
        try:
            self.computer.release()
        except Exception:
            if exc is None:
                raise
            log.exception("release() failed while stopping on %r", exc)

    # -- publishing ---------------------------------------------------------------

    async def _publish(self) -> None:
        """Publish the screen, the microphone, and the desktop's context until cancelled."""
        loop = asyncio.get_running_loop()
        deadline = loop.time()
        while True:
            self._push_frame(time_micros())
            if self._mic is not None and self.microphone is not None:
                samples = self.microphone.read()
                if samples is not None and samples.size:
                    self._mic.push_frame(np.ascontiguousarray(samples, np.int16), sample_rate=MIC_SAMPLE_RATE)
                    if self._speech.feed(samples):
                        self.show("listening", {})
            context = self.computer.context()
            if context != self._context:
                self._context = context
                await self.reactor.send_command("set_desktop_json", {"desktop_json": json.dumps(context)})
            deadline = max(deadline + self.tick_s, loop.time())
            await asyncio.sleep(max(0.0, deadline - loop.time()))

    def _push_frame(self, stamp: int) -> None:
        frame = np.ascontiguousarray(self.computer.grab())
        self._seen.append(signature(frame))
        self._screen.push_frame(frame, capture_time_us=stamp)

    async def _wait(self, seconds: float) -> None:
        """Wait as the model asked, but no longer than until the screen changes.

        The model waits when it has nothing to do, and would otherwise learn of
        a change only when the wait is over. The screen is compared with how it
        was at the last echo, not at the start of the wait: the model chose to
        wait from a frame of about then, and what has appeared since is news to it.
        """
        loop = asyncio.get_running_loop()
        deadline = loop.time() + seconds
        if not self._seen:
            await asyncio.sleep(seconds)
            return
        before = self._echoed_screen if self._echoed_screen is not None else self._seen[-1]
        while True:
            seen = list(self._seen)
            turns = sum((np.abs(a - b) > WATCH_TOLERANCE).astype(np.int8) for a, b in zip(seen, seen[1:], strict=False))
            if ((np.abs(seen[-1] - before) > WATCH_TOLERANCE) & ~(np.asarray(turns) > 1)).any():
                return
            if (left := deadline - loop.time()) <= 0:
                return
            await asyncio.sleep(min(self.tick_s, left))

    # -- one task -----------------------------------------------------------------

    async def run(self, instruction: str | None = None, *, timeout_s: float = 600.0) -> dict[str, Any]:
        """Run one task to its end and return the final ``task_status``.

        Args:
            instruction: What to do. ``None`` waits for a spoken instruction,
                which needs a microphone.
            timeout_s: Seconds after which the task is stopped.

        Raises:
            TimeoutError: The task did not finish in time; it was stopped.
        """
        if instruction is None and self.microphone is None:
            raise ValueError("Give an instruction, or a microphone to speak one into")
        try:
            if instruction is not None:
                await self.reactor.send_command("instruct", {"text": instruction})
            return await asyncio.wait_for(self._until_finished(), timeout_s)
        except asyncio.TimeoutError:
            await self.reactor.send_command("stop", {})
            raise TimeoutError(f"the task did not finish in {timeout_s:.0f} s; stopped") from None
        finally:
            self._release(None)

    async def _until_finished(self) -> dict[str, Any]:
        started = False
        task = None
        while True:
            message = await self._messages.get()
            kind, data = message["type"], message.get("data") or {}
            if kind == "actions":
                # One still queued when its task was stopped must not run in the next.
                if started and data.get("task") == task and task != self._ended_task:
                    await self._handle(data)
            elif kind == "transcript":
                self.show("transcript", data)
            elif kind == "task_status":
                self.show("task_status", data)
                if data.get("state") == "acting":
                    started, task = True, data.get("task")
                elif started:
                    return data

    async def _handle(self, chunk: dict[str, Any]) -> None:
        """Confirm if needed, run the chunk's actions in order, then echo it."""
        actions = chunk["actions"]
        if chunk.get("note"):
            self.show("note", {"text": chunk["note"]})
        if chunk.get("thought"):
            self.show("thought", {"step": chunk["step"], "text": chunk["thought"]})
        outcome = "ok"
        reason = "the model flagged it" if chunk.get("confirm") else self._rule_for(actions)
        target = None
        if reason is not None:
            if isinstance(self.computer, GuardedComputer):
                target = self.computer.approval_target()
                if target is None:
                    outcome = "denied"
            if outcome == "ok" and not await self._approved(chunk, reason):
                outcome = "denied"
        if outcome == "ok":
            outcome = await self._execute(actions, chunk["task"], target)
            self._typed = typed_tail(self._typed, actions)
        self._denied_steps.discard(chunk["step"])
        if outcome == "interrupted":
            # The user has the pointer. The model is not asked to act again
            # until it has been still for a moment.
            self.show("paused", {"step": chunk["step"]})
            await asyncio.sleep(self.resume_after_s)
            while self.computer.disturbed():
                await asyncio.sleep(self.resume_after_s)
        if outcome == "held":
            # Nothing runs until it is known what was said. The model is then
            # asked again, because these actions were chosen before it.
            self.show("paused", {"step": chunk["step"]})
            while self._speech.speaking:
                await asyncio.sleep(0.02)
        self.handled.append((chunk["step"], outcome))
        stamp = time_micros()
        self._push_frame(stamp)
        self._echoed_screen = self._seen[-1]
        await self.reactor.send_command(
            "set_executed_json",
            {"executed_json": json.dumps({"step": chunk["step"], "outcome": outcome, "observation_time_us": stamp})},
        )

    def _rule_for(self, actions: Sequence[dict[str, Any]]) -> str | None:
        if isinstance(self.computer, NamingComputer):
            return self.rules.match(actions, self._typed, self.computer.control_name)
        return self.rules.match(actions, self._typed)

    async def _execute(self, actions: Sequence[dict[str, Any]], task: int, target: object | None) -> str:
        for action in actions:
            if task == self._ended_task:
                return "interrupted"
            kind = action["kind"]
            if kind == "wait":
                self.show("wait", action)
                await self._wait(action["ms"] / 1000.0)
            elif kind not in INPUT_KINDS:
                self.show(kind, action)
            elif self.computer.disturbed():
                return "interrupted"
            elif self._speech.speaking:
                return "held"
            elif target is not None and isinstance(self.computer, GuardedComputer) and target != self.computer.approval_target():
                return "interrupted"
            else:
                try:
                    if kind == "type" and isinstance(self.computer, GuardedComputer):
                        # Keep one target for the entire string, yielding to Stop,
                        # speech and pointer takeover between characters.
                        field = target if target is not None else self.computer.approval_target()
                        if field is None:
                            return "failed"
                        for character in action["text"]:
                            await asyncio.sleep(0)
                            if task == self._ended_task or self.computer.disturbed():
                                return "interrupted"
                            if self._speech.speaking:
                                return "held"
                            self.computer.act_approved({**action, "text": character}, field)
                    elif target is not None and isinstance(self.computer, GuardedComputer):
                        self.computer.act_approved(action, target)
                    else:
                        self.computer.act(action)
                except Exception:
                    log.exception("could not carry out %s", kind)
                    return "failed"
        return "ok"

    async def _approved(self, chunk: dict[str, Any], reason: str) -> bool:
        """Ask the user, and take a spoken answer from the model if it comes first."""
        self.show("confirm", {"step": chunk["step"], "reason": reason, "actions": chunk["actions"]})
        if self.confirm is deny:
            return False
        asked = asyncio.ensure_future(self.confirm(chunk))
        spoken = asyncio.ensure_future(self._spoken_answer(chunk["step"]))
        try:
            await asyncio.wait({asked, spoken}, return_when=asyncio.FIRST_COMPLETED)
        finally:
            for task in (asked, spoken):
                if not task.done():
                    task.cancel()
            await asyncio.gather(asked, spoken, return_exceptions=True)
        # A simultaneous denial, malformed response or ended task vetoes a yes.
        answers = [task.result() for task in (asked, spoken) if not task.cancelled()]
        return (
            bool(answers) and all(answer is True for answer in answers)
            and chunk["step"] not in self._denied_steps
            and chunk["task"] != self._ended_task
        )

    async def _spoken_answer(self, step: int) -> bool:
        """Wait for the ``approval`` the model sends when the user answers aloud."""
        while True:
            message = await self._messages.get()
            data = message.get("data") or {}
            if message["type"] == "approval" and data.get("step") == step:
                return data.get("approved") is True
            if message["type"] == "transcript":
                self.show("transcript", data)
            elif message["type"] == "task_status" and data.get("state") != "acting":
                # The task ended while the question stood; put the news back for run().
                self._messages.put_nowait(message)
                return False
