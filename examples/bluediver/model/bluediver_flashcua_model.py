"""The model half of BlueDiver with FlashCUA as its pilot.

It keeps BlueDiver's listener and its two-type boundary with the application,
and replaces the pilot: each step shows FlashCUA the newest screen and turns
the program it answers with into BlueDiver's actions.

Long text is passed on while it is still being written. A step returns what
there is, the client types it and echoes it as usual, and the next step
returns what has been written since. Each piece is a chunk of its own, so
approvals, Stop and taking over the pointer work in the middle of a paragraph.
"""

from __future__ import annotations

import logging
import os
import re
import time
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from bluediver_assets import read_config
from bluediver_diagnostics import memory_line, stack_when_stuck
from bluediver_flashcua_engine import HEIGHT, WIDTH, Answer, Conversation, FlashCUAError, FlashCUAServer
from bluediver_model import (
    _FINAL,
    MAX_THOUGHT_CHARS,
    STUCK_S,
    WARMUP_SCREEN,
    BlueDiverInput,
    BlueDiverModel,
    BlueDiverResult,
    PilotReplyError,
    is_urgent,
)

logger = logging.getLogger(__name__)

SOURCE = Path(os.environ.get("FLASHCUA_SOURCE", "/opt/flashcua"))
PROCESSOR = Path(os.environ.get("FLASHCUA_PROCESSOR", "/opt/flashcua-processor"))
# Text still being written is passed on after this long, so short text goes whole.
STREAM_AFTER_S = 0.3
MAX_LABEL_CHARS = 80

_MODIFIERS = {
    "ctrl": "ctrl", "control": "ctrl", "control_l": "ctrl", "shift": "shift", "shift_l": "shift",
    "alt": "alt", "alt_l": "alt", "option": "alt", "cmd": "cmd", "command": "cmd", "super": "cmd",
    "super_l": "cmd", "win": "cmd", "meta": "cmd",
}
_KEYS = {
    "return": "return", "enter": "return", "kp_enter": "return", "tab": "tab", "space": "space",
    "backspace": "delete", "delete": "delete", "forwarddelete": "forwarddelete", "escape": "escape", "esc": "escape",
    "left": "left", "right": "right", "up": "up", "down": "down", "home": "home", "end": "end",
    "page_up": "pageup", "pageup": "pageup", "page_down": "pagedown", "pagedown": "pagedown",
    "minus": "-", "hyphen": "-", "plus": "plus", "equal": "=", "equals": "=", "period": ".", "dot": ".",
    "comma": ",", "slash": "/", "backslash": "\\", "semicolon": ";", "apostrophe": "'", "quote": "'",
    "grave": "`", "backtick": "`", "bracketleft": "[", "bracketright": "]",
    **{f"f{n}": f"f{n}" for n in range(1, 13)},
}
_EVENT = re.compile(r"\s*([a-z_]+)!")
_STRING = re.compile(r'\s*"((?:[^"\\]|\\.)*)("?)', re.DOTALL)
_ARGUMENT = re.compile(r'\s*(?:"((?:[^"\\]|\\.)*)"|([(),])|([^,()">»]+))', re.DOTALL)
_ESCAPE = re.compile(r"\\(?:u([0-9a-fA-F]{4})|(.))", re.DOTALL)


class UnsupportedError(ValueError):
    """A program BlueDiver's clients cannot carry out. The message is for the pilot."""


@dataclass(frozen=True)
class Event:
    """One RIL event, such as ``click!511,413`` or ``type!"Hello"``.

    Attributes:
        name: Its name.
        arguments: Its arguments; for ``type``, ``answer``, ``done`` and ``fail`` the text.
        held: Keys to hold while it runs.
    """

    name: str
    arguments: tuple[str, ...] = ()
    held: tuple[str, ...] = ()


def read_event(text: str, final: bool) -> Event | None:
    """Read the event in a program, or ``None`` when there is none yet.

    ``type`` is read while it is still being written, as far as its text can
    be told. Every other event is read once it is whole.
    """
    _, opened, body = text.partition("«")
    match = _EVENT.match(body)
    if not opened or match is None:
        return None
    name, rest = match[1], body[match.end() :]
    if name in ("type", "answer", "done", "fail"):
        string = _STRING.match(rest)
        if string is None:
            return Event(name, ("",)) if final else None
        if not final and not string[2] and name != "type":
            return None
        return Event(name, (_unescape(string[1], whole=bool(string[2])),))
    if not final and not re.search(r"[>»]", re.sub(r'"(?:[^"\\]|\\.)*"', "", rest)):
        return None
    arguments: list[str] = []
    held: list[str] = []
    into, at = arguments, 0
    while (piece := _ARGUMENT.match(rest, at)) is not None:
        at = piece.end()
        if piece[2]:
            into = held if piece[2] == "(" else arguments if piece[2] == ")" else into
        elif piece[1] is not None:
            into.append(_unescape(piece[1], whole=True))
        elif word := piece[3].strip():
            into.append(word)
    return Event(name, tuple(arguments), tuple(held))


def _unescape(raw: str, *, whole: bool) -> str:
    """Resolve the escapes of a RIL string. An unfinished one at the end is left for later."""
    if not whole:
        raw = re.sub(r"\\u[0-9a-fA-F]{0,3}$", "", raw)
    text = _ESCAPE.sub(
        lambda m: chr(int(m[1], 16)) if m[1] else {"n": "\n", "t": "\t", "r": "\r"}.get(m[2], m[2]), raw
    )
    if not whole and text and "\ud800" <= text[-1] <= "\udbff":
        text = text[:-1]
    return text.encode("utf-16", "surrogatepass").decode("utf-16", "replace")


def to_actions(event: Event, pointer: tuple[int, int] | None) -> tuple[tuple[dict[str, Any], ...], str]:
    """Translate one event into the actions a client runs, and a note on them.

    An empty tuple means there is nothing to run: the pilot is waiting for the screen.

    Args:
        event: The event.
        pointer: Where the last action left the pointer, on the 0 to 1000 grid.

    Raises:
        UnsupportedError: BlueDiver's clients cannot carry the event out.
    """
    name, arguments = event.name, event.arguments
    if name in ("noop", "pause"):
        return (), ""
    if name in ("done", "answer"):
        return ({"kind": "done", "text": arguments[0] or "Finished."},), "done"
    if name == "fail":
        return ({"kind": "done", "text": f"Could not finish: {arguments[0] or 'no reason given'}"},), "done"
    if event.held:
        raise UnsupportedError(f"Keys cannot be held during {name} here. Do it another way.")
    if name in ("click", "right", "double", "triple", "move"):
        if len(arguments) == 2:
            x, y = _point(*arguments)
        elif not arguments and pointer is not None and name in ("click", "right"):
            x, y = pointer
        else:
            raise UnsupportedError(f"{name} takes X,Y.")
        if name == "move":
            return ({"kind": "move", "x": x, "y": y},), "moving the pointer"
        action: dict[str, Any] = {"kind": "click", "x": x, "y": y, "label": ""}
        if name == "right":
            action["button"] = "right"
        if name in ("double", "triple"):
            action["count"] = 2 if name == "double" else 3
        return (action,), "clicking"
    if name == "drag":
        if len(arguments) != 4:
            raise UnsupportedError("drag takes X1,Y1,X2,Y2.")
        (x, y), (x2, y2) = _point(*arguments[:2]), _point(*arguments[2:])
        return ({"kind": "drag", "x": x, "y": y, "x2": x2, "y2": y2, "label": ""},), "dragging"
    if name == "scroll":
        if len(arguments) not in (1, 3):
            raise UnsupportedError("scroll takes N or N,X,Y.")
        steps = max(-20, min(20, round(_number(arguments[0]))))
        x, y = _point(*arguments[1:]) if len(arguments) == 3 else pointer or (500, 500)
        return ({"kind": "scroll", "x": x, "y": y, "dx": 0, "dy": steps},), "scrolling"
    if name == "key":
        keys = _combination(arguments)
        return ({"kind": "key", "keys": keys},), keys
    raise UnsupportedError(f"{name} is not available here. Use click, double, right, drag, scroll, key or type.")


def _number(value: str) -> float:
    try:
        number = float(value)
    except ValueError:
        raise UnsupportedError(f"{value!r} is not a number.") from None
    if not abs(number) < 1e5:
        raise UnsupportedError(f"{value!r} is out of range.")
    return number


def _point(x: str, y: str) -> tuple[int, int]:
    """A pixel of FlashCUA's frame, taken at its centre, on the 0 to 1000 grid."""
    column, row = _number(x), _number(y)
    if not (0 <= column < WIDTH and 0 <= row < HEIGHT):
        raise UnsupportedError(f"{x},{y} is outside the screen.")
    return round((column + 0.5) * 1000 / WIDTH), round((row + 0.5) * 1000 / HEIGHT)


def _combination(names: tuple[str, ...]) -> str:
    modifiers: list[str] = []
    main: list[str] = []
    for name in names:
        lower = name.lower()
        if lower in _MODIFIERS:
            modifiers.append(_MODIFIERS[lower])
        elif lower in _KEYS or len(name) == 1:
            main.append(_KEYS.get(lower, "plus" if name == "+" else lower))
            if len(name) == 1 and name.isalpha() and name.isupper():
                modifiers.append("shift")
        else:
            raise UnsupportedError(f"There is no key {name}.")
    if len(main) != 1:
        raise UnsupportedError("key takes one key with any modifiers, such as key!cmd,a.")
    return "+".join([*dict.fromkeys(modifiers), *main])


class FlashCUAModel(BlueDiverModel):
    """Hold the listener and FlashCUA, and run one step of each."""

    def __init__(self) -> None:
        super().__init__()
        self._server: FlashCUAServer | None = None
        self._opener = ThreadPoolExecutor(1, thread_name_prefix="flashcua-open")
        self._opening: Future[Conversation] | None = None
        self._instruction = ""
        # What the server still has to be told, and why the last program was not run.
        self._say = ""
        self._problem = ""
        self._pointer: tuple[int, int] | None = None
        # The text of a `type` that is still being written, as far as it was sent.
        self._typed: int | None = None

    # -- lifecycle ---------------------------------------------------------------

    def load(self, config_path: Path | None, weights_root: Path) -> None:
        """Start the FlashCUA server, wait for its model, and check one whole step."""
        self._config = read_config(config_path)
        speech = self._load_listener()
        self._server = FlashCUAServer(SOURCE, weights_root, PROCESSOR)
        self._server.start()
        self._warm_up()
        logger.info("bluediver loaded: pilot=%s speech=%s", self._config.pilot.repo_id, speech)

    def begin(self) -> None:
        """A session has started: open its conversation ahead of the first task."""
        super().begin()
        self._open()

    def reset(self) -> None:
        """Return to the default state: no conversation, no utterance in progress."""
        super().reset()
        self._drop()
        self._instruction = ""
        self._say = ""
        self._pointer = None

    def _open(self) -> None:
        if self._opening is None and self._server is not None:
            self._opening = self._opener.submit(self._server.open)

    def _drop(self) -> None:
        """Close the conversation and forget what belongs to it."""
        opening, self._opening = self._opening, None
        self._problem = ""
        self._typed = None
        if opening is not None:
            opening.add_done_callback(lambda done: None if done.exception() else done.result().close())

    def _warm_up(self) -> None:
        """Click a drawn square, so a broken server fails here and not in a session."""
        height, width = WARMUP_SCREEN
        screen = np.full((height, width, 3), 235, np.uint8)
        screen[height // 4 : height // 4 + 100, width // 4 : width // 4 + 100] = (220, 30, 30)
        for step in range(3):
            started = time.perf_counter()
            result = self._act(BlueDiverInput(frame=screen, task=1, instruction="Click the red square.", age_s=0.2))
            logger.info("warm-up step %d: %.3f s, %r", step, time.perf_counter() - started, result.actions)
        self.reset()
        logger.info("warm-up done: %s", memory_line())

    # -- the step ----------------------------------------------------------------

    def generate(self, input: BlueDiverInput) -> BlueDiverResult:
        """Hear the step's audio, and act on its frame when it carries one."""
        with stack_when_stuck(STUCK_S):
            if self._hearing is not None:
                self._hearing.set_delay(input.delay)
                self._hearing.checked = self._hearing.checks and not input.live_final
            heard, hearing = self._listen(input.audio, input.urgent, input.live)
            # A stop must reach the client even if the pilot would fail or take a long time.
            if input.frame is None or is_urgent(heard, input.urgent):
                return BlueDiverResult(heard=heard, hearing=hearing, task=self._task)
            result = self._act(input)
        return replace(result, heard=heard, hearing=hearing)

    def _act(self, input: BlueDiverInput) -> BlueDiverResult:
        """Show the pilot the frame and return what it wants done."""
        try:
            return self._take_turn(input)
        except FlashCUAError as error:
            # The conversation is gone, not the model. Start another with the
            # same task; the next step asks it from a fresh frame.
            if self._server is not None:
                self._server.check()
            self._drop()
            self._open()
            self._say = self._instruction
            raise PilotReplyError(str(error)) from error

    def _take_turn(self, input: BlueDiverInput) -> BlueDiverResult:
        self._open()
        if self._opening is None:
            raise RuntimeError("BlueDiver was not loaded")
        conversation = self._opening.result()
        if input.task != self._task:
            self._task = input.task
            self._instruction = self._say = input.instruction
            self._problem = ""
        elif input.steer:
            self._instruction = f"{self._instruction}\n{input.steer}"
            self._say = f"{self._say}\n{input.steer}".strip()

        if self._typed is not None and not self._say and not input.feedback:
            return self._continue_typing(conversation)
        if self._typed is not None:
            # The rest of this text must not be typed.
            conversation.stop()
            self._typed = None
            self._say = self._say or f"{input.feedback} Then go on with: {self._instruction}"
        error = " ".join(filter(None, (self._problem, input.feedback)))
        self._problem = ""
        conversation.show(fit(input.frame), age_s=input.age_s, error=error, say=self._say)
        self._say = ""
        return self._read(conversation)

    def _read(self, conversation: Conversation) -> BlueDiverResult:
        first: float | None = None

        def enough(answer: Answer) -> bool:
            # A long text is passed on in pieces. Anything else is read whole.
            nonlocal first
            event = read_event(answer.text, False)
            if event is None or event.name != "type" or not event.arguments[0]:
                return False
            first = first or time.monotonic()
            return time.monotonic() - first >= STREAM_AFTER_S

        answer = conversation.answer(enough)
        event = read_event(answer.text, answer.final)
        if event is not None and event.name == "type":
            text = event.arguments[0]
            self._typed = None if answer.final else len(text)
            if not text:
                self._problem = "There was no text to type."
                return self._result(answer, ())
            return self._result(answer, ({"kind": "type", "text": text},), "typing")
        if event is None:
            # Words with no program. The server tells the pilot so itself.
            return self._result(answer, ())
        try:
            actions, note = to_actions(event, self._pointer)
        except UnsupportedError as error:
            self._problem = str(error)
            return self._result(answer, ())
        if actions and actions[0]["kind"] == "done" and not event.arguments[0]:
            words = answer.text.partition("«")[0].strip()
            if words:
                actions = ({"kind": "done", "text": words},)
        if actions and "x" in actions[0]:
            last = actions[-1]
            self._pointer = last.get("x2", last["x"]), last.get("y2", last["y"])
        return self._result(answer, actions, note)

    def _continue_typing(self, conversation: Conversation) -> BlueDiverResult:
        """Return the text written since the last piece."""
        sent = self._typed or 0

        def more(answer: Answer) -> bool:
            event = read_event(answer.text, False)
            return event is not None and len(event.arguments[0]) > sent

        answer = conversation.answer(more)
        event = read_event(answer.text, answer.final)
        text = event.arguments[0] if event is not None else ""
        self._typed = None if answer.final else len(text)
        piece = text[sent:]
        if not piece:
            # The last piece was the end of it: look at the screen again.
            return self._result(answer, ())
        return self._result(answer, ({"kind": "type", "text": piece},), "typing")

    def _result(self, answer: Answer, actions: tuple[dict[str, Any], ...], note: str = "") -> BlueDiverResult:
        """Add what the pilot reasoned: it says what a bare position does not.

        FlashCUA gives a click no description. What it thought is the only
        account of the target the model has, so it labels the click and is
        what the words that need approval are looked for in.
        """
        thought = answer.thought[-MAX_THOUGHT_CHARS:]
        label = " ".join(thought.split())[-MAX_LABEL_CHARS:]
        actions = tuple({**action, "label": label} if "label" in action else action for action in actions)
        confirm = any(action["kind"] in ("click", "drag") for action in actions) and _FINAL.search(thought) is not None
        return BlueDiverResult(task=self._task, actions=actions, note=note, confirm=confirm, thought=thought)


def fit(frame: np.ndarray) -> np.ndarray:
    """Scale a screen to FlashCUA's frame. Coordinates are relative, so its shape need not match."""
    if frame.shape[:2] == (HEIGHT, WIDTH):
        return frame
    return np.asarray(Image.fromarray(frame).resize((WIDTH, HEIGHT), Image.Resampling.BILINEAR, reducing_gap=2.0))
