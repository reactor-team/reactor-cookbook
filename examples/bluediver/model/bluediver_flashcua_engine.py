"""FlashCUA Live as BlueDiver's pilot engine: its server process, and one conversation with it.

FlashCUA (https://github.com/Pranjal2041/FlashCUA, Apache-2.0) runs a vision
model on a patched vLLM. Its Live server keeps the screenshots and actions of
one conversation in the engine's cache and answers each new screenshot with a
short program such as ``«click!511,413»``. BlueDiver starts that server in the
same container and is its only client: nothing outside the container can reach
it, and every action still passes through BlueDiver's own client contract.

This module knows the server's messages and nothing about BlueDiver's actions.
"""

from __future__ import annotations

import ast
import atexit
import json
import logging
import os
import re
import secrets
import struct
import subprocess
import sys
import tempfile
import time
import zlib
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Protocol

import numpy as np

logger = logging.getLogger(__name__)

# The frame FlashCUA is given. Its encoder works in blocks of 32 pixels.
WIDTH, HEIGHT = 1280, 736
PORT = 19_000

# Kinds of message. Those from 128 up overtake a frame that is still on its way.
FRAME, SAY, CTRL = 1, 131, 132
LOG, TOKENS = 133, 193
_FRAME = struct.Struct("<IdIHHIHH")
_PROGRAM = struct.Struct("<IIBH")
WHOLE, OFF_SCREEN = 0xFFFFFFFF, 0xFFFF

# How long the server may take to accept a conversation, to confirm a message
# and to begin an answer before the conversation is given up.
OPEN_TIMEOUT_S = 30.0
CONFIRM_TIMEOUT_S = 5.0
ANSWER_TIMEOUT_S = 30.0


class FlashCUAError(RuntimeError):
    """The conversation with the FlashCUA server was lost. A new one can be opened."""


class Link(Protocol):
    """One connection to the server by shape."""

    def send(self, kind: int, data: bytes) -> Any: ...
    def recv(self, ms: float) -> tuple[int, bytes] | None: ...
    def close(self) -> None: ...


@dataclass(frozen=True)
class Answer:
    """What the pilot has written so far in answer to a screenshot.

    Attributes:
        number: The server's number for it, echoed when it has been carried out.
        text: The program, in « », after any words before it.
        final: Nothing more will be added.
        thought: What the pilot reasoned first. Known once it is final.
    """

    number: int
    text: str
    final: bool
    thought: str = ""


class Conversation:
    """One conversation with the server: screenshots in, programs out.

    The server answers a screenshot when it has been told something to do and
    the last program has been carried out. It rests after ``done!`` and after
    :meth:`stop`, until :meth:`say` wakes it. Words are only ever sent to a
    resting server that holds the screenshot they go with, because words that
    reach it on their own are answered without one.

    Args:
        link: The connection.
        clock: Seconds, for every time the server is told.
    """

    def __init__(self, link: Link, clock: Callable[[], float] = time.perf_counter) -> None:
        self._link = link
        self._clock = clock
        self._frame = -1
        self._carried_out = 0
        self._answer: Answer | None = None
        self._thoughts: dict[int, str] = {}
        self._seen = -1
        self._pings = 0
        self._ponged = 0
        self._ready = False
        self.resting = True
        # The server dates each screenshot from this offset to the wall clock.
        self._send(CTRL, _json(after_action=True, utc_base_ms=time.time() * 1000.0 - self._ms()))
        # The server confirms once its conversation is set up.
        self._confirm(OPEN_TIMEOUT_S)

    def show(self, frame: np.ndarray, *, age_s: float | None = None, error: str = "", say: str = "") -> None:
        """Send a screenshot, with how the last program went and anything the user said.

        Args:
            frame: RGB uint8, ``HEIGHT`` by ``WIDTH``.
            age_s: How long after the last program ran the screenshot was taken.
            error: Why the last program was not carried out, or not all of it.
            say: The user's words. The server is stopped first if it is not resting.
        """
        if frame.shape != (HEIGHT, WIDTH, 3):
            raise ValueError(f"expected a {WIDTH}x{HEIGHT} frame, got {frame.shape}")
        now = self._ms()
        last, self._answer = self._answer, None
        if last is not None and last.number > self._carried_out:
            if error:
                self._send(CTRL, _json(error=error, act=last.number))
            self._send(CTRL, _json(did=last.number, got=now, done=now - 1000.0 * (age_s or 0.0)))
            self._carried_out = last.number
        if say and not self.resting:
            self.stop()
        elif error:
            # The remark belongs in the text that goes with this screenshot.
            self._confirm(CONFIRM_TIMEOUT_S)
        self._frame += 1
        # Both ends are in one container: compressing would take longer than sending.
        body = b"KEY1" + zlib.compress(np.ascontiguousarray(frame).tobytes(), 0)
        head = _FRAME.pack(self._frame, now, WHOLE, WIDTH, HEIGHT, self._carried_out, OFF_SCREEN, OFF_SCREEN)
        self._send(FRAME, head + body)
        if say:
            self._wait(lambda: self._seen >= self._frame, CONFIRM_TIMEOUT_S, "the screenshot was not confirmed")
            self._send(SAY, struct.pack("<d", now) + say.encode())
            self.resting = False

    def answer(self, enough: Callable[[Answer], bool] = lambda answer: answer.final) -> Answer:
        """Wait until ``enough`` of the answer to the newest screenshot is there, or all of it."""
        self._wait(
            lambda: self._answer is not None and (self._answer.final or enough(self._answer)),
            ANSWER_TIMEOUT_S,
            "no answer",
        )
        answer = self._answer
        if answer is None:  # for the type checker; _wait returned
            raise FlashCUAError("no answer")
        if answer.final:
            # The reasoning follows the program in a message of its own.
            self._wait(lambda: answer.number in self._thoughts, CONFIRM_TIMEOUT_S, "the turn was not confirmed")
            answer = Answer(answer.number, answer.text, True, self._thoughts.pop(answer.number))
            self._answer = answer
        return answer

    def stop(self) -> None:
        """Cut short an answer that is being written, and rest until the next words."""
        self._send(CTRL, _json(stop=True))
        self._confirm(CONFIRM_TIMEOUT_S)
        self.resting = True

    def close(self) -> None:
        """End the conversation."""
        self._link.close()

    # -- messages ----------------------------------------------------------------

    def _ms(self) -> float:
        return self._clock() * 1000.0

    def _send(self, kind: int, data: bytes) -> None:
        try:
            self._link.send(kind, data)
        except ConnectionError as error:
            raise FlashCUAError("the FlashCUA server closed the connection") from error

    def _confirm(self, timeout_s: float) -> None:
        """Wait until the server has handled every control message sent so far."""
        self._pings += 1
        self._send(CTRL, _json(ping=self._pings))
        self._wait(lambda: self._ponged >= self._pings, timeout_s, "the server did not confirm")

    def _wait(self, done: Callable[[], bool], timeout_s: float, what: str) -> None:
        deadline = time.monotonic() + timeout_s
        while not done():
            left = deadline - time.monotonic()
            if left <= 0:
                raise FlashCUAError(f"{what} within {timeout_s:.0f} s")
            try:
                message = self._link.recv(min(100.0, left * 1000.0))
            except ConnectionError as error:
                raise FlashCUAError("the FlashCUA server closed the connection") from error
            if message is not None:
                self._take(*message)

    def _take(self, kind: int, data: bytes) -> None:
        if kind == TOKENS:
            for number, frame, final, text in _programs(data):
                # Each message repeats the last programs. Only the one for this screenshot counts.
                if frame == self._frame and number > self._carried_out:
                    self._answer = Answer(number, text, final)
        elif kind == LOG:
            message = json.loads(data)
            if "pong" in message:
                self._ponged = max(self._ponged, int(message["pong"]))
            if "seen" in message:
                self._seen = max(self._seen, int(message["seen"][0]))
            if "resync" in message:
                raise FlashCUAError(f"the server could not read a screenshot: {message.get('why')}")
            turn = message.get("turn")
            if turn:
                self._thoughts = {int(turn["n"]): _plain(turn.get("thought") or "")}
                if re.search(r"(?:^|[>«])\s*(?:done|fail|answer)!", turn.get("text") or ""):
                    self.resting = True


def _json(**fields: Any) -> bytes:
    return json.dumps(fields).encode()


def _plain(thought: str) -> str:
    return thought.replace("<think>", "").replace("</think>", "").strip()


def _programs(data: bytes) -> list[tuple[int, int, bool, str]]:
    """Read a TOKENS message: the last programs, each whole so far."""
    programs, at = [], 1
    for _ in range(data[0]):
        number, frame, final, length = _PROGRAM.unpack_from(data, at)
        at += _PROGRAM.size
        programs.append((number, frame, bool(final), data[at : at + length].decode(errors="ignore")))
        at += length
    return programs


class FlashCUAServer:
    """The FlashCUA Live server, started as a child process and kept for the life of the model.

    Args:
        source: A checkout of FlashCUA at the revision the image pins.
        weights: The checkpoint folder.
        processor: The tokenizer and image-processor files the checkpoint is served with.
    """

    def __init__(self, source: Path, weights: Path, processor: Path) -> None:
        self._source = source
        self._weights = weights
        self._processor = processor
        self._process: subprocess.Popen[bytes] | None = None
        self._net: Any = None
        self._run: Path | None = None

    def start(self) -> None:
        """Start the server and wait until it has loaded and warmed the model.

        Raises:
            RuntimeError: The server stopped before it was ready. Its own output says why.
        """
        run = self._run = Path(tempfile.mkdtemp(prefix="flashcua-"))
        serving = run / "model"
        serving_folder(self._weights, self._processor, serving)
        arguments, settings = launch_settings(self._source, self._weights)
        (run / "options.json").write_text(
            json.dumps(
                {
                    # The authors' settings for Qwen4 are the server's
                    # defaults: low effort, one event at a time, and their own
                    # prompt and coordinates. Only the size to warm up for is
                    # named, and no screenshots or prompts are kept.
                    "sizes": [[WIDTH, HEIGHT]],
                    "dump": False,
                }
            )
        )
        (run / "go").touch()
        # The key keeps any other process in the container out.
        os.environ["LIVE_KEY"] = secrets.token_hex(24)
        library = os.environ.get("LIVENET", "/opt/livenet.so")
        environment = {
            **os.environ,
            **settings,
            "ASR_DIR": "",
            "LIVE_BIND": "127.0.0.1",
            "LIVE_PORT": str(PORT),
            "LIVENET": library,
            "CUDA_HOME": os.environ.get("CUDA_HOME", "/usr/local/cuda"),
            "Q4K_DIR": str(self._source / "q4/kern"),
            "PYTHONPATH": str(self._source / "v1"),
        }
        command = [sys.executable, "-u", str(self._source / "live/server.py"), str(run), "--model", str(serving), *arguments]
        self._process = subprocess.Popen(command, env=environment)
        atexit.register(self.stop)
        started = time.monotonic()
        while not (run / "ready").is_file():
            self.check()
            time.sleep(0.5)
        logger.info("FlashCUA server ready after %.0f s", time.monotonic() - started)

        sys.path.insert(0, str(self._source / "live"))
        import wire  # FlashCUA's binding of its connection library

        self._net = wire.Net(library)

    def check(self) -> None:
        """Raise when the server process is gone: nothing but a restart brings the model back."""
        if self._process is None:
            raise RuntimeError("the FlashCUA server was not started")
        if (code := self._process.poll()) is not None:
            raise RuntimeError(f"the FlashCUA server stopped with exit code {code}; see its output above")

    def open(self) -> Conversation:
        """Open a fresh conversation. The server holds one, so this ends any other."""
        self.check()
        # The server logs what was said and done in each conversation. Keep none of it.
        for log in self._run.glob("session*") if self._run else ():
            log.unlink(missing_ok=True)
        try:
            return Conversation(self._net.connect(f"127.0.0.1:{PORT}"))
        except ConnectionError as error:
            raise FlashCUAError("could not connect to the FlashCUA server") from error

    def stop(self) -> None:
        """End the server process."""
        process, self._process = self._process, None
        if process is None or process.poll() is not None:
            return
        process.terminate()
        try:
            process.wait(timeout=8)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()


def launch_settings(source: Path, weights: Path) -> tuple[list[str], dict[str, str]]:
    """Read the authors' server arguments and environment from their pinned launchers.

    Both files also define a cloud app for another platform. Only the named
    settings are evaluated, so that platform's package is not needed.
    """
    recipe = source / "v1/modal_v1.py"
    names = {"TOKENS", "SPEC", "GRAPHS", "J", "ARGS", "ENV", "RUN"}
    settings: dict[str, Any] = {"json": json, "Path": Path, "MODEL": str(weights), "V": "/opt/venv"}
    assignments: list[ast.stmt] = [
        node
        for node in ast.parse(recipe.read_text()).body
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name) and node.targets[0].id in names
    ]
    exec(compile(ast.Module(assignments, []), str(recipe), "exec"), settings)

    launcher = source / "live/modal_live.py"
    function: list[ast.stmt] = [
        node
        for node in ast.parse(launcher.read_text()).body
        if isinstance(node, ast.FunctionDef) and node.name == "engine_args"
    ]
    scope: dict[str, Any] = {"v1": SimpleNamespace(ARGS=settings["ARGS"]), "INKLING": False, "DEEPSEEK": False}
    exec(compile(ast.Module(function, []), str(launcher), "exec"), scope)
    return scope["engine_args"](), {**settings["RUN"], **settings["ENV"]}


_PROCESSOR_FILES = (
    "tokeniz", "tiktoken", "encoding_", "processing_", "processor_", "preprocessor_", "video_preprocessor",
    "chat_template", "vocab.", "merges.", "special_tokens", "added_tokens",
)


def serving_folder(weights: Path, processor: Path, destination: Path) -> None:
    """Link the checkpoint together with the tokenizer and processor FlashCUA serves it with.

    The checkpoint's own tokenizer renders prompts its own way and ignores the
    chat template FlashCUA's prompts are built for.
    """
    destination.mkdir()
    for folder, takes_processor in ((weights, False), (processor, True)):
        for file in folder.iterdir():
            if file.is_file() and file.name.startswith(_PROCESSOR_FILES) == takes_processor:
                (destination / file.name).symlink_to(file)
    for name in ("config.json", "model.safetensors.index.json", "tokenizer.json", "preprocessor_config.json"):
        if not (destination / name).is_file():
            raise FileNotFoundError(f"FlashCUA needs {name}, which is in neither {weights} nor {processor}")
