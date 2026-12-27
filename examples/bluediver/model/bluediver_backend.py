"""The engines the model half calls: the pilot on vLLM, and the listener on a hosted service.

The pilot is GPU code: it loads from a local folder and reads nothing from the
network. The listener is a network call by design, in two forms: one request
per finished utterance (:class:`ApiListener`), and one connection held for the
session that transcribes while the user speaks (:class:`LiveListener`).
"""

from __future__ import annotations

import base64
import io
import json
import logging
import queue
import threading
import time
import urllib.request
import uuid
import wave
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

SAMPLE_RATE = 16_000
LISTENER_TIMEOUT_S = 10.0
# The live service takes 24 kHz only. How long a lost connection is left alone
# before it is tried again, and how long the socket is read before the audio
# waiting to be sent is looked at.
LIVE_SAMPLE_RATE = 24_000
LIVE_RETRY_S = 2.0
LIVE_POLL_S = 0.01


class VllmPilot:
    """Serve the vision-language checkpoint in process, one reply per call.

    The engine's prefix cache is what makes a step cheap: the conversation the
    model half sends grows by one frame and one reply per step, so only the
    new frame is read.
    """

    def __init__(
        self,
        model_dir: Path,
        *,
        gpu_memory_fraction: float,
        max_context_tokens: int,
        max_frames: int,
    ) -> None:
        from vllm import LLM

        self._llm = LLM(
            model=str(model_dir),
            max_model_len=max_context_tokens,
            gpu_memory_utilization=gpu_memory_fraction,
            limit_mm_per_prompt={"image": max_frames, "video": 0},
            enable_prefix_caching=True,
        )

    def complete(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]], think: bool, max_tokens: int) -> str:
        """Return the text the checkpoint generates in reply to ``messages``.

        The text is the checkpoint's own format: a reasoning block when
        ``think`` is set, then a tool call. The model half parses it.
        """
        from vllm import SamplingParams

        outputs = self._llm.chat(
            [_chat_message(message) for message in messages],
            # Deterministic when acting directly; the checkpoint's makers
            # sample when it reasons.
            SamplingParams(temperature=0.8 if think else 0.0, max_tokens=max_tokens),
            use_tqdm=False,
            tools=tools,
            chat_template_content_format="openai",
            chat_template_kwargs={"enable_thinking": think},
        )
        return outputs[0].outputs[0].text


class ApiListener:
    """Transcribe one utterance per call with a hosted speech-to-text service.

    Speaks the request shape of OpenAI's ``/v1/audio/transcriptions``: a
    multipart form with the audio as a WAV file and the model's name, answered
    with JSON that holds the text.
    """

    def __init__(self, url: str, model: str, key: str) -> None:
        self._url = url
        self._model = model
        self._key = key

    def transcribe(self, samples: np.ndarray) -> str:
        """Return the text of mono int16 audio at 16 kHz.

        Raises:
            OSError: The service could not be reached, or refused the request.
        """
        body, content_type = _form(self._model, _wav(samples))
        request = urllib.request.Request(
            self._url,
            data=body,
            headers={"Authorization": f"Bearer {self._key}", "Content-Type": content_type},
        )
        with urllib.request.urlopen(request, timeout=LISTENER_TIMEOUT_S) as response:
            return str(json.loads(response.read())["text"])


@dataclass(frozen=True)
class Heard:
    """Text the live listener has for one turn of speech.

    Attributes:
        turn: Which turn, counted from 0 in the order they were begun.
        text: All of the turn's text so far, or all of it when ``final``.
        final: The service has finished with the turn.
    """

    turn: int
    text: str
    final: bool


class LiveListener:
    """Transcribe speech while it is spoken, over one connection held open.

    Speaks OpenAI's Realtime API in transcription mode: audio is appended to a
    buffer as base64 PCM, text arrives in ``delta`` events while the user
    speaks, and ``commit`` ends a turn, after which its final text arrives in
    a ``completed`` event. The service does not say when speech has ended; the
    caller decides and commits.

    A thread owns the connection, so no call here waits on the network. It is
    opened by :meth:`open`, or by the first audio, and held until
    :meth:`close`: one connection for one session. A connection that fails is
    tried again, and :attr:`lost` counts the times, for a caller that falls
    back when one is lost mid-turn.

    Args:
        url: The service's WebSocket endpoint.
        model: The transcribing model's name.
        key: The API key.
        delay: How long the model waits before it writes text.
        keywords: Words the service is told to expect.
        connect: Opens the connection; given the URL and the key, it returns
            an object with ``send``, ``recv(timeout)`` and ``close``.
    """

    def __init__(
        self, url: str, model: str, key: str, delay: str = "minimal", keywords: tuple[str, ...] = (),
        connect: Callable[[str, str], Any] | None = None,
    ) -> None:
        self._url, self._model, self._key, self._delay, self._keywords = url, model, key, delay, keywords
        self._connect = connect or _open_socket
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self.lost = 0
        self._forget()

    def _forget(self) -> None:
        self._outbox: queue.Queue[dict[str, Any] | None] = queue.Queue()
        self._heard: queue.Queue[Heard] = queue.Queue()
        self._turns: dict[str, int] = {}
        self._texts: dict[int, str] = {}
        self._begun = 0
        self._tail = np.zeros(0, np.int16)

    def open(self) -> None:
        """Connect, if not connected. Returns at once; the connection is made on its thread."""
        if self._thread is None:
            self._thread = threading.Thread(target=self._run, args=(self._outbox,), name="bluediver-listener", daemon=True)
            self._thread.start()

    def set_delay(self, delay: str) -> None:
        """Change how long the model waits before it writes text, from the next turn on."""
        if delay != self._delay:
            self._delay = delay
            if self._thread is not None:
                self._outbox.put(self._session())

    def feed(self, samples: np.ndarray) -> None:
        """Add mono int16 audio at 16 kHz to the turn in progress."""
        self.open()
        samples = np.concatenate([self._tail, samples])
        even = samples.size - samples.size % 2
        self._tail = samples[even:]
        if even:
            self._outbox.put({"type": "input_audio_buffer.append", "audio": base64.b64encode(_to_live_rate(samples[:even])).decode()})

    def commit(self) -> int:
        """End the turn in progress, so its final text is written; return the turn's number."""
        self.open()
        self._tail = np.zeros(0, np.int16)
        self._outbox.put({"type": "input_audio_buffer.commit"})
        with self._lock:
            self._begun += 1
            return self._begun - 1

    def poll(self) -> list[Heard]:
        """Return what has been heard since the last call, oldest first."""
        heard = []
        while True:
            try:
                heard.append(self._heard.get_nowait())
            except queue.Empty:
                return heard

    def close(self) -> None:
        """Close the connection and forget every turn. The next audio opens a new one."""
        if self._thread is not None:
            self._outbox.put(None)
            self._thread.join(timeout=2.0)
            self._thread = None
        self._forget()

    # -- the connection's thread ------------------------------------------------------

    def _run(self, outbox: queue.Queue[dict[str, Any] | None]) -> None:
        while True:
            try:
                socket = self._connect(self._url, self._key)
            except Exception as error:  # noqa: BLE001 - whatever the network raises, the answer is to try again
                if not self._lose(error, outbox):
                    return
                continue
            try:
                socket.send(json.dumps(self._session()))
                if not self._serve(socket, outbox):
                    return
            except Exception as error:  # noqa: BLE001
                if not self._lose(error, outbox):
                    return
            finally:
                try:
                    socket.close()
                except Exception:  # noqa: BLE001, S110 - it is already gone
                    pass

    def _session(self) -> dict[str, Any]:
        transcription: dict[str, Any] = {"model": self._model, "delay": self._delay}
        if self._keywords:
            transcription["keywords"] = list(self._keywords)
        audio = {"format": {"type": "audio/pcm", "rate": LIVE_SAMPLE_RATE}, "turn_detection": None, "transcription": transcription}
        return {"type": "session.update", "session": {"type": "transcription", "audio": {"input": audio}}}

    def _serve(self, socket: Any, outbox: queue.Queue[dict[str, Any] | None]) -> bool:
        """Send what waits and read what comes until closed; return whether to connect again."""
        while True:
            while True:
                try:
                    message = outbox.get_nowait()
                except queue.Empty:
                    break
                if message is None:
                    return False
                socket.send(json.dumps(message))
            try:
                raw = socket.recv(timeout=LIVE_POLL_S)
            except TimeoutError:
                continue
            self._take(json.loads(raw))

    def _take(self, event: dict[str, Any]) -> None:
        kind = event.get("type", "")
        if kind == "error":
            raise OSError(f"the speech service refused: {json.dumps(event.get('error'))[:200]}")
        if not kind.startswith("conversation.item.input_audio_transcription."):
            return
        with self._lock:
            # Turns are begun one after another, and the service makes their items in the same order.
            turn = self._turns.setdefault(event["item_id"], len(self._turns))
        if kind.endswith(".delta"):
            self._texts[turn] = self._texts.get(turn, "") + event.get("delta", "")
            self._heard.put(Heard(turn, self._texts[turn].strip(), False))
        elif kind.endswith(".completed"):
            self._heard.put(Heard(turn, str(event.get("transcript", "")).strip(), True))
        elif kind.endswith(".failed"):
            self._heard.put(Heard(turn, self._texts.get(turn, "").strip(), True))

    def _lose(self, error: Exception, outbox: queue.Queue[dict[str, Any] | None]) -> bool:
        """Note a lost connection and wait before the next; return whether to go on."""
        logger.warning("live listener connection lost: %s", str(error)[:200])
        with self._lock:
            self.lost += 1
            # What was sent on the old connection is gone with it, and its items too.
            self._turns = {f"lost-{self.lost}-{turn}": turn for turn in range(self._begun)}
        deadline = time.monotonic() + LIVE_RETRY_S
        while time.monotonic() < deadline:
            try:
                if outbox.get(timeout=0.1) is None:
                    return False
            except queue.Empty:
                pass
        return True


def _open_socket(url: str, key: str) -> Any:
    from websockets.sync.client import connect

    return connect(url, additional_headers={"Authorization": f"Bearer {key}"}, open_timeout=LISTENER_TIMEOUT_S)


def _to_live_rate(samples: np.ndarray) -> bytes:
    """Mono int16 at 16 kHz as the bytes of the same sound at 24 kHz. Takes an even number of samples."""
    at = np.arange(samples.size * 3 // 2) * (2 / 3)
    return np.interp(at, np.arange(samples.size), samples.astype(np.float32)).astype("<i2").tobytes()


def _wav(samples: np.ndarray) -> bytes:
    """Mono int16 samples at 16 kHz as the bytes of a WAV file."""
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as file:
        file.setnchannels(1)
        file.setsampwidth(2)
        file.setframerate(SAMPLE_RATE)
        file.writeframes(np.ascontiguousarray(samples, dtype="<i2").tobytes())
    return buffer.getvalue()


def _form(model: str, wav: bytes) -> tuple[bytes, str]:
    """A multipart form with the model's name and the audio file, and its content type."""
    boundary = uuid.uuid4().hex
    parts = [
        f'--{boundary}\r\nContent-Disposition: form-data; name="model"\r\n\r\n{model}\r\n'.encode(),
        f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="utterance.wav"\r\n'
        "Content-Type: audio/wav\r\n\r\n".encode(),
        wav,
        f"\r\n--{boundary}--\r\n".encode(),
    ]
    return b"".join(parts), f"multipart/form-data; boundary={boundary}"


def _chat_message(message: dict[str, Any]) -> dict[str, Any]:
    """Turn the model half's frames, numpy arrays, into the images the engine takes."""
    if not isinstance(message["content"], list):
        return message
    from PIL import Image

    content = [
        {"type": "image_pil", "image_pil": Image.fromarray(part["image"])} if part["type"] == "image" else part
        for part in message["content"]
    ]
    return {**message, "content": content}
