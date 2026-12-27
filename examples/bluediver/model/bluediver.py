"""The application half of BlueDiver: what a desktop client sees and drives.

This is the ``ReactorApp`` the runtime drives one step at a time. It declares
the client contract (``bluediver_types.py``), decides in ``process_input()``
whether there is audio to hear or a frame to act on, and sends what was heard
and the chosen chunk of actions in ``process_output()``. The pilot and the
listener live in ``bluediver_model.py``.

The desktop is treated as a robot: the screen is its camera and the mouse and
keyboard are its actuators. A step acts when a task is running, the client has
echoed the previous chunk with a strictly larger step number than the last
echo, and a settled frame of the screen after that chunk has arrived. The echo
is the flow control: a client still running a chunk, or waiting for the user to
confirm one, is not run ahead of.

A settled frame is a fresh one that matches the frame before it around the last
action, so something moving elsewhere on the screen is not waited for, or any fresh
one once ``SETTLE_TIMEOUT_S`` has passed, so a menu that is still opening is not
acted on and a screen that never stops moving does not stall the task. A fresh
frame is one captured at or after the echo's ``observation_time_us``, or, when
the echo carries none, one that arrived after it.

Speech becomes a task. What is being said is sent on as it is heard, for
showing, and nothing is done about it until the utterance ends, except that
"stop" said alone ends a running task at once and never starts one.
Other utterances start a task, steer it or, while the last chunk has not
been echoed, answer the confirmation the client may be asking for.

The pilot is not taken at its first word that a task is finished. It is shown
the screen once more and asked to check that the task is done and that nothing
else was changed, and to put back what was. The task ends when it says so again.
"""

from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Any, ClassVar

import numpy as np
from reactor_runtime import (
    ApplicationError,
    CommandError,
    InputField,
    ReactorApp,
    ReadMode,
    StepOutcome,
    event,
    get_logger,
    get_weights_path,
    session_ended,
    session_started,
)

from bluediver_model import SAMPLE_RATE, BlueDiverInput, BlueDiverModel, BlueDiverResult, PilotReplyError, is_urgent
from bluediver_types import Actions, Approval, BlueDiverMedia, BlueDiverState, TaskStatus, Transcript

logger = get_logger(__name__)
metrics = get_logger("reactor.metrics")

# The least audio worth a step of its own, how long a changing screen is
# waited on, and the side of the grid a frame is reduced to for comparison.
LISTEN_SAMPLES = int(0.08 * SAMPLE_RATE)
SETTLE_TIMEOUT_S = 0.3
SIGNATURE_SIDE = 32
SIGNATURE_TOLERANCE = 2.0
# How far around the last action, on the 0 to 1000 grid, the screen must be still.
SETTLE_RADIUS = 350
MIC_FRAMES_PER_STEP = 400
LOG_EVERY_N_CHUNKS = 50

OUTCOMES = {
    "ok": "",
    "denied": "The user refused those actions. Do not repeat them; do something else or finish.",
    "interrupted": "The user took the mouse or keyboard while those actions ran. Look again before acting.",
    "held": "The user started to speak, so those actions were stopped or not run. Look again before acting.",
    "failed": "Those actions could not be carried out.",
}
UNCHANGED = "The screen did not change after the last actions."
# After this many actions in a row that changed nothing, the pilot is told so.
# The harm seen in tests came late in such a run, from trying one more thing.
STUCK_AFTER = 3
STUCK = (
    "The last {count} actions changed nothing on the screen. Check for read-only status. If blocked or the target is "
    "absent, stop and report the unchanged result. Never repeat an ineffective action."
)
CHECK_DONE = (
    "Verify the user's request from the screenshots. For an edit, read the actual starting and current "
    "values. Never infer a change from clicks. If the value stayed the same or the document is read only, "
    "report the unchanged value and any limitation. Never repeat a refused action. Undo unintended edits when safe. "
    "For dated information, compare the date in the heading above the data with the requested date. "
    "If they differ, select the requested day if permitted and verify its heading. Otherwise report the mismatch. "
    "Read only the matching rows and units. If you cannot verify the result, say so."
)
STOP_WORDS = frozenset({"stop", "cancel", "abort", "never mind", "nevermind", "stop it"})
YES_WORDS = frozenset({"yes", "yeah", "yep", "ok", "okay", "sure", "go", "go ahead", "do it", "confirm", "approve"})
NO_WORDS = frozenset({"no", "nope", "don't", "do not", "deny", "wait", "hold on"})


class BlueDiver(ReactorApp):
    """BlueDiver. Screen and microphone in, chunks of mouse and keyboard actions out."""

    media: BlueDiverMedia
    state: BlueDiverState

    # The model half this application drives.
    model_half: ClassVar[type[BlueDiverModel]] = BlueDiverModel
    # A pilot trained on a live screen decides for itself when the screen is
    # ready, whether an action worked and when the task is finished. With this
    # set it gets the first fresh frame, no remarks about what changed, and no
    # second reading before an answer. The echo and approvals are the same.
    self_paced: ClassVar[bool] = False

    def __init__(self) -> None:
        super().__init__()
        self._engine: BlueDiverModel | None = None
        self._clock = time.monotonic
        # Microphone samples gathered for the next step that listens.
        self._audio: list[np.ndarray] = []
        self._audio_samples = 0
        # The frame gate: the newest fresh frame and its signature, the frame
        # once it has settled, the signature the last chunk was chosen from, the capture time a fresh frame must reach when the echo gave
        # one, whether frames buffered before the request still have to be
        # dropped when it did not, and when the wait for a frame began.
        self._candidate: np.ndarray | None = None
        self._last_signature: np.ndarray | None = None
        self._acted_signature: np.ndarray | None = None
        self._settled: np.ndarray | None = None
        self._captured_after: int | None = None
        self._drop_buffered = False
        # Where the last chunk acted, on the 0 to 1000 grid, when it acted at a
        # point, and the cells of the settled frame that were still moving.
        self._acted_at: tuple[int, int] | None = None
        self._moving: np.ndarray | None = None
        # Whether the last chunk only waited: a screen that is still loading
        # is expected not to change, and is not counted as getting nowhere.
        self._waited = False
        self._waiting_since = 0.0
        # When the last actions finished, on the client's clock when the echo
        # gave it and on this one, and how long after that the frame was taken.
        self._ran_us: int | None = None
        self._ran_at: float | None = None
        self._frame_age_s: float | None = None
        self._chunks_since_log = 0
        self._elapsed_since_log = 0.0

    def load(self, config_path: Path | None) -> None:
        """Construct and load the model half once per process."""
        self._engine = self.model_half()
        self._engine.load(config_path, get_weights_path())

    # -- lifecycle -------------------------------------------------------------

    @session_started
    def on_session_started(self) -> None:
        """Start a session with nothing heard and no frame retained."""
        self._audio = []
        self._audio_samples = 0
        self._acted_signature = None
        self._ran_us = self._ran_at = None
        self._request_fresh_frame(None)
        if self._engine is not None:
            self._engine.begin()

    @session_ended
    def on_session_ended(self) -> None:
        """Release the session's audio and frame, and return the model to its default state."""
        self._audio = []
        self._audio_samples = 0
        self._candidate = None
        self._settled = None
        if self._engine is not None:
            self._engine.reset()

    # -- commands --------------------------------------------------------------

    @event(
        name="instruct",
        description=(
            "Give the instruction, in writing. With no task running it starts "
            "one; with a task running it steers that task. Returns and "
            "broadcasts `task_status`. Fails with `empty_instruction` when the "
            "text is blank."
        ),
    )
    async def instruct(
        self,
        text: str = InputField(
            moderate=True,
            max_length=2000,
            description="What to do on the computer, in plain words.",
        ),
    ) -> TaskStatus:
        text = text.strip()
        if not text:
            raise CommandError("empty_instruction", "Say what to do.")
        status = self._take_instruction(text)
        await self.send(status)
        return status

    @event(
        name="stop",
        description=(
            "Stop the running task. Returns and broadcasts `task_status` with "
            "state `idle`. Fails with `no_task` when no task is running."
        ),
    )
    async def stop(self) -> TaskStatus:
        if not self.state._active:
            raise CommandError("no_task", "No task is running.")
        status = self._finish("idle", "stopped")
        await self.send(status)
        return status

    # -- the step --------------------------------------------------------------

    async def process_input(self) -> BlueDiverInput:
        """Refuse until there is audio to hear or a frame to act on; otherwise say what the step gets."""
        self._read_mic()
        frame = self._frame_to_act_on()
        if frame is None and self._audio_samples < LISTEN_SAMPLES:
            raise ApplicationError("waiting for speech, or for a task with a settled screen")

        audio = np.concatenate(self._audio) if self._audio else None
        self._audio = []
        self._audio_samples = 0
        # While a task runs, "stop" said alone is acted on as it is heard.
        urgent = STOP_WORDS if self.state._active else frozenset()
        if frame is None:
            state = self.state
            return BlueDiverInput(
                audio=audio, live=state.live_listening, delay=state.live_delay, live_final=state.live_final, urgent=urgent
            )

        state = self.state
        feedback = state._feedback
        signature = self._last_signature
        if not self.self_paced and not feedback and self._acted_signature is not None and signature is not None:
            # What an action does, it does once. A part of the screen that is
            # still moving, such as a video, says nothing about the action.
            changed = _changed(signature, self._acted_signature)
            if self._moving is not None:
                changed &= ~self._moving
            if not changed.any():
                feedback = UNCHANGED
        if feedback != UNCHANGED:
            state._unchanged = 0
        if state._checking:
            # A fresh reading can reveal a delayed edit. It is not another action.
            feedback = CHECK_DONE
            if state._unchanged:
                feedback += f" Consecutive actions with no visible effect: {state._unchanged}."
        elif feedback == UNCHANGED and not self._waited:
            state._unchanged += 1
            if state._unchanged >= STUCK_AFTER:
                feedback = STUCK.format(count=state._unchanged)
        self._acted_signature = signature
        self._candidate = None
        self._settled = None
        if state._pending_echo is not None:
            state._echoed = state._pending_echo
            state._pending_echo = None
        steer, state._steer, state._feedback = state._steer, "", ""
        return BlueDiverInput(
            audio=audio,
            frame=frame,
            task=state._task,
            instruction="" if state._instruction_taken else state._instruction,
            steer=steer,
            feedback=feedback,
            checking=state._checking,
            age_s=self._frame_age_s,
            desktop=parse_desktop(state.desktop_json),
            live=state.live_listening,
            delay=state.live_delay,
            live_final=state.live_final,
            urgent=urgent,
        )

    def generate(self, input: BlueDiverInput) -> BlueDiverResult:
        """One step. The model half does the work."""
        if self._engine is None:
            raise RuntimeError("BlueDiver was not loaded")
        return self._engine.generate(input)

    async def process_output(self, outcome: StepOutcome) -> None:
        """Send what was heard and the chunk that was chosen. This model emits no media."""
        if isinstance(outcome.error, PilotReplyError):
            # The pilot wrote something that is not a tool call. The frame gate is
            # opened again, so the next step asks it afresh from a new frame.
            logger.warning("pilot reply rejected", reason=str(outcome.error))
            self._request_fresh_frame(None)
            return
        if outcome.error is not None:
            # A GPU or checkpoint failure a retry would not repair; it ends
            # the session loudly.
            raise outcome.error
        result: BlueDiverResult = outcome.result
        state = self.state

        # Stop wins over a click or a checked answer on the same step.
        # A stop heard just after the task ended is only a transcript.
        if is_urgent(result.heard, STOP_WORDS):
            stopped = self._finish("idle", "stopped") if state._active else None
            await self.send(Transcript(text=result.heard))
            if stopped is not None:
                await self.send(stopped)
            return

        finished = next((a for a in result.actions or () if a["kind"] == "done"), None)
        if result.actions == ():
            # Nothing ran. Ask again without counting a miss or losing speech.
            self._acted_signature = None
            self._request_fresh_frame(None, drop=not self.self_paced)
        elif finished is not None and not state._checking and not self.self_paced:
            # Not sent: the client has nothing to run, so no echo is waited for.
            state._instruction_taken = True
            state._checking = True
            self._record_metrics(outcome.elapsed)
            self._request_fresh_frame(None)
        elif result.actions is not None:
            state._instruction_taken = True
            state._checking = False
            state._sent += 1
            self._acted_at = _point(result.actions)
            self._waited = all(action["kind"] == "wait" for action in result.actions)
            self._record_metrics(outcome.elapsed)
            await self.send(
                Actions(
                    step=state._sent,
                    task=state._task,
                    actions=list(result.actions),
                    note=result.note,
                    thought=result.thought,
                    confirm=result.confirm,
                )
            )
            if finished is not None:
                await self.send(self._finish("done", finished["text"]))

        if result.hearing:
            await self.send(Transcript(text=result.hearing, partial=True))
        if result.heard:
            await self.send(Transcript(text=result.heard))
            await self._take_utterance(result.heard)

    # -- speech ----------------------------------------------------------------

    async def _take_utterance(self, text: str) -> None:
        """Handle a spoken answer or instruction."""
        state = self.state
        # Only the client knows whether it is asking: its own rules can ask
        # about a chunk this model did not flag. It ignores an answer it did not want.
        approved, says_more = parse_answer(text)
        if state._active and approved is not None and state._sent > state._echoed and state._pending_echo is None:
            await self.send(Approval(step=state._sent, approved=approved))
            if not says_more:
                return
        await self.send(self._take_instruction(text))

    def _take_instruction(self, text: str) -> TaskStatus:
        """Start a task from ``text``, or steer the one that is running."""
        state = self.state
        if state._active:
            state._steer = f"{state._steer} {text}".strip()
            return TaskStatus(task=state._task, state="acting", detail=state._instruction)
        state._task += 1
        state._instruction = text
        state._instruction_taken = False
        state._active = True
        state._checking = False
        state._feedback = ""
        state._steer = ""
        state._unchanged = 0
        # A new task acts on the first fresh frame: its first chunk needs no
        # echo, and the previous task's last chunk is no longer waited on.
        state._echoed = state._sent
        state._pending_echo = None
        self._acted_signature = None
        self._acted_at = None
        self._ran_us = self._ran_at = None
        self._request_fresh_frame(None, drop=not self.self_paced)
        return TaskStatus(task=state._task, state="acting", detail=text)

    def _finish(self, status: str, detail: str) -> TaskStatus:
        """End the running task and report it."""
        state = self.state
        state._active = False
        state._checking = False
        state._steer = ""
        return TaskStatus(task=state._task, state=status, detail=detail)

    # -- the gates -------------------------------------------------------------

    def _read_mic(self) -> None:
        """Gather the microphone audio that has arrived, or discard it when not listening."""
        for _ in range(MIC_FRAMES_PER_STEP):
            frames = self.media.mic.try_read(1, mode=ReadMode.FIFO)
            if not frames:
                return
            if self.state.listening:
                samples = np.ascontiguousarray(frames[0].data).reshape(-1)
                self._audio.append(samples)
                self._audio_samples += samples.size

    def _frame_to_act_on(self) -> np.ndarray | None:
        """Return the settled frame when the pilot is due, else ``None``."""
        state = self.state
        if not state._active:
            return None
        if state._sent > state._echoed and state._pending_echo is None:
            echo = parse_echo(state.executed_json)
            if echo is None or echo[0] <= state._echoed or echo[0] > state._sent:
                return None
            step, outcome, observed = echo
            state._pending_echo = step
            state._feedback = OUTCOMES[outcome]
            self._ran_us, self._ran_at = observed, self._clock()
            self._request_fresh_frame(observed)
        self._read_screen()
        return self._settled

    def _request_fresh_frame(self, captured_after: int | None, *, drop: bool = True) -> None:
        """Require a fresh frame: captured at or after ``captured_after``, else arriving from now on.

        With ``drop`` false, a frame that has arrived and was not read yet counts too.
        """
        self._candidate = None
        self._settled = None
        self._last_signature = None
        self._moving = None
        self._captured_after = captured_after
        self._drop_buffered = captured_after is None and drop
        self._waiting_since = self._clock()

    def _read_screen(self) -> None:
        """Take the newest frame; keep it as settled once it matches the one before, or on the timeout."""
        drop = self._drop_buffered
        self._drop_buffered = False
        frames = self.media.screen.try_read(1)
        timed_out = self._clock() - self._waiting_since >= SETTLE_TIMEOUT_S
        if not frames or drop:
            # A client that publishes only when the screen changes sends no
            # second frame of a still screen; the one it sent settles in time.
            if timed_out and not drop:
                self._settled = self._candidate
            return
        frame = frames[0]
        # A frame the transport delivered without a capture time cannot be
        # compared, so it counts by arrival.
        if (
            self._captured_after is not None
            and frame.capture_time_us is not None
            and frame.capture_time_us < self._captured_after
        ):
            return
        if self.self_paced:
            self._frame_age_s = self._age(frame.capture_time_us)
            self._settled = frame.data
            return
        signature = _signature(frame.data)
        previous, self._last_signature = self._last_signature, signature
        self._moving = None if previous is None else _changed(previous, signature)
        self._candidate = frame.data
        near = None if self._acted_at is None else _around(self._acted_at, SETTLE_RADIUS)
        if timed_out or (previous is not None and _same(previous, signature, near)):
            self._settled = frame.data

    def _age(self, captured_us: int | None) -> float | None:
        """How long after the last actions ran a frame was captured, in seconds; ``None`` before any ran."""
        if self._ran_us is not None and captured_us is not None:
            return max(0.0, (captured_us - self._ran_us) / 1e6)
        return None if self._ran_at is None else max(0.0, self._clock() - self._ran_at)

    def _record_metrics(self, elapsed: float) -> None:
        self._chunks_since_log += 1
        self._elapsed_since_log += elapsed
        if self._chunks_since_log >= LOG_EVERY_N_CHUNKS:
            metrics.info(
                "chunk_metrics",
                chunks=self._chunks_since_log,
                mean_ms=self._elapsed_since_log / self._chunks_since_log * 1000.0,
                model="bluediver",
            )
            self._chunks_since_log = 0
            self._elapsed_since_log = 0.0


def _signature(frame: np.ndarray) -> np.ndarray:
    """Reduce a frame to a small grid of mean brightness, for telling two frames apart."""
    height, width = frame.shape[:2]
    rows = np.linspace(0, height, SIGNATURE_SIDE + 1, dtype=int)
    cols = np.linspace(0, width, SIGNATURE_SIDE + 1, dtype=int)
    grey = frame.mean(axis=2, dtype=np.float32)
    return np.add.reduceat(np.add.reduceat(grey, rows[:-1], axis=0), cols[:-1], axis=1) / (
        np.diff(rows)[:, None] * np.diff(cols)[None, :]
    )


def _changed(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Which cells of two signatures differ by more than video compression noise."""
    return np.abs(a - b) > SIGNATURE_TOLERANCE


def _same(a: np.ndarray, b: np.ndarray, near: tuple[slice, slice] | None) -> bool:
    """Whether two signatures show the same screen, or the same part of it when ``near`` is given."""
    changed = _changed(a, b)
    return not (changed if near is None else changed[near]).any()


def _around(point: tuple[int, int], radius: int) -> tuple[slice, slice]:
    """The rows and columns of a signature within ``radius`` of a point on the 0 to 1000 grid."""
    x, y = (
        slice(
            max(0, (value - radius) * SIGNATURE_SIDE // 1000),
            min(SIGNATURE_SIDE, (value + radius) * SIGNATURE_SIDE // 1000 + 1),
        )
        for value in point
    )
    return y, x


def _point(actions: tuple[dict[str, Any], ...]) -> tuple[int, int] | None:
    """Where the last of ``actions`` acted; ``None`` for one that acts at no point, such as typing."""
    last = actions[-1]
    if "x" not in last:
        return None
    return last.get("x2", last["x"]), last.get("y2", last["y"])


def parse_answer(text: str) -> tuple[bool | None, bool]:
    """Read an utterance as a yes, a no, or ``None`` for neither, and whether it says more than that.

    Every phrase of it must be a yes for a yes. One that opens with a no is a
    no whatever follows, because refusing is the safe reading; what follows
    ("no, the other one") is for the pilot.
    """
    phrases = [phrase.strip() for phrase in re.split(r"[.,!?;]+", text.lower())]
    phrases = [phrase for phrase in phrases if phrase and phrase != "please"]
    if not phrases:
        return None, False
    if phrases[0] in NO_WORDS:
        return False, any(phrase not in NO_WORDS for phrase in phrases)
    return (True, False) if all(phrase in YES_WORDS for phrase in phrases) else (None, True)


def parse_echo(raw: str) -> tuple[int, str, int | None] | None:
    """Read the client's echo into ``(step, outcome, observation_time_us)``.

    ``None`` when the echo is absent or malformed: not JSON, no integer
    ``step``, or an ``outcome`` that is not one of the four. A missing outcome
    reads as ``ok``, and an ``observation_time_us`` that is not a non-negative
    integer reads as absent. A whole float is an integer here: clients receive
    every number in a message as a float, so an echoed ``step`` may be one.
    """
    if not raw:
        return None
    try:
        data = json.loads(raw)
        step = data["step"]
        outcome = data.get("outcome", "ok")
        observed = data.get("observation_time_us")
    except (ValueError, TypeError, KeyError, AttributeError, RecursionError):
        return None
    step, observed = _whole(step), _whole(observed)
    if type(step) is not int or outcome not in OUTCOMES:
        return None
    if type(observed) is not int or observed < 0:
        observed = None
    return step, outcome, observed


def _whole(value: object) -> object:
    """``value`` as an integer when it is a whole float, else unchanged."""
    return int(value) if isinstance(value, float) and value.is_integer() else value


def parse_desktop(raw: str) -> str:
    """Read the client's context into one line for the pilot; empty when absent or malformed."""
    if not raw:
        return ""
    try:
        data = json.loads(raw)
        parts = [data.get("app"), data.get("window")]
    except (ValueError, TypeError, AttributeError, RecursionError):
        return ""
    return " - ".join(part.strip()[:120] for part in parts if isinstance(part, str) and part.strip())
