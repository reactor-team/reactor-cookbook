"""Test the BlueDiver contract, its gates, and the model half's bookkeeping without a GPU."""

from __future__ import annotations

import asyncio
import json
from dataclasses import FrozenInstanceError
from typing import Any

import numpy as np
import pytest
from reactor_runtime import ApplicationError, CommandError, StepOutcome
from reactor_runtime.interface.model.contract import ModelContract

import bluediver as app_module
from bluediver import (
    CHECK_DONE,
    SETTLE_TIMEOUT_S,
    STUCK_AFTER,
    UNCHANGED,
    BlueDiver,
    parse_answer,
    parse_desktop,
    parse_echo,
)
from bluediver_model import (
    EVICTED,
    MAX_THOUGHT_CHARS,
    MAX_UTTERANCE_SAMPLES,
    SAMPLE_RATE,
    SYSTEM_PROMPT,
    TOOLS,
    Endpointer,
    BlueDiverInput,
    BlueDiverModel,
    BlueDiverResult,
    PilotReplyError,
    parse_call,
    reasoning,
    roll,
    to_actions,
    trim,
)
from bluediver_types import Actions, Approval, BlueDiverState, TaskStatus, Transcript

DESKTOP = np.full((90, 160, 3), 40, dtype=np.uint8)
MENU = DESKTOP.copy()
MENU[10:60, 20:90] = 220
CLICK = {"kind": "click", "x": 500, "y": 300, "label": "Calculator icon"}
SPEECH = (np.sin(np.arange(SAMPLE_RATE // 5) * 0.3) * 8000).astype(np.int16)
QUIET = np.zeros(SAMPLE_RATE // 5, np.int16)


def _chunk(*actions: dict[str, Any], confirm: bool = False) -> tuple[tuple[dict[str, Any], ...], bool]:
    return tuple(actions), confirm


class FakeModel:
    """The model half by shape: records inputs and returns scripted results."""

    def __init__(self) -> None:
        self.inputs: list[BlueDiverInput] = []
        self.resets = 0
        self.chunks: list[tuple[tuple[dict[str, Any], ...], bool]] = []
        self.heard: list[str] = []

    def begin(self) -> None:
        self.begun = getattr(self, "begun", 0) + 1

    def generate(self, input: BlueDiverInput) -> BlueDiverResult:
        self.inputs.append(input)
        heard = self.heard.pop(0) if self.heard and input.audio is not None else ""
        if input.frame is None:
            return BlueDiverResult(heard=heard, hearing=getattr(self, "hearing", ""))
        actions, confirm = self.chunks.pop(0) if self.chunks else _chunk(CLICK)
        return BlueDiverResult(
            heard=heard,
            task=input.task,
            actions=actions,
            note="clicking",
            thought="The calculator is in the dock.",
            confirm=confirm,
        )

    def reset(self) -> None:
        self.resets += 1


class _Frame:
    def __init__(self, data: np.ndarray, capture_time_us: int | None = None) -> None:
        self.data = data
        self.capture_time_us = capture_time_us


class _Track:
    """An inbound track by shape. A newest-first read empties the buffer; an oldest-first read takes one."""

    def __init__(self) -> None:
        self.pending: list[_Frame] = []

    def push(self, data: np.ndarray, capture_time_us: int | None = None) -> None:
        self.pending.append(_Frame(data, capture_time_us))

    def try_read(self, n: int = 1, mode: Any = None) -> list[_Frame] | None:
        if len(self.pending) < n:
            return None
        if mode is app_module.ReadMode.FIFO:
            frames, self.pending = self.pending[:n], self.pending[n:]
            return frames
        frames, self.pending = self.pending[-n:], []
        return frames


class _Media:
    def __init__(self) -> None:
        self.screen = _Track()
        self.mic = _Track()


class _Clock:
    def __init__(self) -> None:
        self.now = 100.0

    def __call__(self) -> float:
        return self.now


def _app() -> tuple[Any, FakeModel, _Media, list[Any], _Clock]:
    app = BlueDiver()
    model = FakeModel()
    app._engine = model
    app.state = BlueDiverState()
    media = _Media()
    app.media = media
    clock = _Clock()
    app._clock = clock
    messages: list[Any] = []

    async def record(message: Any) -> None:
        messages.append(message)

    app.send = record
    app.on_session_started()
    return app, model, media, messages, clock


def _refused(app: Any) -> None:
    with pytest.raises(ApplicationError):
        asyncio.run(app.process_input())


async def _step(app: Any) -> None:
    input = await app.process_input()
    result = app.generate(input)
    await app.process_output(StepOutcome(result=result, elapsed=0.2))


def _settle(app: Any, media: _Media, frame: np.ndarray = DESKTOP, capture_time_us: int | None = None) -> None:
    """Deliver a fresh frame twice: the first opens the gate's comparison, the second settles it."""
    _refused(app)
    media.screen.push(frame, capture_time_us)
    _refused(app)
    media.screen.push(frame, capture_time_us)


def _echo(step: int, outcome: str = "ok", observed: int | None = None) -> str:
    echo: dict[str, Any] = {"step": step, "outcome": outcome}
    if observed is not None:
        echo["observation_time_us"] = observed
    return json.dumps(echo)


def _start(app: Any, media: _Media, text: str = "open the calculator") -> None:
    asyncio.run(app.instruct(text))
    _settle(app, media)


# -- the client contract ---------------------------------------------------------


def test_contract() -> None:
    contract = ModelContract.of(BlueDiver)
    assert set(contract.commands) == {
        "instruct",
        "stop",
        "set_listening",
        "set_live_listening",
        "set_live_delay",
        "set_live_final",
        "set_desktop_json",
        "set_executed_json",
    }
    assert list(contract.tracks) == ["screen", "mic"]
    assert set(contract.messages) == {"actions", "transcript", "approval", "task_status"}


def test_state_starts_idle() -> None:
    state = BlueDiverState()
    assert (state._task, state._active, state._sent, state._echoed) == (0, False, -1, -1)
    assert state.listening is True


# -- commands ----------------------------------------------------------------------


def test_a_blank_instruction_is_refused_and_sends_nothing() -> None:
    app, model, _, messages, _ = _app()
    with pytest.raises(CommandError) as refused:
        asyncio.run(app.instruct("   "))
    assert refused.value.code == "empty_instruction"
    assert messages == []
    assert app.state._active is False
    assert model.inputs == []


def test_stop_without_a_task_is_refused() -> None:
    app, _, _, messages, _ = _app()
    with pytest.raises(CommandError) as refused:
        asyncio.run(app.stop())
    assert refused.value.code == "no_task"
    assert messages == []


def test_instruct_starts_a_task_and_stop_ends_it() -> None:
    app, _, _, messages, _ = _app()
    status = asyncio.run(app.instruct("  open the calculator "))
    assert isinstance(status, TaskStatus)
    assert (status.task, status.state, status.detail) == (1, "acting", "open the calculator")
    assert messages == [status]
    stopped = asyncio.run(app.stop())
    assert (stopped.task, stopped.state) == (1, "idle")
    assert app.state._active is False


def test_an_instruction_during_a_task_steers_it() -> None:
    app, model, media, _, _ = _app()
    _start(app, media)
    asyncio.run(_step(app))
    status = asyncio.run(app.instruct("use the scientific mode"))
    assert (status.task, status.detail) == (1, "open the calculator")
    app.state.executed_json = _echo(0)
    _settle(app, media, MENU)
    asyncio.run(_step(app))
    assert model.inputs[-1].task == 1
    assert model.inputs[-1].steer == "use the scientific mode"
    assert app.state._steer == ""


# -- process_input: the gates --------------------------------------------------------


def test_an_idle_session_is_refused_and_never_reaches_the_model() -> None:
    app, model, media, _, _ = _app()
    media.screen.push(DESKTOP)
    media.screen.push(DESKTOP)
    _refused(app)
    assert model.inputs == []


def test_first_chunk_needs_no_echo_but_a_settled_frame() -> None:
    app, model, media, messages, _ = _app()
    asyncio.run(app.instruct("open the calculator"))
    # A frame buffered before the instruction is not the screen the task starts from.
    media.screen.push(MENU)
    _refused(app)
    media.screen.push(DESKTOP)
    _refused(app)
    media.screen.push(MENU)
    _refused(app)
    media.screen.push(MENU)
    asyncio.run(_step(app))
    assert model.inputs[0].frame is MENU
    assert model.inputs[0].instruction == "open the calculator"
    sent = messages[-1]
    assert isinstance(sent, Actions)
    assert (sent.step, sent.task, sent.actions, sent.note, sent.confirm) == (0, 1, [CLICK], "clicking", False)
    assert sent.thought == "The calculator is in the dock."


def test_a_screen_that_keeps_changing_settles_on_the_timeout() -> None:
    app, model, media, _, clock = _app()
    asyncio.run(app.instruct("pause the video"))
    _refused(app)
    media.screen.push(DESKTOP)
    _refused(app)
    clock.now += SETTLE_TIMEOUT_S + 0.01
    media.screen.push(MENU)
    asyncio.run(_step(app))
    assert model.inputs[0].frame is MENU


def test_a_single_frame_of_a_still_screen_settles_on_the_timeout() -> None:
    app, model, media, _, clock = _app()
    asyncio.run(app.instruct("open the calculator"))
    _refused(app)
    media.screen.push(DESKTOP)
    _refused(app)
    clock.now += SETTLE_TIMEOUT_S + 0.01
    asyncio.run(_step(app))
    assert model.inputs[0].frame is DESKTOP


def test_second_chunk_waits_for_the_echo_to_advance() -> None:
    app, model, media, _, _ = _app()
    _start(app, media)
    asyncio.run(_step(app))
    assert app.state._sent == 0

    media.screen.push(MENU)
    media.screen.push(MENU)
    _refused(app)
    for stale in ("", "not json", _echo(-1), _echo(5), json.dumps({"step": 0, "outcome": "maybe"})):
        app.state.executed_json = stale
        _refused(app)
    assert len(model.inputs) == 1

    app.state.executed_json = _echo(0)
    _settle(app, media, MENU)
    asyncio.run(_step(app))
    assert (app.state._sent, app.state._echoed) == (1, 0)
    # The same echo again does not open the gate a second time, whatever frames arrive.
    media.screen.push(DESKTOP)
    media.screen.push(DESKTOP)
    _refused(app)
    assert len(model.inputs) == 2


def test_a_fresh_frame_is_one_captured_at_or_after_the_observation_time() -> None:
    app, model, media, _, clock = _app()
    _start(app, media)
    asyncio.run(_step(app))
    app.state.executed_json = _echo(0, observed=5_000)
    _refused(app)
    media.screen.push(DESKTOP, 4_000)
    _refused(app)
    media.screen.push(DESKTOP, 4_900)
    _refused(app)
    clock.now += SETTLE_TIMEOUT_S + 0.01
    _refused(app)
    assert len(model.inputs) == 1
    media.screen.push(MENU, 5_000)
    asyncio.run(_step(app))
    assert model.inputs[1].frame is MENU


def test_the_instruction_is_carried_until_the_pilot_has_taken_it() -> None:
    app, model, media, _, _ = _app()
    _start(app, media)
    asyncio.run(_step(app))
    app.state.executed_json = _echo(0)
    _settle(app, media, MENU)
    asyncio.run(_step(app))
    assert [input.instruction for input in model.inputs] == ["open the calculator", ""]
    with pytest.raises(FrozenInstanceError):
        model.inputs[0].task = 9


def test_the_pilot_is_told_when_it_is_getting_nowhere() -> None:
    app, model, media, _, _ = _app()
    _start(app, media)
    asyncio.run(_step(app))
    for step in range(STUCK_AFTER + 1):
        app.state.executed_json = _echo(step)
        _settle(app, media)
        asyncio.run(_step(app))
    told = [input.feedback for input in model.inputs[1:]]
    assert told[: STUCK_AFTER - 1] == [UNCHANGED] * (STUCK_AFTER - 1)
    assert told[STUCK_AFTER - 1].startswith(f"The last {STUCK_AFTER} actions changed nothing")
    assert told[STUCK_AFTER].startswith(f"The last {STUCK_AFTER + 1} actions changed nothing")
    # A change on the screen starts the count again.
    app.state.executed_json = _echo(STUCK_AFTER + 1)
    _settle(app, media, MENU)
    asyncio.run(_step(app))
    app.state.executed_json = _echo(STUCK_AFTER + 2)
    _settle(app, media, MENU)
    asyncio.run(_step(app))
    assert [input.feedback for input in model.inputs[-2:]] == ["", UNCHANGED]


def test_waiting_on_a_screen_that_is_loading_is_not_getting_nowhere() -> None:
    app, model, media, _, _ = _app()
    model.chunks = [_chunk({"kind": "wait", "ms": 500})] * (STUCK_AFTER + 2)
    _start(app, media)
    asyncio.run(_step(app))
    for step in range(STUCK_AFTER + 1):
        app.state.executed_json = _echo(step)
        _settle(app, media)
        asyncio.run(_step(app))
    assert {input.feedback for input in model.inputs[1:]} == {UNCHANGED}


def test_the_pilot_is_told_how_the_last_chunk_went() -> None:
    app, model, media, _, _ = _app()
    _start(app, media)
    asyncio.run(_step(app))
    app.state.executed_json = _echo(0, "denied")
    _settle(app, media, MENU)
    asyncio.run(_step(app))
    assert model.inputs[1].feedback.startswith("The user refused")

    app.state.executed_json = _echo(1)
    _settle(app, media, MENU)
    asyncio.run(_step(app))
    assert model.inputs[2].feedback == UNCHANGED

    app.state.executed_json = _echo(2)
    _settle(app, media, DESKTOP)
    asyncio.run(_step(app))
    assert model.inputs[3].feedback == ""


def test_the_desktop_context_reaches_the_pilot_as_one_line() -> None:
    app, model, media, _, _ = _app()
    app.state.desktop_json = json.dumps({"app": "Safari", "window": "Inbox"})
    _start(app, media)
    asyncio.run(_step(app))
    assert model.inputs[0].desktop == "Safari - Inbox"
    assert parse_desktop("not json") == ""
    assert parse_desktop(json.dumps({"app": 3})) == ""
    assert parse_desktop(json.dumps([1])) == ""


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("", None),
        ("{", None),
        (json.dumps({"step": 2, "outcome": "held"}), (2, "held", None)),
        (json.dumps([0]), None),
        (json.dumps({"outcome": "ok"}), None),
        (json.dumps({"step": 1.5}), None),
        (json.dumps({"step": True}), None),
        ('{"step": 1e309}', None),
        (json.dumps({"step": 2}), (2, "ok", None)),
        # As a hosted session delivers it to the client that echoes it.
        (json.dumps({"step": 2.0, "observation_time_us": 7.0}), (2, "ok", 7)),
        (json.dumps({"step": 2, "outcome": "interrupted", "observation_time_us": 7}), (2, "interrupted", 7)),
        (json.dumps({"step": 2, "observation_time_us": -1}), (2, "ok", None)),
    ],
)
def test_parse_echo(raw: str, expected: Any) -> None:
    assert parse_echo(raw) == expected


# -- process_output ----------------------------------------------------------------


DONE = {"kind": "done", "text": "The calculator is open."}


def test_the_pilot_checks_the_screen_before_a_task_is_done() -> None:
    app, model, media, messages, _ = _app()
    model.chunks = [_chunk(DONE), _chunk(CLICK), _chunk(DONE), _chunk(DONE)]
    _start(app, media)
    before = list(messages)
    asyncio.run(_step(app))
    # The first word that it is finished is not passed on, and needs no echo.
    assert messages == before
    assert (app.state._active, app.state._sent) == (True, -1)
    _settle(app, media)
    asyncio.run(_step(app))
    assert (model.inputs[1].feedback, model.inputs[1].instruction) == (CHECK_DONE, "")
    assert messages[-1].actions == [CLICK]

    # It carried on, so its next word is a first word again.
    app.state.executed_json = _echo(0)
    _settle(app, media, MENU)
    asyncio.run(_step(app))
    assert app.state._active is True
    _settle(app, media, MENU)
    asyncio.run(_step(app))
    assert model.inputs[3].feedback == CHECK_DONE
    assert messages[-1].state == "done"


def test_a_new_task_does_not_inherit_the_check() -> None:
    app, model, media, messages, _ = _app()
    model.chunks = [_chunk(DONE), _chunk(DONE)]
    _start(app, media)
    asyncio.run(_step(app))
    asyncio.run(app.stop())
    _start(app, media, "something else")
    asyncio.run(_step(app))
    assert model.inputs[-1].feedback == ""
    assert app.state._active is True


def test_something_moving_elsewhere_neither_delays_a_step_nor_hides_a_miss() -> None:
    app, model, media, _, _ = _app()
    low = {"kind": "click", "x": 900, "y": 900, "label": "Save button"}
    model.chunks = [_chunk(low), _chunk({"kind": "type", "text": "hi"})]
    _start(app, media)
    asyncio.run(_step(app))
    app.state.executed_json = _echo(0)
    _refused(app)
    for brightness in (90, 160):
        playing = DESKTOP.copy()
        playing[:20, :40] = brightness
        media.screen.push(playing)
        if brightness == 90:
            _refused(app)
    asyncio.run(_step(app))
    assert model.inputs[1].feedback == UNCHANGED

    # Typing acts at no point, so the whole screen is compared again.
    app.state.executed_json = _echo(1)
    _refused(app)
    for brightness in (90, 160):
        playing = DESKTOP.copy()
        playing[:20, :40] = brightness
        media.screen.push(playing)
        _refused(app)


def test_an_effect_far_from_the_action_is_an_effect() -> None:
    # A calculator's button is at one end and its display at the other.
    app, model, media, _, _ = _app()
    model.chunks = [_chunk({"kind": "click", "x": 900, "y": 900, "label": "7"})]
    _start(app, media)
    asyncio.run(_step(app))
    app.state.executed_json = _echo(0)
    shown = DESKTOP.copy()
    shown[:10, :20] = 200
    _settle(app, media, shown)
    asyncio.run(_step(app))
    assert model.inputs[1].feedback == ""


def test_a_done_action_finishes_the_task() -> None:
    app, model, media, messages, _ = _app()
    model.chunks = [_chunk(DONE), _chunk(DONE)]
    _start(app, media)
    asyncio.run(_step(app))
    _settle(app, media)
    asyncio.run(_step(app))
    assert isinstance(messages[-2], Actions)
    status = messages[-1]
    assert (status.state, status.detail) == ("done", "The calculator is open.")
    assert app.state._active is False
    # The finished task's last chunk is not waited on by the next one.
    asyncio.run(app.instruct("close it"))
    _settle(app, media, MENU)
    asyncio.run(_step(app))
    assert model.inputs[-1].task == 2
    assert messages[-1].step == 1


def test_a_rejected_reply_is_not_a_chunk_and_asks_again() -> None:
    app, model, media, messages, _ = _app()
    _start(app, media)
    asyncio.run(app.process_input())
    before = list(messages)
    asyncio.run(app.process_output(StepOutcome(error=PilotReplyError("not JSON"), elapsed=0.1)))
    assert messages == before
    assert app.state._sent == -1
    assert app.state._instruction_taken is False
    _settle(app, media)
    asyncio.run(_step(app))
    assert model.inputs[-1].instruction == "open the calculator"
    assert messages[-1].step == 0


def test_any_other_model_error_ends_the_step_loudly() -> None:
    app, _, media, _, _ = _app()
    _start(app, media)
    asyncio.run(app.process_input())
    with pytest.raises(RuntimeError, match="out of memory"):
        asyncio.run(app.process_output(StepOutcome(error=RuntimeError("out of memory"), elapsed=0.1)))
    assert app.state._sent == -1


def test_session_end_resets_the_model() -> None:
    app, model, media, _, _ = _app()
    media.mic.push(SPEECH[None, :])
    asyncio.run(_step(app))
    app.on_session_ended()
    assert model.resets == 1
    assert app._audio == []


# -- speech --------------------------------------------------------------------------


def test_speech_alone_is_a_step_that_only_listens() -> None:
    app, model, media, messages, _ = _app()
    media.mic.push(SPEECH[None, :])
    asyncio.run(_step(app))
    assert model.inputs[0].frame is None
    assert model.inputs[0].audio.shape == (SPEECH.size,)
    # Nothing is sent until an utterance has ended.
    assert messages == []


def test_too_little_audio_waits_for_more() -> None:
    app, model, media, _, _ = _app()
    media.mic.push(SPEECH[None, :800])
    _refused(app)
    media.mic.push(SPEECH[None, :SPEECH.size])
    asyncio.run(_step(app))
    assert model.inputs[0].audio.size == 800 + SPEECH.size


def test_audio_is_discarded_while_not_listening() -> None:
    app, model, media, _, _ = _app()
    app.state.listening = False
    media.mic.push(SPEECH[None, :])
    _refused(app)
    assert media.mic.pending == []
    app.state.listening = True
    _refused(app)
    assert model.inputs == []


def test_what_is_being_said_is_sent_on_and_nothing_is_done_about_it() -> None:
    app, model, media, messages, _ = _app()
    model.hearing = "Click A. No, wait"
    media.mic.push(SPEECH[None, :])
    asyncio.run(_step(app))
    (sent,) = messages
    assert isinstance(sent, Transcript) and (sent.text, sent.partial) == ("Click A. No, wait", True)
    assert app.state._active is False and app.state._task == 0


def test_stop_is_urgent_only_while_a_task_runs() -> None:
    app, model, media, _, _ = _app()
    assert model.begun == 1, "the session's start is passed on, so the listener can connect"
    media.mic.push(SPEECH[None, :])
    asyncio.run(_step(app))
    assert model.inputs[-1].urgent == frozenset()
    _start(app, media)
    asyncio.run(_step(app))
    assert "stop" in model.inputs[-1].urgent
    media.mic.push(SPEECH[None, :])
    asyncio.run(_step(app))
    assert model.inputs[-1].frame is None and "stop" in model.inputs[-1].urgent


def test_a_finished_utterance_starts_a_task() -> None:
    app, model, media, messages, _ = _app()
    model.heard = ["Open the calculator."]
    media.mic.push(SPEECH[None, :])
    asyncio.run(_step(app))
    kinds = [type(message) for message in messages]
    assert kinds == [Transcript, TaskStatus]
    assert messages[0].text == "Open the calculator."
    assert (messages[1].task, messages[1].state, messages[1].detail) == (1, "acting", "Open the calculator.")
    _settle(app, media)
    asyncio.run(_step(app))
    assert model.inputs[-1].instruction == "Open the calculator."


def test_saying_stop_ends_the_task() -> None:
    app, model, media, messages, _ = _app()
    _start(app, media)
    asyncio.run(_step(app))
    model.heard = ["Stop."]
    media.mic.push(SPEECH[None, :])
    asyncio.run(_step(app))
    assert (messages[-1].state, messages[-1].detail) == ("idle", "stopped")
    assert app.state._active is False


@pytest.mark.parametrize("action", [CLICK, DONE], ids=["click", "checked_completion"])
def test_spoken_stop_wins_over_actions_from_the_same_step(action: dict[str, Any]) -> None:
    app, model, media, messages, _ = _app()
    _start(app, media)
    if action == DONE:
        model.chunks = [_chunk(DONE)]
        asyncio.run(_step(app))
        _settle(app, media)
        assert app.state._checking
    messages.clear()
    model.chunks = [_chunk(action)]
    model.heard = ["STOP!"]
    media.mic.push(SPEECH)
    asyncio.run(_step(app))
    assert messages == [Transcript(text="STOP!"), TaskStatus(task=1, state="idle", detail="stopped")]
    assert (app.state._task, app.state._active, app.state._checking, app.state._sent) == (1, False, False, -1)
    _refused(app)


def test_spoken_stop_after_the_task_ended_does_not_start_another_task() -> None:
    app, model, media, messages, _ = _app()
    _start(app, media)
    asyncio.run(app.stop())
    messages.clear()
    model.heard = ["Stop."]
    media.mic.push(SPEECH)
    asyncio.run(_step(app))
    assert messages == [Transcript(text="Stop.")]
    assert (app.state._task, app.state._active) == (1, False)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Yes.", (True, False)),
        ("Yes, go ahead!", (True, False)),
        ("Yes, please.", (True, False)),
        ("Please.", (None, False)),
        ("No.", (False, False)),
        ("No, the other one.", (False, True)),
        ("Yes, but the other one.", (None, True)),
        ("Open the calculator.", (None, True)),
        ("...", (None, False)),
    ],
)
def test_parse_answer(text: str, expected: Any) -> None:
    assert parse_answer(text) == expected


def test_a_no_that_says_more_refuses_and_steers() -> None:
    app, model, media, messages, _ = _app()
    _start(app, media)
    asyncio.run(_step(app))
    model.heard = ["No, the other one."]
    media.mic.push(SPEECH[None, :])
    asyncio.run(_step(app))
    assert (messages[-2].step, messages[-2].approved) == (0, False)
    assert app.state._steer == "No, the other one."


@pytest.mark.parametrize("flagged", [True, False])
def test_a_spoken_answer_is_an_approval_until_the_chunk_is_echoed(flagged: bool) -> None:
    # The client may be asking for a rule of its own about a chunk that was not flagged.
    app, model, media, messages, _ = _app()
    model.chunks = [_chunk(CLICK, confirm=flagged)]
    _start(app, media, "send the email")
    asyncio.run(_step(app))
    assert messages[-1].confirm is flagged

    model.heard = ["Yes."]
    media.mic.push(SPEECH[None, :])
    asyncio.run(_step(app))
    approval = messages[-1]
    assert isinstance(approval, Approval)
    assert (approval.step, approval.approved) == (0, True)
    assert app.state._steer == ""

    # Once the chunk is echoed, "no" is no longer an answer: it steers the task.
    app.state.executed_json = _echo(0)
    model.heard = ["No."]
    media.mic.push(SPEECH[None, :])
    asyncio.run(_step(app))
    assert isinstance(messages[-1], TaskStatus)
    assert app.state._steer == "No."


# -- the model half ------------------------------------------------------------------


class FakePilot:
    def __init__(self, *replies: str) -> None:
        self.replies = list(replies)
        self.calls: list[list[dict[str, Any]]] = []
        self.thought: list[bool] = []
        self.budgets: list[int] = []

    def complete(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]], think: bool, max_tokens: int) -> str:
        assert tools is TOOLS
        self.calls.append(list(messages))
        self.thought.append(think)
        self.budgets.append(max_tokens)
        return self.replies.pop(0)


class FakeListener:
    def __init__(self, text: str = "open the calculator", error: Exception | None = None) -> None:
        self.text = text
        self.error = error
        self.heard: list[int] = []

    def transcribe(self, samples: np.ndarray) -> str:
        self.heard.append(samples.size)
        if self.error is not None:
            raise self.error
        return self.text


def _call(name: str, **arguments: Any) -> str:
    """A tool call as the checkpoint writes it."""
    parameters = "".join(f"<parameter={key}>\n{value}\n</parameter>\n" for key, value in arguments.items())
    return f"<tool_call>\n<function={name}>\n{parameters}</function>\n</tool_call>"


CALL = _call("click", element="Calculator icon", x=500, y=300)


def _model(*replies: str, listener: FakeListener | None = None) -> tuple[BlueDiverModel, FakePilot]:
    model = BlueDiverModel()
    pilot = FakePilot(*replies)
    model._pilot = pilot
    model._listener = listener or FakeListener()
    return model, pilot


def _roles(messages: list[dict[str, Any]]) -> list[str]:
    return [message["role"] for message in messages]


def test_the_tools_are_the_pilots_own_where_it_publishes_them() -> None:
    by_name = {tool["function"]["name"]: tool["function"] for tool in TOOLS}
    assert list(by_name) == ["click", "double_click", "right_click", "write", "key", "scroll", "drag", "wait", "answer"]
    click = by_name["click"]
    assert click["description"] == "Click at (x, y) coordinates"
    assert click["parameters"]["required"] == ["element", "x", "y"]
    assert click["parameters"]["properties"]["x"]["description"] == "X coordinate as integer in [0, 1000]"
    assert by_name["answer"]["parameters"]["required"] == ["content"]


def test_generate_reads_only_its_input_and_grows_the_conversation_by_appending() -> None:
    model, pilot = _model(CALL, _call("write", content="2+2", press_enter="true"))
    first = model.generate(BlueDiverInput(frame=DESKTOP, task=1, instruction="add two and two", desktop="Calculator"))
    assert (first.task, first.actions, first.note, first.confirm) == (1, (CLICK,), "Calculator icon", False)
    second = model.generate(BlueDiverInput(frame=MENU, task=1))
    assert second.actions == ({"kind": "type", "text": "2+2"}, {"kind": "key", "keys": "return"})

    opening, following = pilot.calls
    assert opening[0] == {"role": "system", "content": SYSTEM_PROMPT}
    assert opening[1] == {"role": "user", "content": "add two and two"}
    text, image, closing = opening[2]["content"]
    assert text == {"type": "text", "text": "Frontmost: Calculator\n<observation>\n"}
    assert image["image"] is DESKTOP
    assert closing == {"type": "text", "text": "\n</observation>"}

    # Everything the first call sent is the prefix of the second.
    assert following[:3] == opening
    assert _roles(following) == ["system", "user", "user", "assistant", "tool", "user"]
    call = following[3]["tool_calls"][0]
    assert call["function"] == {"name": "click", "arguments": {"element": "Calculator icon", "x": "500", "y": "300"}}
    assert following[4] == {"role": "tool", "tool_call_id": call["id"], "content": "Action sent. Check the result."}
    assert following[5]["content"][0]["text"] == "<observation>\n"


def test_final_check_keeps_the_request_and_reads_a_fresh_frame_without_the_draft() -> None:
    draft = "The value is 12."
    corrected = "The value is 10."
    model, pilot = _model(_call("answer", content=draft), _call("answer", content=corrected))
    model.generate(BlueDiverInput(frame=DESKTOP, task=1, instruction="Read the value."))
    result = model.generate(BlueDiverInput(frame=MENU, task=1, feedback=CHECK_DONE, checking=True))
    check = pilot.calls[-1]
    assert _roles(check) == ["system", "user", "user"]
    assert check[1]["content"] == "Read the value."
    assert CHECK_DONE in check[-1]["content"][0]["text"]
    assert draft not in str(check)
    assert check[-1]["content"][1]["image"] is MENU
    assert pilot.thought[-1]
    assert result.actions == ({"kind": "done", "text": corrected},)


def test_check_preserves_unchanged_evidence_until_an_action_changes_the_screen() -> None:
    app, model, media, _, _ = _app()
    model.chunks = [_chunk(CLICK), _chunk(CLICK), _chunk(DONE), _chunk(CLICK), _chunk(DONE), _chunk(DONE)]
    _start(app, media)
    asyncio.run(_step(app))
    for step in (0, 1):
        app.state.executed_json = _echo(step)
        _settle(app, media)
        asyncio.run(_step(app))
    _settle(app, media)
    asyncio.run(_step(app))
    assert model.inputs[-1].checking
    assert "no visible effect: 2" in model.inputs[-1].feedback
    app.state.executed_json = _echo(2)
    _settle(app, media, MENU)
    asyncio.run(_step(app))
    assert not model.inputs[-1].checking
    _settle(app, media, MENU)
    asyncio.run(_step(app))
    assert model.inputs[-1].feedback == CHECK_DONE


@pytest.mark.parametrize("outcome", ["ok", "denied", "failed"])
def test_check_drops_stale_misses_after_a_delayed_change_or_a_refusal(outcome: str) -> None:
    app, model, media, _, _ = _app()
    model.chunks = [_chunk(CLICK), _chunk(CLICK), _chunk(DONE), _chunk(DONE)]
    _start(app, media)
    asyncio.run(_step(app))
    for step, status in enumerate(["ok", outcome]):
        app.state.executed_json = _echo(step, status)
        _settle(app, media)
        asyncio.run(_step(app))
    _settle(app, media, MENU if outcome == "ok" else DESKTOP)
    asyncio.run(_step(app))
    assert model.inputs[-1].feedback == CHECK_DONE


def test_check_can_select_another_day_without_replaying_a_draft_or_losing_steering() -> None:
    model, pilot = _model(_call("answer", content="Tomorrow"), _call("click", element="Today", x=400, y=200), CALL)
    model.generate(BlueDiverInput(frame=DESKTOP, task=1, instruction="Read the forecast", steer="tonight"))
    result = model.generate(BlueDiverInput(frame=DESKTOP, task=1, checking=True, feedback=CHECK_DONE))
    assert result.actions[0]["label"] == "Today"
    assert "The user adds: tonight" in pilot.calls[-1][-1]["content"][0]["text"]
    model.generate(BlueDiverInput(frame=MENU, task=1))
    assert _roles(pilot.calls[-1]) == ["system", "user", "user", "assistant", "tool", "user"]
    assert "Tomorrow" not in str(pilot.calls[-1])


def test_check_keeps_the_last_tool_refusal_even_after_a_bad_reply() -> None:
    model, pilot = _model(CALL, _call("answer", content="Done"), "bad reply", _call("answer", content="Refused"))
    model.generate(BlueDiverInput(frame=DESKTOP, task=1, instruction="Open"))
    refused = app_module.OUTCOMES["denied"]
    model.generate(BlueDiverInput(frame=DESKTOP, task=1, feedback=refused))
    check = BlueDiverInput(frame=MENU, task=1, checking=True, feedback=CHECK_DONE)
    with pytest.raises(PilotReplyError):
        model.generate(check)
    model.generate(check)
    assert pilot.calls[-1][-2]["content"] == refused
    assert CHECK_DONE in pilot.calls[-1][-1]["content"][0]["text"]


def test_the_pilot_reasons_only_when_a_step_brings_something_new_in_words() -> None:
    model, pilot = _model(CALL, CALL, CALL, CALL)
    model.generate(BlueDiverInput(frame=DESKTOP, task=1, instruction="open the calculator"))
    model.generate(BlueDiverInput(frame=DESKTOP, task=1))
    model.generate(BlueDiverInput(frame=DESKTOP, task=1, feedback=UNCHANGED))
    model.generate(BlueDiverInput(frame=DESKTOP, task=1, steer="the scientific one"))
    assert pilot.thought == [True, False, True, True]
    assert pilot.budgets == [1624, 600, 1624, 1624]
    # The news reaches the pilot where the conversation format puts it.
    assert pilot.calls[2][-2]["content"] == UNCHANGED
    assert pilot.calls[3][-1]["content"][0]["text"] == "The user adds: the scientific one\n<observation>\n"


def test_a_new_task_starts_a_fresh_conversation_and_reset_forgets_it() -> None:
    model, pilot = _model(CALL, CALL, CALL)
    model.generate(BlueDiverInput(frame=DESKTOP, task=1, instruction="first"))
    model.generate(BlueDiverInput(frame=DESKTOP, task=2, instruction="second"))
    assert _roles(pilot.calls[1]) == ["system", "user", "user"]
    assert pilot.calls[1][1]["content"] == "second"
    model.reset()
    assert model.generate(BlueDiverInput()).task == 0
    model.generate(BlueDiverInput(frame=DESKTOP, task=2, instruction="second"))
    assert len(pilot.calls[2]) == 3


def test_a_bad_reply_raises_and_leaves_no_unanswered_observation() -> None:
    model, pilot = _model("I will click the button.", CALL)
    with pytest.raises(PilotReplyError):
        model.generate(BlueDiverInput(frame=DESKTOP, task=1, instruction="go"))
    # The application carries the instruction until a chunk is sent; the
    # conversation holds it once.
    model.generate(BlueDiverInput(frame=DESKTOP, task=1, instruction="go"))
    assert _roles(pilot.calls[1]) == ["system", "user", "user"]
    assert pilot.calls[1][1]["content"] == "go"


def test_a_remark_that_got_a_bad_reply_is_said_again_until_one_is_usable() -> None:
    model, pilot = _model(CALL, "Sure.", CALL, CALL)
    model.generate(BlueDiverInput(frame=DESKTOP, task=1, instruction="go"))
    with pytest.raises(PilotReplyError):
        model.generate(BlueDiverInput(frame=DESKTOP, task=1, steer="the blue one"))
    model.generate(BlueDiverInput(frame=DESKTOP, task=1, steer="on the left"))
    model.generate(BlueDiverInput(frame=DESKTOP, task=1))
    openings = [call[-1]["content"][0]["text"] for call in pilot.calls]
    assert openings[2] == "The user adds: the blue one on the left\n<observation>\n"
    assert openings[3] == "<observation>\n"
    assert pilot.thought == [True, True, True, False]


def test_a_click_on_something_final_asks_for_confirmation() -> None:
    model, _ = _model(
        _call("click", element="Blue Send button in the compose window", x=900, y=950),
        _call("click", element="Search field", x=10, y=10),
        _call("double_click", element="Empty Trash", x=10, y=10),
    )
    results = [model.generate(BlueDiverInput(frame=DESKTOP, task=1, instruction="go" if step == 0 else "")) for step in range(3)]
    assert [result.confirm for result in results] == [True, False, True]


def test_an_unloaded_model_says_so() -> None:
    model = BlueDiverModel()
    with pytest.raises(RuntimeError, match="not loaded"):
        model.generate(BlueDiverInput(frame=DESKTOP, task=1))
    # With no listener, speech is off: audio is ignored, not an error.
    assert model.generate(BlueDiverInput(audio=SPEECH)) == BlueDiverResult()


def test_a_result_carries_the_pilots_reasoning_when_it_reasoned() -> None:
    model, _ = _model("<think>\nThe icon is in the dock.\n</think>\n\n" + CALL, CALL)
    first = model.generate(BlueDiverInput(frame=DESKTOP, task=1, instruction="open the calculator"))
    assert first.thought == "The icon is in the dock."
    assert model.generate(BlueDiverInput(frame=DESKTOP, task=1)).thought == ""
    long = "<think>" + "a" * 5000 + " so I click the icon.</think>" + CALL
    assert reasoning(long).endswith("so I click the icon.") and len(reasoning(long)) == MAX_THOUGHT_CHARS


def test_parse_call_drops_the_reasoning_and_takes_the_first_call() -> None:
    reply = "<think>\nThe icon is in the dock. <function=answer> is not needed.\n</think>\n\n" + CALL + _call("key", keys="return")
    assert parse_call(reply) == ("click", {"element": "Calculator icon", "x": "500", "y": "300"})
    multiline = _call("write", content="line one\nline two")
    assert parse_call(multiline)[1] == {"content": "line one\nline two"}
    with pytest.raises(PilotReplyError, match="no tool call"):
        parse_call("<think>hm</think>\nI cannot do that.")


@pytest.mark.parametrize(
    ("name", "arguments", "actions", "note"),
    [
        ("click", {"element": "OK", "x": "10", "y": 20}, ({"kind": "click", "x": 10, "y": 20, "label": "OK"},), "OK"),
        ("double_click", {"element": "File", "x": 1, "y": 2}, ({"kind": "click", "x": 1, "y": 2, "label": "File", "count": 2},), "File"),
        ("right_click", {"element": "File", "x": 1, "y": 2}, ({"kind": "click", "x": 1, "y": 2, "label": "File", "button": "right"},), "File"),
        ("write", {"content": "hi"}, ({"kind": "type", "text": "hi"},), "typing"),
        ("write", {"content": "hi", "press_enter": True}, ({"kind": "type", "text": "hi"}, {"kind": "key", "keys": "return"}), "typing"),
        ("key", {"keys": "cmd+c"}, ({"kind": "key", "keys": "cmd+c"},), "cmd+c"),
        ("scroll", {"element": "page", "x": 500, "y": 500, "direction": "down", "amount": "3"}, ({"kind": "scroll", "x": 500, "y": 500, "dx": 0, "dy": -3},), "scrolling down"),
        ("scroll", {"element": "page", "x": 5, "y": 5, "direction": "right", "amount": 99}, ({"kind": "scroll", "x": 5, "y": 5, "dx": 20, "dy": 0},), "scrolling right"),
        ("drag", {"element": "slider", "x": 1, "y": 2, "to_x": 3, "to_y": 4}, ({"kind": "drag", "x": 1, "y": 2, "x2": 3, "y2": 4, "label": "slider"},), "slider"),
        ("wait", {"seconds": "1.5"}, ({"kind": "wait", "ms": 1500},), "waiting"),
        ("wait", {"seconds": 60}, ({"kind": "wait", "ms": 5000},), "waiting"),
        ("answer", {"content": "It is 4."}, ({"kind": "done", "text": "It is 4."},), "done"),
    ],
)
def test_to_actions(name: str, arguments: dict[str, Any], actions: Any, note: str) -> None:
    assert to_actions(name, arguments) == (actions, note)


@pytest.mark.parametrize(
    ("name", "arguments"),
    [
        ("launch", {"app": "Mail"}),
        ("click", {"element": "OK", "x": 5}),
        ("click", {"element": "OK", "x": 5, "y": 1001}),
        ("click", {"element": "OK", "x": "left", "y": 10}),
        ("click", {"element": 7, "x": 5, "y": 10}),
        ("scroll", {"element": "page", "x": 5, "y": 5, "direction": "sideways", "amount": 3}),
        ("wait", {"seconds": "a while"}),
        ("write", {}),
    ],
)
def test_to_actions_rejects(name: str, arguments: dict[str, Any]) -> None:
    with pytest.raises(PilotReplyError):
        to_actions(name, arguments)


def _conversation(frames: int) -> list[dict[str, Any]]:
    model, pilot = _model(*[CALL] * frames)
    for step in range(frames):
        model.generate(BlueDiverInput(frame=DESKTOP, task=1, instruction="go" if step == 0 else ""))
    return model._messages


def _images(messages: list[dict[str, Any]]) -> list[bool]:
    return [
        any(part["type"] == "image" for part in message["content"])
        for message in messages
        if isinstance(message["content"], list)
    ]


def test_roll_evicts_in_one_go_and_leaves_its_input_alone() -> None:
    def frame(index: int) -> dict[str, Any]:
        return {"role": "user", "content": [{"type": "text", "text": f"turn {index}"}, {"type": "image", "image": DESKTOP}]}

    within = [frame(index) for index in range(3)]
    assert roll(within, max_frames=3, keep_frames=1) is within
    over = [frame(index) for index in range(4)]
    rolled = roll(over, max_frames=3, keep_frames=1)
    assert _images(rolled) == [False, False, False, True]
    assert rolled[0]["content"] == [{"type": "text", "text": "turn 0"}, {"type": "text", "text": EVICTED}]
    assert _images(over) == [True, True, True, True]


def test_the_conversation_holds_at_most_the_frames_it_is_allowed() -> None:
    # Three frames, then a roll down to one, then two steps that only append.
    assert _images(_conversation(3)) == [True, True, True]
    assert _images(_conversation(4)) == [False, False, False, True]
    assert _images(_conversation(6)) == [False, False, False, True, True, True]


def test_trim_keeps_the_task_and_starts_the_rest_at_an_observation() -> None:
    messages = _conversation(8)
    assert trim(messages, max_turns=40) is messages
    trimmed = trim(messages, max_turns=10)
    assert trimmed[:2] == messages[:2]
    kept = trimmed[2:]
    assert 0 < len(kept) <= 5
    assert kept == messages[-len(kept) :]
    assert _roles(kept)[0] == "user" and isinstance(kept[0]["content"], list)


def test_endpointer_ends_an_utterance_after_speech_then_quiet() -> None:
    endpointer = Endpointer(silence_s=0.4, threshold=0.01)
    assert endpointer.feed(QUIET) is False
    assert endpointer.speaking is False
    assert endpointer.feed(SPEECH) is False
    assert endpointer.speaking is True
    assert endpointer.feed(QUIET) is False
    assert endpointer.feed(SPEECH) is False
    assert endpointer.feed(QUIET) is False
    assert endpointer.feed(QUIET) is True
    assert endpointer.speaking is False


def test_an_utterance_is_transcribed_once_when_it_ends() -> None:
    listener = FakeListener()
    model, _ = _model(listener=listener)
    assert model.generate(BlueDiverInput(audio=QUIET)) == BlueDiverResult()
    for audio in (SPEECH, SPEECH, QUIET, QUIET):
        assert model.generate(BlueDiverInput(audio=audio)).heard == ""
    assert listener.heard == []

    ended = model.generate(BlueDiverInput(audio=QUIET))
    assert ended.heard == "open the calculator"
    # The utterance opens with the audio from just before its first speech.
    assert listener.heard == [QUIET[-4800:].size + 2 * SPEECH.size + 3 * QUIET.size]
    assert model.generate(BlueDiverInput(audio=QUIET)) == BlueDiverResult()
    assert listener.heard == [listener.heard[0]]


def test_urgent_stop_skips_the_pilot_and_the_next_task_gets_its_own_frame_and_words() -> None:
    app, _, media, messages, _ = _app()
    model, pilot = _model(CALL, listener=FakeListener(text="Cancel!"))
    app._engine = model
    asyncio.run(app.instruct("Open the calendar"))
    for audio in (SPEECH, QUIET, QUIET):
        media.mic.push(audio)
        asyncio.run(_step(app))
    _settle(app, media)
    media.mic.push(QUIET)
    asyncio.run(_step(app))
    assert pilot.calls == []
    assert messages[-1] == TaskStatus(task=1, state="idle", detail="stopped")
    asyncio.run(app.instruct("Open the calculator"))
    asyncio.run(app.instruct("Use the icon"))
    _settle(app, media, MENU)
    asyncio.run(_step(app))
    assert (messages[-1].task, messages[-1].step) == (2, 0)
    assert pilot.calls[0][1]["content"] == "Open the calculator"
    assert "The user adds: Use the icon" in pilot.calls[0][2]["content"][0]["text"]
    assert pilot.calls[0][2]["content"][1]["image"] is MENU


def test_noise_the_listener_finds_no_words_in_is_not_an_utterance() -> None:
    model, _ = _model(listener=FakeListener(text="  "))
    for audio in (SPEECH, QUIET, QUIET, QUIET):
        result = model.generate(BlueDiverInput(audio=audio))
    assert result.heard == ""


def test_a_listener_that_cannot_be_reached_loses_the_utterance_not_the_session() -> None:
    listener = FakeListener(error=TimeoutError("timed out"))
    model, _ = _model(CALL, listener=listener)
    for audio in (SPEECH, QUIET, QUIET, QUIET):
        result = model.generate(BlueDiverInput(audio=audio))
    assert result.heard == ""
    assert len(listener.heard) == 1
    assert model.generate(BlueDiverInput(frame=DESKTOP, task=1, instruction="go")).actions == (CLICK,)


def test_an_utterance_that_never_stops_is_ended_at_its_longest() -> None:
    model, _ = _model()
    heard = ""
    for _ in range(MAX_UTTERANCE_SAMPLES // SPEECH.size + 1):
        heard = model.generate(BlueDiverInput(audio=SPEECH)).heard
        if heard:
            break
    assert heard == "open the calculator"


def test_skipped_navigation_retries_without_an_echo_and_still_hears_stop() -> None:
    app, model, media, messages, _ = _app()
    _start(app, media, "Tonight's weather")
    before = list(messages)
    model.chunks = [_chunk()]
    asyncio.run(_step(app))
    assert messages == before
    _settle(app, media)
    retry = asyncio.run(app.process_input())
    assert retry.feedback == ""
    result = BlueDiverResult(actions=(), heard="stop", task=retry.task)
    asyncio.run(app.process_output(StepOutcome(result=result, elapsed=0.1)))
    assert messages[-1].detail == "stopped"
    assert app.state._sent == -1


def test_tonight_rejects_tomorrow_and_keeps_the_date_across_unit_changes() -> None:
    wrong = _call("click", element="Tomorrow tab", x=400, y=200)
    today = _call("click", element="Today tab", x=200, y=200)
    model, pilot = _model(wrong, today, wrong)
    first = model.generate(BlueDiverInput(frame=DESKTOP, task=1, instruction="Tonight's forecast?"))
    assert first.actions == ()
    retry = model.generate(BlueDiverInput(frame=DESKTOP, task=1, steer="in Celsius"))
    assert retry.actions[0]["label"] == "Today tab"
    assert "Requested forecast tab: Today" in pilot.calls[-1][-1]["content"][0]["text"]
    changed = model.generate(BlueDiverInput(frame=MENU, task=1, steer="Tomorrow instead"))
    assert changed.actions[0]["label"] == "Tomorrow tab"


def test_conflicting_navigation_is_bounded_and_cannot_leak_into_another_task() -> None:
    wrong = _call("click", element="Domani", x=400, y=200)
    model, pilot = _model(wrong, wrong, wrong)
    assert model.generate(BlueDiverInput(frame=MENU, task=1, instruction="Weather today")).actions == ()
    result = model.generate(BlueDiverInput(frame=MENU, task=1))
    assert result.actions[0]["kind"] == "done"
    assert "could not verify" in result.actions[0]["text"]
    other = model.generate(BlueDiverInput(frame=MENU, task=2, instruction="Click Domani"))
    assert other.actions[0]["label"] == "Domani"


@pytest.mark.parametrize("query", ["Compare weather today and tomorrow", "Type 'forecast tonight'", "Open the forecast"])
def test_no_day_override_for_ambiguous_or_unrelated_tasks(query: str) -> None:
    model, pilot = _model(_call("click", element="Tomorrow", x=100, y=200))
    result = model.generate(BlueDiverInput(frame=MENU, task=1, instruction=query))
    assert result.actions[0]["label"] == "Tomorrow"
    assert "Requested forecast tab" not in pilot.calls[-1][-1]["content"][0]["text"]
