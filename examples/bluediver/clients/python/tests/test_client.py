"""Test the client's loop against a fake session: no network, no desktop, no permissions."""

from __future__ import annotations

import asyncio
import json
import time
from typing import Any

import numpy as np
import pytest

import bluediver_client
from computers import SyntheticComputer, to_pixels
from bluediver_client import ConfirmRules, BlueDiverClient, normalize_keys


class FakeTrack:
    def __init__(self) -> None:
        self.frames: list[tuple[Any, dict[str, Any]]] = []

    def push_frame(self, data: Any, **options: Any) -> None:
        self.frames.append((data, options))


def _as_delivered(value: Any) -> Any:
    """A message's data as the SDK hands it over: every number is a float."""
    if isinstance(value, dict):
        return {key: _as_delivered(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_as_delivered(item) for item in value]
    return float(value) if type(value) is int else value


class FakeReactor:
    """A session by shape: records what the client sends and lets a test play the model."""

    last: FakeReactor

    def __init__(self, model_name: str, **options: Any) -> None:
        self.model_name, self.options = model_name, options
        self.tracks: dict[str, FakeTrack] = {}
        self.commands: list[tuple[str, dict[str, Any]]] = []
        self.disconnected = False
        FakeReactor.last = self

    def on_status(self, func: Any) -> Any:
        self._status = func
        return func

    def on_message(self, func: Any) -> Any:
        self._message = func
        return func

    async def connect(self) -> None:
        self._status("ready")

    async def disconnect(self) -> None:
        self.disconnected = True

    async def publish_track(self, name: str) -> FakeTrack:
        self.tracks[name] = FakeTrack()
        return self.tracks[name]

    async def send_command(self, command: str, data: Any) -> None:
        self.commands.append((command, data))

    def say(self, kind: str, **data: Any) -> None:
        self._message({"type": kind, "data": _as_delivered(data)})

    def echoes(self) -> list[dict[str, Any]]:
        echoes = [json.loads(data["executed_json"]) for name, data in self.commands if name == "set_executed_json"]
        # The model reads an echo whose step is not an integer as no echo, and 0.0 == 0 would hide one.
        assert all(type(echo["step"]) is int for echo in echoes), echoes
        return echoes


@pytest.fixture(autouse=True)
def fake_session(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(bluediver_client, "Reactor", FakeReactor)
    monkeypatch.setattr(bluediver_client, "time_micros", iter(range(1_000, 10**9, 1_000)).__next__)
    monkeypatch.setenv("REACTOR_API_KEY", "rk_test")
    monkeypatch.setenv("BLUEDIVER_MODEL", "your-org/bluediver")
    monkeypatch.delenv("BLUEDIVER_MODELS", raising=False)


def _click(computer: SyntheticComputer) -> dict[str, Any]:
    """A click on the middle of the target, in the model's coordinates."""
    return {
        "kind": "click",
        "x": round((computer.left + computer.target / 2) / computer.width * 1000),
        "y": round((computer.top + computer.target / 2) / computer.height * 1000),
    }


async def _task(client: BlueDiverClient, script: Any, **options: Any) -> dict[str, Any]:
    """Run one task while ``script`` plays the model's side."""
    running = asyncio.create_task(client.run("click the square", **options))
    await asyncio.sleep(0)
    FakeReactor.last.say("task_status", task=1, state="acting", detail="click the square")
    await script(FakeReactor.last)
    return await asyncio.wait_for(running, 5)


async def _echoed(session: FakeReactor, count: int) -> None:
    for _ in range(500):
        if len(session.echoes()) >= count:
            return
        await asyncio.sleep(0.005)
    raise AssertionError(f"expected {count} echoes, got {session.echoes()}")


def _run(coroutine: Any) -> Any:
    return asyncio.run(coroutine)


def test_the_model_is_named_with_its_owner(monkeypatch: pytest.MonkeyPatch) -> None:
    computer = SyntheticComputer()
    assert BlueDiverClient(computer).reactor.model_name == "your-org/bluediver"
    with pytest.raises(ValueError, match="owner/name"):
        BlueDiverClient(computer, model="bluediver")
    monkeypatch.delenv("REACTOR_API_KEY")
    with pytest.raises(RuntimeError, match="REACTOR_API_KEY"):
        BlueDiverClient(computer)
    local = BlueDiverClient(computer, local=True)
    assert local.reactor.options["local"] is True
    assert local.reactor.options["api_key"] is None


def test_a_chunk_runs_in_order_and_is_echoed_with_the_stamp_of_a_frame() -> None:
    async def scenario() -> None:
        computer = SyntheticComputer()
        async with BlueDiverClient(computer, fps=200) as client:
            click = _click(computer)

            async def script(session: FakeReactor) -> None:
                session.say("actions", step=0, task=1, note="clicking", confirm=False,
                            actions=[click, {"kind": "type", "text": "hi"}, {"kind": "wait", "ms": 1}])
                await _echoed(session, 1)
                session.say("task_status", task=1, state="done", detail="clicked")

            status = await _task(client, script)
            session = FakeReactor.last
        assert status["state"] == "done"
        assert [action["kind"] for action in computer.actions] == ["click", "type"]
        assert len(computer.hits) == 1
        assert client.handled == [(0, "ok")]

        (echo,) = session.echoes()
        assert (echo["step"], echo["outcome"]) == (0, "ok")
        stamps = [options["capture_time_us"] for _, options in session.tracks["screen"].frames]
        assert echo["observation_time_us"] in stamps
        assert stamps == sorted(stamps)
        assert session.tracks["screen"].frames[0][0].shape == (800, 1280, 3)
        assert session.commands[0] == ("set_listening", {"listening": False})
        assert ("instruct", {"text": "click the square"}) in session.commands
        assert ("set_desktop_json", {"desktop_json": json.dumps({"app": "Synthetic desktop"})}) in session.commands
        assert session.disconnected and computer.released >= 1

    _run(scenario())


def test_a_flagged_chunk_is_not_run_unless_the_user_agrees() -> None:
    async def scenario(answer: bool) -> tuple[SyntheticComputer, FakeReactor, list[int]]:
        computer = SyntheticComputer()
        asked: list[int] = []

        async def confirm(chunk: dict[str, Any]) -> bool:
            asked.append(chunk["step"])
            return answer

        async with BlueDiverClient(computer, fps=200, confirm=confirm) as client:
            async def script(session: FakeReactor) -> None:
                session.say("actions", step=0, task=1, note="send", confirm=True, actions=[_click(computer)])
                await _echoed(session, 1)
                session.say("task_status", task=1, state="idle", detail="stopped")

            await _task(client, script)
        return computer, FakeReactor.last, asked

    computer, session, asked = _run(scenario(False))
    assert asked == [0]
    assert computer.actions == []
    assert session.echoes()[0]["outcome"] == "denied"

    computer, session, _ = _run(scenario(True))
    assert len(computer.actions) == 1
    assert session.echoes()[0]["outcome"] == "ok"


def test_a_rule_forces_confirmation_the_model_did_not_ask_for() -> None:
    async def scenario() -> None:
        computer = SyntheticComputer()
        async with BlueDiverClient(computer, fps=200) as client:
            async def script(session: FakeReactor) -> None:
                session.say("actions", step=0, task=1, note="tidy", confirm=False,
                            actions=[{"kind": "type", "text": "sudo rm -rf ~/Documents"}])
                await _echoed(session, 1)
                session.say("task_status", task=1, state="idle", detail="stopped")

            await _task(client, script)
        assert computer.actions == []
        assert FakeReactor.last.echoes()[0]["outcome"] == "denied"

    _run(scenario())


def test_a_rule_sees_a_command_typed_in_pieces() -> None:
    async def scenario() -> None:
        computer = SyntheticComputer()
        async with BlueDiverClient(computer, fps=200) as client:
            async def script(session: FakeReactor) -> None:
                for step, text in enumerate(("cd build && su", "do make install")):
                    session.say("actions", step=step, task=1, note="", confirm=False,
                                actions=[{"kind": "type", "text": text}])
                    await _echoed(session, step + 1)
                session.say("task_status", task=1, state="idle", detail="stopped")

            await _task(client, script)
        assert [echo["outcome"] for echo in FakeReactor.last.echoes()] == ["ok", "denied"]

    _run(scenario())


def test_text_typed_before_is_read_with_the_next_piece() -> None:
    rules = ConfirmRules()
    typed = [{"kind": "type", "text": "do make"}]
    assert rules.match(typed, "su") is not None
    assert rules.match([{"kind": "wait", "ms": 5}, *typed], "su") is not None
    # A click or a key may leave the cursor where it was.
    assert rules.match([{"kind": "click", "x": 1, "y": 1}, *typed], "su") is not None
    assert rules.match([{"kind": "type", "text": "sudo make"}], "notes") is not None
    # What was already asked about and typed is not asked about again.
    assert rules.match([{"kind": "type", "text": " and more"}], "sudo make") is None
    assert bluediver_client.typed_tail("su", typed) == "sudo make"
    assert bluediver_client.typed_tail("su", [{"kind": "key", "keys": "tab"}]) == "su"


def test_a_click_is_judged_by_the_controls_real_name() -> None:
    rules = ConfirmRules()
    click = [{"kind": "click", "x": 10, "y": 20, "label": "blue arrow icon"}]
    assert rules.match(click) is None
    assert rules.match(click, name_at=lambda x, y: "Send") is not None
    assert rules.match(click, name_at=lambda x, y: "Resend settings") is None

    class Named(SyntheticComputer):
        def control_name(self, x: int, y: int) -> str | None:
            return "Delete account"

    async def scenario() -> None:
        computer = Named()
        async with BlueDiverClient(computer, fps=200) as client:
            async def script(session: FakeReactor) -> None:
                session.say("actions", step=0, task=1, note="", confirm=False, actions=click)
                await _echoed(session, 1)
                session.say("task_status", task=1, state="idle", detail="stopped")

            await _task(client, script)
        assert computer.actions == []
        assert FakeReactor.last.echoes()[0]["outcome"] == "denied"

    _run(scenario())


def test_a_model_is_chosen_by_its_short_name(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("BLUEDIVER_MODELS", "flashcua=your-org/bluediver-flashcua, holo4=your-org/bluediver-holo4")
    computer = SyntheticComputer()
    assert BlueDiverClient(computer).reactor.model_name == "your-org/bluediver-flashcua"
    assert BlueDiverClient(computer, model="holo4").reactor.model_name == "your-org/bluediver-holo4"
    assert BlueDiverClient(computer, model="else/where").reactor.model_name == "else/where"
    with pytest.raises(ValueError, match="flashcua, holo4"):
        BlueDiverClient(computer, model="holo5")
    for listed in ("flashcua", "a=b", "a=o/m,a=o/n", "=o/m"):
        monkeypatch.setenv("BLUEDIVER_MODELS", listed)
        with pytest.raises(ValueError, match="BLUEDIVER_MODELS"):
            BlueDiverClient(computer)


def test_text_is_not_typed_when_the_return_after_it_is_refused() -> None:
    async def scenario() -> None:
        computer = SyntheticComputer()
        async with BlueDiverClient(computer, fps=200) as client:
            async def script(session: FakeReactor) -> None:
                session.say("actions", step=0, task=1, note="typing", confirm=False,
                            actions=[{"kind": "type", "text": "I quit"}, {"kind": "key", "keys": "return"}])
                await _echoed(session, 1)
                session.say("task_status", task=1, state="idle", detail="stopped")

            await _task(client, script)
        assert computer.actions == []
        assert FakeReactor.last.echoes()[0]["outcome"] == "denied"

    _run(scenario())


@pytest.mark.parametrize("keys", ["return", "Enter", "cmd+return", "Shift+Enter", "ctrl+alt+return", "return+cmd"])
def test_return_asks_first_whatever_is_held_with_it(keys: str) -> None:
    assert ConfirmRules().match([{"kind": "key", "keys": keys}]) is not None


@pytest.mark.parametrize("text", ["I quit\n", "one\ntwo", "one\r\n"])
def test_a_typed_line_break_asks_first(text: str) -> None:
    assert ConfirmRules().match([{"kind": "type", "text": text}]) is not None


def test_a_spoken_yes_answers_a_question_only_the_client_asked() -> None:
    async def scenario() -> None:
        computer = SyntheticComputer()

        async def never(chunk: dict[str, Any]) -> bool:
            await asyncio.sleep(3600)
            return False

        async with BlueDiverClient(computer, fps=200, confirm=never) as client:
            async def script(session: FakeReactor) -> None:
                session.say("actions", step=0, task=1, note="return", confirm=False,
                            actions=[{"kind": "key", "keys": "return"}])
                session.say("transcript", text="Yes.")
                session.say("approval", step=0, approved=True)
                await _echoed(session, 1)
                session.say("task_status", task=1, state="idle", detail="stopped")

            await _task(client, script)
        assert computer.actions == [{"kind": "key", "keys": "return"}]
        assert FakeReactor.last.echoes()[0]["outcome"] == "ok"

    _run(scenario())


def test_a_spoken_answer_settles_the_confirmation() -> None:
    async def scenario() -> None:
        computer = SyntheticComputer()

        async def never(chunk: dict[str, Any]) -> bool:
            await asyncio.sleep(3600)
            return False

        async with BlueDiverClient(computer, fps=200, confirm=never) as client:
            async def script(session: FakeReactor) -> None:
                session.say("actions", step=4, task=1, note="send", confirm=True, actions=[_click(computer)])
                session.say("approval", step=3, approved=False)
                session.say("approval", step=4, approved=True)
                await _echoed(session, 1)
                session.say("task_status", task=1, state="done", detail="sent")

            await _task(client, script)
        assert len(computer.actions) == 1
        (echo,) = FakeReactor.last.echoes()
        assert (echo["step"], echo["outcome"]) == (4, "ok")

    _run(scenario())


def test_the_user_taking_the_pointer_cuts_the_chunk_short() -> None:
    async def scenario() -> None:
        computer = SyntheticComputer()
        async with BlueDiverClient(computer, fps=200, resume_after_s=0.01) as client:
            async def script(session: FakeReactor) -> None:
                computer.user_moves_pointer()
                session.say("actions", step=0, task=1, note="", confirm=False,
                            actions=[_click(computer), {"kind": "type", "text": "hi"}])
                await _echoed(session, 1)
                session.say("task_status", task=1, state="idle", detail="stopped")

            await _task(client, script)
        assert computer.actions == []
        assert FakeReactor.last.echoes()[0]["outcome"] == "interrupted"

    _run(scenario())


def test_an_action_the_computer_cannot_do_is_reported_failed() -> None:
    async def scenario() -> None:
        computer = SyntheticComputer()

        def refuse(action: dict[str, Any]) -> None:
            raise ValueError("unknown key")

        computer.act = refuse  # type: ignore[method-assign]
        async with BlueDiverClient(computer, fps=200) as client:
            async def script(session: FakeReactor) -> None:
                session.say("actions", step=0, task=1, note="", confirm=False, actions=[{"kind": "key", "keys": "hyper+x"}])
                await _echoed(session, 1)
                session.say("task_status", task=1, state="idle", detail="stopped")

            await _task(client, script)
        assert FakeReactor.last.echoes()[0]["outcome"] == "failed"

    _run(scenario())


def test_an_action_left_over_from_a_stopped_task_does_not_run_in_the_next() -> None:
    async def scenario() -> None:
        computer = SyntheticComputer()
        async with BlueDiverClient(computer, fps=200) as client:
            async def script(session: FakeReactor) -> None:
                session.say("actions", step=3, task=1, note="old", confirm=False, actions=[_click(computer)])
                session.say("task_status", task=2, state="acting", detail="the next task")
                session.say("actions", step=4, task=1, note="old", confirm=False, actions=[_click(computer)])
                session.say("actions", step=5, task=2, note="new", confirm=False, actions=[_click(computer)])
                await _echoed(session, 2)
                session.say("task_status", task=2, state="done", detail="finished")

            await _task(client, script)
        # The first belongs to the task that was running when it came.
        assert [echo["step"] for echo in FakeReactor.last.echoes()] == [3, 5]

    _run(scenario())


def test_a_task_that_runs_too_long_is_stopped() -> None:
    async def scenario() -> None:
        computer = SyntheticComputer()
        async with BlueDiverClient(computer, fps=200) as client:
            with pytest.raises(TimeoutError):
                await client.run("click the square", timeout_s=0.05)
        assert ("stop", {}) in FakeReactor.last.commands
        assert computer.released >= 1

    _run(scenario())


def _waited(change: Any) -> float:
    """How long a two-second wait lasted when ``change`` was done to the screen a tenth of a second into it."""

    async def scenario() -> float:
        computer = SyntheticComputer()
        async with BlueDiverClient(computer, fps=50) as client:
            async def script(session: FakeReactor) -> None:
                await asyncio.sleep(0.1)
                started = time.monotonic()
                session.say("actions", step=0, task=1, note="", confirm=False, actions=[{"kind": "wait", "ms": 2000}])
                await asyncio.sleep(0.1)
                change(computer)
                await _echoed(session, 1)
                lasted.append(time.monotonic() - started)
                session.say("task_status", task=1, state="done", detail="finished")

            lasted: list[float] = []
            await _task(client, script)
        return lasted[0]

    return _run(scenario())


def test_a_wait_ends_when_the_screen_changes() -> None:
    assert _waited(lambda computer: computer._place()) < 0.6


def test_a_wait_ends_at_once_for_what_appeared_since_the_last_echo() -> None:
    async def scenario() -> float:
        computer = SyntheticComputer()
        async with BlueDiverClient(computer, fps=50) as client:
            async def script(session: FakeReactor) -> None:
                session.say("actions", step=0, task=1, note="", confirm=False, actions=[{"kind": "key", "keys": "a"}])
                await _echoed(session, 1)
                # It appears while the model is choosing to wait, before the wait begins.
                computer._place()
                await asyncio.sleep(0.1)
                started = time.monotonic()
                session.say("actions", step=1, task=1, note="", confirm=False, actions=[{"kind": "wait", "ms": 2000}])
                await _echoed(session, 2)
                lasted.append(time.monotonic() - started)
                session.say("task_status", task=1, state="done", detail="finished")

            lasted: list[float] = []
            await _task(client, script)
        return lasted[0]

    assert _run(scenario()) < 0.3


def test_a_wait_lasts_its_time_on_a_still_screen() -> None:
    assert _waited(lambda computer: None) >= 2.0


def test_a_wait_is_not_ended_by_what_was_already_moving() -> None:
    class Playing(SyntheticComputer):
        """A desktop with a video in its corner."""

        def grab(self) -> np.ndarray:
            frame = super().grab().copy()
            frame[:100, :160] = int(time.monotonic() * 400) % 200
            return frame

    async def scenario() -> float:
        async with BlueDiverClient(Playing(), fps=50) as client:
            async def script(session: FakeReactor) -> None:
                await asyncio.sleep(0.3)
                started = time.monotonic()
                session.say("actions", step=0, task=1, note="", confirm=False, actions=[{"kind": "wait", "ms": 600}])
                await _echoed(session, 1)
                lasted.append(time.monotonic() - started)
                session.say("task_status", task=1, state="done", detail="finished")

            lasted: list[float] = []
            await _task(client, script)
        return lasted[0]

    assert _run(scenario()) >= 0.6


def test_an_instruction_needs_words_or_a_microphone() -> None:
    async def scenario() -> None:
        async with BlueDiverClient(SyntheticComputer(), fps=200) as client:
            with pytest.raises(ValueError, match="microphone"):
                await client.run(None)

    _run(scenario())


def test_the_microphone_is_published_as_16_khz_mono() -> None:
    class Mic:
        def __init__(self) -> None:
            self.reads = 0

        def read(self) -> np.ndarray | None:
            self.reads += 1
            return np.ones(1600, np.int16) if self.reads == 1 else None

    async def scenario() -> None:
        async with BlueDiverClient(SyntheticComputer(), fps=200, microphone=Mic()):
            await asyncio.sleep(0.05)
        session = FakeReactor.last
        ((samples, options),) = session.tracks["mic"].frames
        assert samples.shape == (1600,) and samples.dtype == np.int16
        assert options == {"sample_rate": 16_000}
        assert ("set_listening", {"listening": False}) not in session.commands

    _run(scenario())


class _Voice:
    """A microphone that is loud while ``loud`` is set."""

    loud = False

    def read(self) -> np.ndarray:
        return np.full(800, 6000 if self.loud else 0, np.int16)


def test_nothing_runs_from_the_moment_the_user_speaks_until_the_words_arrive() -> None:
    async def scenario() -> None:
        computer, voice = SyntheticComputer(), _Voice()
        async with BlueDiverClient(computer, fps=200, microphone=voice) as client:
            async def script(session: FakeReactor) -> None:
                voice.loud = True
                await asyncio.sleep(0.05)
                voice.loud = False
                session.say("actions", step=0, task=1, note="click", confirm=False, actions=[_click(computer)])
                await asyncio.sleep(0.05)
                assert (computer.actions, session.echoes()) == ([], [])
                session.say("transcript", text="The blue one.")
                await _echoed(session, 1)
                session.say("actions", step=1, task=1, note="click", confirm=False, actions=[_click(computer)])
                await _echoed(session, 2)
                session.say("task_status", task=1, state="done", detail="finished")

            await _task(client, script)
        # The action chosen before the remark is given back, not run late.
        assert [echo["outcome"] for echo in FakeReactor.last.echoes()] == ["held", "ok"]
        assert len(computer.actions) == 1

    _run(scenario())


def test_words_heard_so_far_are_shown_and_do_not_end_the_pause_for_speech() -> None:
    async def scenario() -> None:
        computer, voice, shown = SyntheticComputer(), _Voice(), []
        async with BlueDiverClient(computer, fps=200, microphone=voice, show=lambda kind, data: shown.append((kind, data))) as client:
            async def script(session: FakeReactor) -> None:
                voice.loud = True
                await asyncio.sleep(0.05)
                voice.loud = False
                session.say("transcript", text="Click", partial=True)
                session.say("actions", step=0, task=1, note="click", confirm=False, actions=[_click(computer)])
                await asyncio.sleep(0.05)
                assert (computer.actions, session.echoes()) == ([], [])
                session.say("transcript", text="Click the blue one.")
                await _echoed(session, 1)
                session.say("task_status", task=1, state="done", detail="finished")

            await _task(client, script)
        assert FakeReactor.last.echoes()[0]["outcome"] == "held"
        assert ("hearing", {"text": "Click", "partial": True}) in shown
        assert [data["text"] for kind, data in shown if kind == "transcript"] == ["Click the blue one."]

    _run(scenario())


def test_speech_stops_a_chunk_between_its_actions() -> None:
    async def scenario() -> None:
        computer, voice = SyntheticComputer(), _Voice()
        async with BlueDiverClient(computer, fps=200, microphone=voice) as client:
            async def script(session: FakeReactor) -> None:
                session.say("actions", step=0, task=1, note="", confirm=False,
                            actions=[{"kind": "type", "text": "a"}, {"kind": "wait", "ms": 80}, {"kind": "type", "text": "b"}])
                await asyncio.sleep(0.02)
                voice.loud = True
                await asyncio.sleep(0.1)
                voice.loud = False
                session.say("transcript", text="Stop.")
                session.say("task_status", task=1, state="idle", detail="stopped")

            await _task(client, script)
        assert [action["text"] for action in computer.actions] == ["a"]

    _run(scenario())


def test_a_noise_with_no_words_in_it_holds_for_a_while_only(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(bluediver_client, "SPEECH_WORDS_S", 0.1)

    async def scenario() -> None:
        computer, voice = SyntheticComputer(), _Voice()
        async with BlueDiverClient(computer, fps=200, microphone=voice) as client:
            async def script(session: FakeReactor) -> None:
                voice.loud = True
                await asyncio.sleep(0.05)
                voice.loud = False
                session.say("actions", step=0, task=1, note="click", confirm=False, actions=[_click(computer)])
                await _echoed(session, 1)
                session.say("task_status", task=1, state="idle", detail="stopped")

            await _task(client, script)
        assert FakeReactor.last.echoes()[0]["outcome"] == "held"

    _run(scenario())


def test_speech_begins_after_enough_sound_not_a_click(monkeypatch: pytest.MonkeyPatch) -> None:
    now = [100.0]
    monkeypatch.setattr(bluediver_client.time, "monotonic", lambda: now[0])
    loud, quiet = np.full(800, 6000, np.int16), np.zeros(800, np.int16)
    speech = bluediver_client.SpeechOnset()

    def feed(samples: np.ndarray) -> bool:
        now[0] += 0.05
        return speech.feed(samples)

    assert [feed(loud), feed(loud)] == [False, False]
    assert not any(feed(quiet) for _ in range(6))
    assert [feed(loud), feed(loud), feed(loud), feed(loud)] == [False, False, True, False]
    assert speech.speaking
    now[0] += bluediver_client.SPEECH_WORDS_S
    assert not speech.speaking


def test_rules_and_key_spelling() -> None:
    rules = ConfirmRules()
    assert rules.match([{"kind": "type", "text": "ls -la"}]) is None
    assert rules.match([{"kind": "type", "text": "git push origin main --force"}]) is not None
    assert rules.match([{"kind": "key", "keys": "Shift+Command+Delete"}]) is not None
    assert rules.match([{"kind": "key", "keys": "cmd+c"}]) is None
    assert normalize_keys("Shift + Command + T") == "cmd+shift+t"
    assert normalize_keys("Enter") == "return"


def test_coordinates_map_onto_the_frame() -> None:
    assert [to_pixels(value, 1280) for value in (0, 500, 1000)] == [0, 640, 1279]
    computer = SyntheticComputer()
    computer.left, computer.top = 600, 400
    computer.act({"kind": "click", "x": 0, "y": 0})
    assert computer.hits == []
    computer.act({"kind": "click", "x": 500, "y": 550})
    assert len(computer.hits) == 1


@pytest.mark.parametrize("local,spoken", [(True, False), (False, True), (True, "false"), ("yes", True), (True, 1)])
def test_confirmation_requires_explicit_yes_and_any_denial_wins(local: Any, spoken: Any) -> None:
    async def scenario() -> None:
        async def confirm(chunk: Any) -> bool:
            return local

        client = BlueDiverClient(SyntheticComputer(), confirm=confirm)
        client._receive({"type": "approval", "data": {"step": 3, "approved": spoken}})
        assert not await client._approved({"step": 3, "task": 1, "actions": []}, "test")

    _run(scenario())


def test_never_confirm_cannot_be_overridden_by_a_spoken_yes() -> None:
    async def scenario() -> None:
        client = BlueDiverClient(SyntheticComputer())
        client._receive({"type": "approval", "data": {"step": 3, "approved": True}})
        assert not await client._approved({"step": 3, "task": 1, "actions": []}, "test")

    _run(scenario())


def test_task_ending_during_confirmation_vetoes_both_positive_answers() -> None:
    async def scenario() -> None:
        async def confirm(chunk: Any) -> bool:
            client._receive({"type": "task_status", "data": {"task": 1, "state": "idle"}})
            return True

        client = BlueDiverClient(SyntheticComputer(), confirm=confirm)
        client._receive({"type": "approval", "data": {"step": 3, "approved": True}})
        assert not await client._approved({"step": 3, "task": 1, "actions": []}, "test")
        assert client._messages.get_nowait()["type"] == "task_status"

    _run(scenario())


def test_approval_does_not_follow_focus_to_a_different_window() -> None:
    class Guarded(SyntheticComputer):
        focus = "editor"

        def approval_target(self) -> str:
            return self.focus

        def act_approved(self, action: dict[str, Any], target: object) -> None:
            pytest.fail("an approval followed the terminal")

    async def scenario() -> None:
        computer = Guarded()

        async def confirm(chunk: Any) -> bool:
            computer.focus = "terminal"
            return True

        async with BlueDiverClient(computer, confirm=confirm, resume_after_s=0) as client:
            await client._handle({"step": 3, "task": 1, "actions": [{"kind": "key", "keys": "return"}]})
            assert not computer.actions
            assert client.handled == [(3, "interrupted")]

    _run(scenario())


def test_desktop_refuses_unknown_focus_and_stops_when_focus_changes() -> None:
    from unittest.mock import Mock

    from computers import Focus, LocalComputer

    computer = LocalComputer.__new__(LocalComputer)
    keyboard = computer._keyboard = Mock()
    editor = Focus("Editor", True)
    computer._focus = Mock(side_effect=[OSError(), None, Focus("button", False), editor, editor, None])
    with pytest.raises(PermissionError):
        computer.act({"kind": "key", "keys": "return"})
    for _ in range(3):
        with pytest.raises(PermissionError):
            computer.act({"kind": "type", "text": "ab"})
    keyboard.tap.assert_not_called()
    keyboard.type.assert_called_once_with("a")


def test_backward_delete_shortcuts_need_the_same_approval_as_delete() -> None:
    rules = ConfirmRules()
    for keys in ("command+backspace", "shift+cmd+backspace", "command+command+delete"):
        assert rules.match([{"kind": "key", "keys": keys}])


def test_focus_swap_at_dispatch_cannot_redirect_an_approved_action() -> None:
    from unittest.mock import Mock

    from computers import Focus, LocalComputer

    async def scenario() -> None:
        computer = LocalComputer.__new__(LocalComputer)
        editor = Focus("editor", True)
        computer._focus = Mock(side_effect=[editor, Focus("different", True)])
        computer._mouse = Mock(position=(3, 4))
        computer._left_at = (3, 4)
        computer._keyboard = Mock()
        client = BlueDiverClient(computer)
        outcome = await client._execute([{"kind": "type", "text": "secret"}], 1, editor)
        assert outcome == "failed"
        computer._keyboard.type.assert_not_called()

    _run(scenario())


def test_cancelled_prompt_cannot_approve_the_next_chunk(monkeypatch: pytest.MonkeyPatch) -> None:
    import io
    import main

    async def scenario() -> None:
        stream = io.StringIO("abcd12\ny\n987654\n")
        monkeypatch.setattr(stream, "isatty", lambda: True)
        monkeypatch.setattr(main.sys, "stdin", stream)
        monkeypatch.setattr(main.sys, "platform", "darwin")
        replies = iter(["abcd12", "fedcba", "abcdef", "987654"])
        monkeypatch.setattr(main.secrets, "token_hex", lambda _: next(replies))
        monkeypatch.setattr(main.select, "select", lambda *args: ([], [], []))
        first = asyncio.create_task(main.ask({"actions": []}))
        await asyncio.sleep(0)
        first.cancel()
        with pytest.raises(asyncio.CancelledError):
            await first
        monkeypatch.setattr(main.select, "select", lambda *args: ([stream], [], []))
        assert not await main.ask({"actions": []})
        assert not await main.ask({"actions": []})
        assert await main.ask({"actions": []})

    _run(scenario())


@pytest.mark.parametrize("chord", ["cmd+q+x", "a+b", "cmd++q", "cmd+cmd+q"])
def test_malformed_shortcut_never_presses_a_key(chord: str) -> None:
    from unittest.mock import Mock

    from computers import Focus, LocalComputer

    computer = LocalComputer.__new__(LocalComputer)
    computer._focus = lambda: Focus("Editor", True)
    computer._keyboard = Mock()
    with pytest.raises(ValueError):
        computer.act({"kind": "key", "keys": chord})
    computer._keyboard.press.assert_not_called()
    computer._keyboard.tap.assert_not_called()


@pytest.mark.parametrize("interrupt", ["pointer", "stop"])
def test_typing_yields_to_user_takeover(interrupt: str) -> None:
    from unittest.mock import Mock

    from computers import Focus, LocalComputer

    async def scenario() -> None:
        computer = LocalComputer.__new__(LocalComputer)
        computer._focus = lambda: Focus("Editor", True)
        computer._mouse = Mock(position=(3, 4))
        computer._left_at = (3, 4)
        computer._keyboard = Mock()
        client = BlueDiverClient(computer)

        def takeover(character: str) -> None:
            if interrupt == "pointer":
                computer._mouse.position = (20, 30)
            else:
                end = {"type": "task_status", "data": {"task": 1, "state": "idle"}}
                asyncio.get_running_loop().call_soon(client._receive, end)

        computer._keyboard.type.side_effect = takeover
        assert await client._execute([{"kind": "type", "text": "abc"}], 1, None) == "interrupted"
        computer._keyboard.type.assert_called_once_with("a")

    _run(scenario())
