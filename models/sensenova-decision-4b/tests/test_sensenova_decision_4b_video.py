import asyncio
from itertools import pairwise
import pickle
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import numpy as np
import pytest
from reactor_runtime import ApplicationError, ClientInfo, CommandError, InputBuffer, InputFrame, StepOutcome

import sensenova_decision_4b as app_module
from sensenova_decision_4b import SenseNovaDecision4B
from sensenova_decision_4b_images import CLIP_FRAMES, FRAME_PIXELS, GRID, VideoWindow, clip_frame_size
from sensenova_decision_4b_model import (
    DecisionInput,
    DecisionModel,
    SenderNotice,
    VideoInput,
    VideoResult,
)
from sensenova_decision_4b_types import (
    ConnectionInfo,
    DecisionState,
    PackingCheck,
    StateUpdate,
    TaskSet,
    VideoDecision,
    VideoEventResult,
    VideoEventSet,
    VideoQuestionSet,
)

QUESTION = "Which way does the mug move?"
OPTIONS = "left: It moves left\nright: It moves right\nunclear"
SECOND = 1_000_000
# Connection ids, as the runtime gives them out.
IDS = {None: None, "ada": 5001, "bo": 5002, "ada-again": 5003, "watcher": 5004}


def client(name, send=None):
    return ClientInfo(id=IDS[name], joined_at=0.0, _send=send)


def picture(value=0, width=64, height=48):
    return np.full((height, width, 3), value % 256, dtype=np.uint8)


class Harness:
    """The app on the runtime's own input buffer, with a clock and a stand-in for the weights."""

    def __init__(self, monkeypatch):
        self.now = 100.0
        monkeypatch.setattr(app_module, "monotonic", lambda: self.now)
        self.app = SenseNovaDecision4B()
        self.app.send = AsyncMock()
        self.camera = InputBuffer()
        self.app.media = SimpleNamespace(camera=self.camera)
        self.predict = Mock()
        self.app._model._predictor = SimpleNamespace(predict=self.predict)
        self.start()

    def start(self):
        self.app.state = DecisionState()
        self.app.begin()

    def push(self, stamp=None, value=0, sender="ada", **size):
        self.camera.push(InputFrame(picture(value, **size), capture_time_us=stamp), IDS[sender])

    def stream(self, seconds, *, start_us=0, fps=16, stamped=True, value=None, sender="ada", **size):
        """Queue frames while the clock runs, as they would arrive during a step."""
        for index in range(round(seconds * fps)):
            self.now += 1 / fps
            stamp = start_us + index * SECOND // fps if stamped else None
            self.push(stamp, index if value is None else value, sender, **size)

    def step(self):
        """Return the next step with work in it, after any that only announces a known camera."""
        step = self.next_step()
        while isinstance(step, SenderNotice) and step.source_id is not None:
            self.finish(self.app.generate(step), elapsed=0)
            step = self.next_step()
        return step

    def next_step(self):
        sent = self.app.send.await_count
        try:
            return asyncio.run(self.app.process_input())
        finally:
            # Only process_output() and commands send messages.
            assert self.app.send.await_count == sent

    def notice(self):
        """Run the step that reports a change of sender, and return what the clients got."""
        step = self.next_step()
        assert isinstance(step, SenderNotice)
        inferences = self.predict.call_count
        self.app.send.reset_mock()
        self.finish(self.app.generate(step), elapsed=0)
        assert self.predict.call_count == inferences
        self.app.send.assert_awaited_once()
        return self.app.send.await_args.args[0]

    def browse(self, seconds, *, fps=16, value=0, sender="ada"):
        """Send frames without capture times, as a browser does, and return every video step."""
        steps = []
        for _ in range(round(seconds * fps)):
            self.now += 1 / fps
            self.push(None, value, sender)
            try:
                step = self.step()
            except ApplicationError:
                continue
            if isinstance(step, SenderNotice):
                self.finish(self.app.generate(step), elapsed=0)
            else:
                steps.append(step)
        return steps

    def ask(self, question=QUESTION, options=OPTIONS, window_seconds=8.0):
        return asyncio.run(self.app.set_video_question(client("ada"), question, options, window_seconds))

    def find(self, event="A hand picks up the mug", window_seconds=8.0):
        return asyncio.run(self.app.set_video_event(client("ada"), event, window_seconds))

    def finish(self, result, elapsed=0.25):
        asyncio.run(self.app.process_output(StepOutcome(result=result, elapsed=elapsed)))


@pytest.fixture
def live(monkeypatch):
    return Harness(monkeypatch)


def test_question_runs_on_the_native_video_input_and_answers_with_every_probability(live):
    question = {
        "question": QUESTION,
        "options": ["left", "right", "unclear"],
        "option_descriptions": {"left": "It moves left", "right": "It moves right", "unclear": "unclear"},
        "window_seconds": 8.0,
        "revision": 1,
    }
    assert live.ask() == VideoQuestionSet(**question, connection_id=IDS["ada"])
    live.app.send.assert_awaited_once_with(StateUpdate(task="video", **question))
    with pytest.raises(ApplicationError, match="new camera video"):
        live.step()
    live.predict.assert_not_called()

    live.stream(8, start_us=50 * SECOND)
    step = live.step()
    assert isinstance(step, VideoInput)
    live.predict.return_value = {
        "answers": {"answer": {"choice": "right", "probabilities": {"left": 0.1, "right": 0.7, "unclear": 0.2}}}
    }
    result = live.app.generate(step)
    request = live.predict.call_args.args[0]
    assert "images" not in request
    [video] = request["videos"]
    assert len(video["frames"]) == CLIP_FRAMES
    assert {image.size for image in video["frames"]} == {clip_frame_size(64, 48)}
    assert video["timestamps"] == [index / 2 for index in range(CLIP_FRAMES)]
    assert video["duration"] == video["timestamps"][-1] == 7.5
    assert request["questions"] == {"answer": {
        "type": "choice",
        "instructions": QUESTION,
        "criteria": {"left": "It moves left", "right": "It moves right", "unclear": "unclear"},
    }}

    live.app.send.reset_mock()
    live.finish(result)
    live.app.send.assert_awaited_once_with(VideoDecision(
        revision=1, source_id=IDS["ada"], choice="right", probability=0.7,
        probabilities={"left": 0.1, "right": 0.7, "unclear": 0.2},
        frames=16, duration_seconds=7.5, max_gap_seconds=0.5, clock="capture",
        window_start_us=50 * SECOND, window_end_us=57 * SECOND + SECOND // 2, inference_ms=250,
    ))


def test_event_reports_presence_apart_from_the_interval_and_its_predicted_overlap(live):
    assert live.find() == VideoEventSet(
        event="A hand picks up the mug", window_seconds=8.0, revision=1, connection_id=IDS["ada"]
    )
    live.app.send.assert_awaited_once_with(StateUpdate(
        task="video", event="A hand picks up the mug", window_seconds=8.0, revision=1
    ))
    live.stream(8)
    live.predict.return_value = {"answers": {
        "present": {"type": "noul", "noul": 0.04},
        "segment": {"type": "temporal_grounding", "segment": [1.5, 3.25], "confidence": 0.8},
    }}
    result = live.app.generate(live.step())
    questions = live.predict.call_args.args[0]["questions"]
    assert {name: question["type"] for name, question in questions.items()} == {
        "present": "noul", "segment": "temporal_grounding",
    }
    live.app.send.reset_mock()
    live.finish(result)
    live.app.send.assert_awaited_once_with(VideoEventResult(
        revision=1, source_id=IDS["ada"], present_probability=0.04, start_seconds=1.5, end_seconds=3.25, predicted_iou=0.8,
        frames=16, duration_seconds=7.5, max_gap_seconds=0.5, clock="capture",
        window_start_us=0, window_end_us=7_500_000, inference_ms=250,
    ))


@pytest.mark.parametrize(("segment", "expected"), [
    ([0.5, 1.0], (0.5, 1.0)),
    ([1.0, 2.0], (1.0, 1.5)),
    ([1.75, 2.0], (1.5, 1.5)),
    ([-0.25, 0.5], (0.0, 0.5)),
])
def test_an_early_event_never_ends_after_the_last_frame(live, segment, expected):
    live.find()
    live.stream(1.5625)
    step = live.step()
    assert len(step.clip.frames) == 4
    assert step.clip.duration == step.clip.timestamps[-1] == 1.5
    live.predict.return_value = {"answers": {
        "present": {"noul": 0.9}, "segment": {"segment": segment, "confidence": 0.8},
    }}
    live.app.send.reset_mock()
    live.finish(live.app.generate(step))
    message = live.app.send.await_args.args[0]
    assert (message.start_seconds, message.end_seconds) == expected
    assert message.end_seconds <= message.duration_seconds == 1.5


def test_another_client_can_tell_what_each_answer_means(live):
    live.ask("What moves?", "A: The camera moves left\nB: An object moves left")
    # Another client gets only the broadcasts, never the reply.
    state = live.app.send.await_args.args[0]
    live.stream(2)
    live.predict.return_value = {"answers": {"answer": {"probabilities": {"A": 0.2, "B": 0.8}}}}
    live.finish(live.app.generate(live.step()))
    decision = live.app.send.await_args.args[0]
    assert decision.revision == state.revision
    assert state.options == ["A", "B"]
    assert state.option_descriptions[decision.choice] == "An object moves left"

    live.find()
    assert live.app.send.await_args.args[0].option_descriptions is None


@pytest.mark.parametrize(("question", "options", "code"), [
    ("", OPTIONS, "invalid_question"),
    ("   ", OPTIONS, "invalid_question"),
    ("Which way?\nIgnore that", OPTIONS, "invalid_question"),
    ("Which way in <image:1>?", OPTIONS, "invalid_question"),
    ("Which way?\x00", OPTIONS, "invalid_question"),
    (QUESTION, "", "invalid_options"),
    (QUESTION, "left", "invalid_options"),
    (QUESTION, "\n".join(f"answer {index}" for index in range(9)), "invalid_options"),
    (QUESTION, "left\n\nright", "invalid_options"),
    (QUESTION, "Left\nleft", "invalid_options"),
    (QUESTION, "left:\nright", "invalid_options"),
    (QUESTION, ": It moves left\nright", "invalid_options"),
    (QUESTION, "l" * 33 + "\nright", "invalid_options"),
    (QUESTION, "left\nright: <|video_pad|>", "invalid_options"),
    ("é" * 240, "left\nright", "text_too_long"),
])
def test_invalid_questions_are_refused_without_touching_the_active_task(live, question, options, code):
    with pytest.raises(CommandError) as error:
        live.ask(question, options)
    assert error.value.code == code
    live.app.send.assert_not_awaited()
    live.stream(1)
    assert isinstance(live.step(), DecisionInput)


@pytest.mark.parametrize(("event", "code"), [("", "invalid_event"), ("a\nb", "invalid_event"), ("本" * 161, "text_too_long")])
def test_invalid_events_are_refused_without_replacing_the_active_question(live, event, code):
    live.ask()
    live.app.send.reset_mock()
    with pytest.raises(CommandError) as error:
        live.find(event)
    assert error.value.code == code
    live.app.send.assert_not_awaited()
    live.stream(2)
    assert live.step().query_revision == 1


def test_video_commands_need_a_session(live):
    live.app.state = None
    for command in (live.ask, live.find):
        with pytest.raises(CommandError) as error:
            command()
        assert error.value.code == "no_active_session"
    live.app.send.assert_not_awaited()


def result_for(step):
    return VideoResult(
        answer={"left": 0.9, "right": 0.1}, frames=len(step.clip.frames), duration=step.clip.duration,
        max_gap=0.5, start_us=step.clip.start_us, end_us=step.clip.end_us,
        query_revision=step.query_revision, task_revision=step.task_revision, source_id=step.source_id,
    )


@pytest.mark.parametrize("change", ["question", "event", "window", "task", "session"])
def test_a_change_empties_the_window_and_drops_the_answer_in_flight(live, change):
    live.ask()
    live.stream(8)
    old = live.step()
    live.stream(1, start_us=8 * SECOND)
    if change == "question":
        assert live.ask("Is the mug moving?", "yes\nno").revision == 2
    elif change == "event":
        assert live.find().revision == 2
    elif change == "window":
        assert live.ask(window_seconds=4.0).revision == 2
    elif change == "task":
        # The task under the video is still packing, so this also covers going back to the same one.
        assert asyncio.run(live.app.set_task("packing")) == TaskSet(task="packing")
        live.app.send.assert_awaited_with(StateUpdate(task="packing"))
        assert live.app._window is None
    else:
        live.app.end()
        assert live.app._window is None
        live.start()
    live.app.send.reset_mock()
    live.finish(result_for(old))
    live.app.send.assert_not_awaited()

    if change in ("task", "session"):
        live.stream(1, start_us=20 * SECOND)
        step = live.step()
        assert isinstance(step, DecisionInput)
        assert step.task == "packing"
        live.predict.return_value = {"answers": {"kit": {"choice": "mug", "probabilities": {"mug": 0.9}}}}
        live.finish(live.app.generate(step))
        assert isinstance(live.app.send.await_args.args[0], PackingCheck)
        assert "videos" not in live.predict.call_args.args[0]
    else:
        # Frames queued before the command are gone, so the window has to fill again.
        with pytest.raises(ApplicationError, match="new camera video"):
            live.step()
        live.stream(4, start_us=9 * SECOND)
        assert live.step().clip.start_us == 9 * SECOND


def test_repeating_the_active_question_keeps_its_window_and_revision(live):
    first = live.ask()
    live.stream(8)
    live.step()
    assert live.ask() == first
    live.stream(1, start_us=8 * SECOND)
    assert live.step().clip.end_us > 8 * SECOND


def test_the_checklist_is_refused_during_video_and_kept_for_later(live):
    asyncio.run(live.app.set_checklist("Mug"))
    live.ask()
    with pytest.raises(CommandError) as error:
        asyncio.run(live.app.set_checklist("Pen"))
    assert error.value.code == "wrong_task"
    asyncio.run(live.app.set_task("packing"))
    live.stream(1)
    assert live.step().checklist == ("Mug",)


def test_a_slow_step_never_builds_up_a_queue_of_windows(live):
    live.ask()
    live.stream(8, fps=30)
    live.step()
    # The step takes 20 s. The track keeps its newest 128 frames, and one step answers for them.
    live.stream(20, start_us=8 * SECOND, fps=30)
    assert live.camera.available == 128
    step = live.step()
    assert live.camera.available == 0
    assert step.clip.end_us > 27 * SECOND
    assert step.clip.start_us > 23 * SECOND
    live.now += 5
    with pytest.raises(ApplicationError, match="new camera video"):
        live.step()


def test_checks_are_at_least_a_quarter_second_apart(live):
    live.ask(window_seconds=4.0)
    live.stream(1)
    live.step()
    live.stream(0.125, start_us=SECOND)
    live.now -= 0.0625
    with pytest.raises(ApplicationError, match="next video check"):
        live.step()
    # The frame that arrived during the wait still counts as new.
    live.now += 0.25
    assert live.step().clip.end_us >= SECOND


def test_a_browser_camera_runs_on_an_approximate_clock(live):
    live.ask()
    steps = live.browse(9)
    assert steps[0].clip.duration == 1.5
    clip = steps[-1].clip
    # Every frame was read as it arrived, so the read times keep the real spacing.
    assert clip.timestamps == tuple(index / 2 for index in range(CLIP_FRAMES))
    live.predict.return_value = {"answers": {"answer": {"probabilities": {"left": 1.0}}}}
    live.finish(live.app.generate(steps[-1]))
    message = live.app.send.await_args.args[0]
    assert message.clock == "approximate"
    assert (message.window_start_us, message.window_end_us) == (None, None)


def test_a_backlog_without_capture_times_adds_only_its_newest_frame(live):
    live.ask()
    for value in (10, 20, 30, 40):
        live.push(None, value)
    live.now += 6
    # Four frames came at one read. Their spacing is unknown, so they can't fill a window.
    with pytest.raises(ApplicationError, match="new camera video"):
        live.step()
    assert live.camera.available == 0
    [(time_us, frame)] = live.app._window._samples
    assert time_us == round(live.now * SECOND)
    assert frame.max() == 40


def test_a_slow_step_leaves_a_visible_gap_on_an_approximate_clock(live):
    live.ask()
    step = live.browse(3)[-1]
    live.predict.return_value = {"answers": {"answer": {"probabilities": {"left": 1.0}}}}
    live.stream(3, stamped=False, value=7)
    live.finish(live.app.generate(step), elapsed=3)
    step = live.step()
    # 48 frames queued during the step. Only the newest counts, at the time it was read.
    assert step.clip.timestamps[-1] - step.clip.timestamps[-2] >= 3
    assert [int(frame.max()) for frame in step.clip.frames][-2:] == [0, 7]
    assert all(earlier < later for earlier, later in pairwise(step.clip.timestamps))
    live.finish(live.app.generate(step))
    assert live.app.send.await_args.args[0].max_gap_seconds >= 3


def test_a_step_longer_than_the_window_starts_it_again(live):
    live.ask(window_seconds=4.0)
    live.browse(4)
    live.stream(5, stamped=False)
    with pytest.raises(ApplicationError, match="new camera video"):
        live.step()
    assert len(live.app._window._samples) == 1


@pytest.mark.parametrize("stamped", [True, False])
@pytest.mark.parametrize("first", ["ada", None])
def test_a_new_sender_never_shares_a_window_with_the_last_one(live, stamped, first):
    live.ask()
    if stamped:
        live.stream(4, value=10, sender=first)
        # Both senders' frames are in this one read, and the second clock carries straight on.
        live.stream(3, start_us=4 * SECOND, value=200, sender="bo")
        steps = [live.step()]
        assert steps[0].clip.start_us == 4 * SECOND
    else:
        assert bool(live.browse(4, value=10, sender=first)) == (first is not None)
        steps = live.browse(3, value=200, sender="bo")
        # Going back from an unknown sender takes one extra read to tell the clients.
        assert steps[0].clip.duration == 1.5
    assert steps
    for step in steps:
        assert {int(frame.min()) for frame in step.clip.frames} == {200}


@pytest.mark.parametrize("stamped", [True, False])
@pytest.mark.parametrize("ask", ["ask", "find"])
def test_frames_without_a_sender_never_reach_the_model_and_every_client_is_told_why(live, stamped, ask):
    getattr(live, ask)()
    asked = live.app.send.await_args.args[0]
    assert asked.blocked_by is None
    # Two unknown cameras look exactly like one, so neither may fill a window.
    for turn in range(6):
        live.stream(2, start_us=2 * turn * SECOND, stamped=stamped, value=10 + turn % 2 * 190, sender=None)
        if turn == 0:
            told = live.notice()
            assert (told.task, told.revision, told.blocked_by) == ("video", asked.revision, "unknown_sender")
            assert (told.question, told.event, told.source_id) == (asked.question, asked.event, None)
        with pytest.raises(ApplicationError, match="known sender"):
            live.step()
        assert not live.app._window._samples
    live.app.send.assert_awaited_once()
    live.predict.assert_not_called()

    live.push(20 * SECOND if stamped else None, 30, "ada")
    told = live.notice()
    assert (told.revision, told.blocked_by, told.source_id) == (asked.revision, None, IDS["ada"])
    steps = live.browse(3, value=30, sender="ada")
    live.app.send.assert_awaited_once()
    assert steps
    for step in steps:
        assert {int(frame.min()) for frame in step.clip.frames} == {30}


def test_a_known_window_does_not_survive_frames_without_a_sender(live):
    live.ask()
    live.stream(8, value=10)
    step = live.step()
    live.push(8 * SECOND, 200, None)
    live.app.send.reset_mock()
    live.finish(result_for(step))
    # The answer in flight is dropped, and nothing from before the unknown frame is kept.
    live.app.send.assert_not_awaited()
    live.stream(2, start_us=9 * SECOND, value=30)
    clip = live.step().clip
    assert clip.start_us == 9 * SECOND
    assert {int(frame.min()) for frame in clip.frames} == {30}


def test_a_new_question_or_task_clears_the_unknown_sender_report(live):
    live.ask()
    live.push(0, 10, None)
    assert live.notice().blocked_by == "unknown_sender"
    live.find()
    assert live.app.send.await_args.args[0].blocked_by is None
    live.push(0, 10, None)
    assert live.notice().blocked_by == "unknown_sender"
    asyncio.run(live.app.set_task("packing"))
    assert live.app.send.await_args.args[0] == StateUpdate(task="packing")
    # Single-frame tasks look at one frame at a time, so they don't need to know the sender.
    live.push(1, 10, None)
    assert isinstance(live.step(), DecisionInput)


def test_the_model_half_returns_a_notice_unchanged_without_its_weights():
    notice = pickle.loads(pickle.dumps(SenderNotice(source_id=None, task_revision=3)))
    assert DecisionModel().generate(notice) == SenderNotice(source_id=None, task_revision=3)


@pytest.mark.parametrize("change", ["question", "task", "session"])
def test_a_notice_from_before_a_change_is_dropped(live, change):
    live.ask()
    live.push(0, 10, None)
    result = live.app.generate(live.step())
    if change == "question":
        live.find()
    elif change == "task":
        asyncio.run(live.app.set_task("packing"))
    else:
        live.app.end()
        live.start()
    live.app.send.reset_mock()
    live.finish(result)
    live.app.send.assert_not_awaited()
    assert live.app.state._sender_unknown is False


def test_a_known_sender_during_a_notice_drops_it(live):
    live.ask()
    live.push(0, 10, None)
    result = live.app.generate(live.step())
    live.stream(2, start_us=SECOND, value=30)
    live.app.send.reset_mock()
    live.finish(result)
    live.app.send.assert_not_awaited()
    # Nobody was told of a problem, so the window just runs.
    assert {int(frame.min()) for frame in live.step().clip.frames} == {30}


def test_an_unknown_sender_during_the_clearing_notice_keeps_the_block(live):
    live.ask()
    live.push(0, 10, None)
    live.notice()
    live.push(SECOND, 30, "ada")
    result = live.app.generate(live.next_step())
    live.push(2 * SECOND, 200, None)
    live.app.send.reset_mock()
    live.finish(result)
    live.app.send.assert_not_awaited()
    with pytest.raises(ApplicationError, match="known sender"):
        live.step()
    live.push(3 * SECOND, 30, "ada")
    assert live.notice().blocked_by is None


def test_a_notice_dropped_by_two_switches_is_raised_again(live):
    live.ask()
    live.push(0, 10, None)
    result = live.app.generate(live.step())
    live.push(SECOND, 30, "ada")
    live.push(2 * SECOND, 200, None)
    live.app.send.reset_mock()
    live.finish(result)
    live.app.send.assert_not_awaited()
    assert live.notice().blocked_by == "unknown_sender"


def test_a_sender_who_comes_back_starts_again_too(live):
    live.ask()
    live.stream(4, value=10)
    live.stream(0.5, start_us=4 * SECOND, value=200, sender="bo")
    live.stream(2, start_us=5 * SECOND, value=30)
    clip = live.step().clip
    assert clip.start_us == 5 * SECOND
    assert {int(frame.min()) for frame in clip.frames} == {30}


def test_one_frame_from_someone_else_in_a_backlog_still_splits_the_window(live):
    live.ask()
    live.stream(4, value=10)
    live.push(None, 200, "bo")
    live.stream(1, start_us=4 * SECOND, value=30)
    # The other frame has no usable time, but the frames around it are no longer one camera.
    with pytest.raises(ApplicationError, match="new camera video"):
        live.step()
    assert {int(frame.min()) for _, frame in live.app._window._samples} == {30}


def test_a_handoff_during_a_step_drops_the_last_senders_answer(live):
    live.ask()
    live.stream(8, sender="ada")
    step = live.step()
    live.stream(1, start_us=8 * SECOND, value=200, sender="bo")
    live.app.send.reset_mock()
    live.finish(result_for(step))
    live.app.send.assert_not_awaited()
    # The question stays active for the new sender, under the same revision.
    live.stream(1, start_us=9 * SECOND, value=200, sender="bo")
    step = live.step()
    assert step.clip.start_us == 8 * SECOND
    live.finish(result_for(step))
    assert live.app.send.await_args.args[0].revision == 1


@pytest.mark.parametrize("stamped", [True, False])
def test_a_camera_switch_under_the_same_id_goes_unnoticed(live, stamped):
    """A known limit, not a goal: the runtime marks neither a republish nor a reconnect in place.

    If this fails because the runtime now marks them, use that and correct the README.
    """
    live.ask()
    if stamped:
        live.stream(4, value=10)
        first = live.step()
        live.stream(2, start_us=4 * SECOND, value=200)
        second = live.next_step()
    else:
        first = live.browse(4, value=10)[-1]
        second = live.browse(2, value=200)[-1]
    assert {int(frame.min()) for frame in second.clip.frames} == {10, 200}
    assert (second.source_id, second.query_revision) == (first.source_id, first.query_revision)


def test_a_new_session_separates_two_cameras_under_the_same_id(live):
    live.ask()
    live.stream(4, value=10)
    live.step()
    live.app.end()
    live.start()
    live.ask()
    live.stream(4, start_us=4 * SECOND, value=200)
    assert {int(frame.min()) for frame in live.step().clip.frames} == {200}


def test_a_client_back_under_a_new_id_starts_a_new_window_and_drops_the_old_answer(live):
    live.ask()
    live.stream(8, sender="ada")
    step = live.step()
    live.camera.close()
    live.camera.reset()
    live.stream(1, start_us=8 * SECOND, value=200, sender="ada-again")
    live.app.send.reset_mock()
    live.finish(result_for(step))
    live.app.send.assert_not_awaited()
    assert {int(frame.min()) for _, frame in live.app._window._samples} == {200}


def test_an_answer_for_a_closed_track_is_dropped(live):
    live.ask()
    live.stream(8)
    step = live.step()
    live.stream(1, start_us=8 * SECOND)
    live.camera.close()
    live.app.send.reset_mock()
    live.finish(result_for(step))
    live.app.send.assert_not_awaited()


def test_the_same_senders_answer_is_kept_when_more_frames_arrive(live):
    live.ask()
    live.stream(8)
    step = live.step()
    live.stream(1, start_us=8 * SECOND)
    live.app.send.reset_mock()
    live.finish(result_for(step))
    live.app.send.assert_awaited_once()
    # The frames read then still count as new.
    assert live.step().clip.end_us > 8 * SECOND


def test_every_client_is_told_which_camera_answers_before_its_first_result(live):
    live.ask()
    assert live.app.send.await_args.args[0].source_id is None
    for turn, sender in enumerate(("ada", "bo", "ada")):
        live.stream(2, start_us=2 * turn * SECOND, sender=sender)
        told = live.notice()
        assert (told.revision, told.source_id, told.blocked_by) == (1, IDS[sender], None)
        step = live.next_step()
        live.finish(result_for(step))
        assert live.app.send.await_args.args[0].source_id == IDS[sender]
    # A new query has no camera until its first frame.
    live.find()
    assert live.app.send.await_args.args[0].source_id is None


def hand_over_after_the_last_read(live, result, stamp):
    """Finish a step while another camera's first frame lands after the app's last read of the track."""
    read = live.app._read_camera

    def read_then_hand_over(window, now):
        read(window, now)
        live.push(stamp, 200, "bo")

    live.app._read_camera = read_then_hand_over
    live.app.send.reset_mock()
    live.finish(result)
    live.app._read_camera = read
    assert live.camera.available == 1
    live.app.send.assert_awaited_once()
    return live.app.send.await_args.args[0]


def test_an_answer_that_loses_the_race_with_a_new_camera_names_the_old_one(live):
    # The runtime takes frames in while the app sends, so no check in the app can prevent this.
    live.ask()
    live.stream(8)
    late = hand_over_after_the_last_read(live, result_for(live.step()), 8 * SECOND)
    assert isinstance(late, VideoDecision)
    assert late.source_id == IDS["ada"]

    # It is the only one. The next step names the new camera and keeps nothing from the old one.
    assert live.notice().source_id == IDS["bo"]
    live.stream(2, start_us=9 * SECOND, value=200, sender="bo")
    step = live.next_step()
    assert {int(frame.min()) for frame in step.clip.frames} == {200}
    live.finish(result_for(step))
    assert live.app.send.await_args.args[0].source_id == IDS["bo"]


def test_a_new_camera_right_after_an_announcement_is_announced_next(live):
    live.ask()
    live.push(0, 10)
    told = hand_over_after_the_last_read(live, live.app.generate(live.next_step()), SECOND)
    assert told.source_id == IDS["ada"]
    assert live.notice().source_id == IDS["bo"]


def test_each_client_learns_only_its_own_id_when_it_joins_and_when_it_asks(live):
    for name in ("ada", "watcher"):
        got = []
        asyncio.run(live.app.greet(client(name, got.append)))
        assert got == [ConnectionInfo(connection_id=IDS[name])]
    live.app.send.assert_not_awaited()
    for name in ("ada", "watcher"):
        asked = live.app.set_video_question(client(name), QUESTION, OPTIONS, 8.0)
        assert asyncio.run(asked).connection_id == IDS[name]
        found = live.app.set_video_event(client(name), "A wave", 8.0)
        assert asyncio.run(found).connection_id == IDS[name]


def test_a_model_error_ends_the_step_loudly(live):
    with pytest.raises(RuntimeError, match="inference failed"):
        asyncio.run(live.app.process_output(StepOutcome(error=RuntimeError("inference failed"))))
    live.app.send.assert_not_awaited()


class Feed:
    def __init__(self, seconds=8.0):
        self.window = VideoWindow(seconds, 0)
        self.count = 0

    def push(self, *stamps, value=0, **size):
        for stamp in stamps:
            self.count += 1
            frame = InputFrame(picture(value, **size), capture_time_us=stamp)
            self.window.extend([(frame, "ada")], self.count, self.count / 16)
        return self.window.take()


def halves(start, stop):
    return [index * SECOND // 2 for index in range(start, stop)]


def test_the_window_rolls_and_stays_within_its_bounds():
    feed = Feed()
    clips = [clip for index in range(16 * 60) if (clip := feed.push(index * SECOND // 16))]
    assert len(clips) == 60 * 2 - 3
    for clip in clips:
        assert 4 <= len(clip.frames) <= CLIP_FRAMES
        assert len(clip.frames) == len(clip.timestamps)
        assert clip.timestamps[0] == 0
        assert all(earlier < later for earlier, later in pairwise(clip.timestamps))
        assert clip.timestamps[-1] == clip.duration < 8.0
        assert sum(frame.nbytes for frame in clip.frames) <= CLIP_FRAMES * FRAME_PIXELS * 3
    assert clip.end_us - clip.start_us == 7_500_000


@pytest.mark.parametrize(("seconds", "fps"), [(4, 15), (8, 24), (30, 30), (4, 1)])
def test_every_window_and_frame_rate_fills_with_even_samples(seconds, fps):
    feed = Feed(seconds)
    clip = None
    for index in range(seconds * 2 * fps):
        clip = feed.push(index * SECOND // fps) or clip
    gap = max(seconds / CLIP_FRAMES, 1 / fps)
    assert len(clip.frames) >= min(CLIP_FRAMES, seconds * fps) - 1
    assert all(later - earlier <= gap + 1 / fps for earlier, later in pairwise(clip.timestamps))


def test_late_and_repeated_frames_are_skipped():
    feed = Feed()
    assert feed.push(*halves(0, 4)).end_us == 1_500_000
    assert feed.push(1_500_000, 1_400_000, 1_000_000) is None
    assert feed.push(2_000_000).timestamps == (0, 0.5, 1.0, 1.5, 2.0)


def test_a_restarted_clock_starts_a_new_window():
    feed = Feed()
    feed.push(*halves(100, 110))
    assert feed.push(0) is None
    clip = feed.push(*halves(1, 4))
    assert (clip.start_us, clip.end_us) == (0, 1_500_000)


def test_one_wild_stamp_does_not_stall_the_window():
    feed = Feed()
    feed.push(*halves(0, 8))
    assert feed.push(10**15) is None
    assert feed.push(*halves(8, 12)).start_us == 4_000_000


def test_a_pause_shorter_than_the_window_keeps_its_real_timing():
    feed = Feed()
    feed.push(*halves(0, 6))
    assert feed.push(6 * SECOND).timestamps == (0, 0.5, 1.0, 1.5, 2.0, 2.5, 6.0)
    # A longer one leaves nothing recent enough to use.
    assert feed.push(20 * SECOND) is None


def test_frames_with_and_without_stamps_never_share_a_window():
    feed = Feed()
    feed.push(*halves(0, 6))
    assert feed.push(None) is None
    assert feed.push(*halves(7, 10)) is None
    assert feed.push(*halves(10, 11)).start_us == 3_500_000


def test_a_resolution_change_keeps_the_window_and_a_rotation_restarts_it():
    feed = Feed()
    small = feed.push(*halves(0, 4), width=160, height=120)
    clip = feed.push(*halves(4, 6), width=640, height=480)
    assert len(clip.frames) == 6
    assert {frame.shape for frame in clip.frames} == {small.frames[0].shape}
    assert feed.push(*halves(6, 7), width=480, height=640) is None
    clip = feed.push(*halves(7, 10), width=480, height=640)
    assert clip.start_us == 3 * SECOND
    assert clip.frames[0].shape == (416, 288, 3)


def test_a_restarted_track_starts_a_new_window():
    feed = Feed()
    feed.push(*halves(0, 8))
    feed.count = 0
    assert feed.push(*halves(8, 10)) is None
    assert feed.push(*halves(10, 12)).start_us == 4 * SECOND


def test_the_window_owns_its_pixels():
    window = VideoWindow(8.0, 0)
    size = clip_frame_size(416, 288)
    data = picture(7, *size)
    for index, stamp in enumerate(halves(0, 4), 1):
        window.extend([(InputFrame(data, capture_time_us=stamp), "ada")], index, float(index))
    data[:] = 200
    assert {int(frame.max()) for frame in window.take().frames} == {7}


@pytest.mark.parametrize("shape", [
    (640, 480), (480, 640), (1280, 720), (1920, 1080), (512, 512), (1024, 512), (160, 120), (3000, 32), (32, 3000),
    # The thinnest pictures upstream takes are 200 to 1.
    (1, 199), (199, 1), (1, 200), (200, 1), (10, 2000), (2000, 10), (1, 1),
])
def test_frames_fit_the_models_pixel_budget_and_grid(shape):
    width, height = clip_frame_size(*shape)
    assert width >= GRID and height >= GRID
    assert width % GRID == height % GRID == 0
    assert width * height <= FRAME_PIXELS
    assert (width >= height) == (shape[0] >= shape[1])


def test_every_shape_upstream_takes_has_a_valid_size():
    for long in range(1, 201):
        for size in (clip_frame_size(1, long), clip_frame_size(long, 1)):
            assert min(size) >= GRID and size[0] * size[1] <= FRAME_PIXELS


@pytest.mark.parametrize(("width", "height"), [(1, 199), (199, 1)])
def test_the_thinnest_cameras_still_fill_a_window(width, height):
    clip = Feed().push(*halves(0, 4), width=width, height=height)
    assert {frame.shape for frame in clip.frames} == {(*clip_frame_size(width, height)[::-1], 3)}
