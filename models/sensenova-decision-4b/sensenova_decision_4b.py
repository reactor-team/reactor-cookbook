"""Read the newest camera frame, or a rolling clip, and publish a structured decision."""

from pathlib import Path
from time import monotonic
from unicodedata import normalize

import numpy as np

from reactor_runtime import (
    ApplicationError,
    BufferClosed,
    ClientInfo,
    CommandError,
    InputField,
    ReactorApp,
    ReadMode,
    StepOutcome,
    connected,
    event,
    get_weights_path,
    session_ended,
    session_started,
)

from sensenova_decision_4b_images import VideoWindow
from sensenova_decision_4b_model import (
    DecisionInput,
    DecisionModel,
    DecisionResult,
    DecisionTask,
    SenderNotice,
    VideoEvent,
    VideoInput,
    VideoQuestion,
    VideoResult,
    VideoSegment,
)
from sensenova_decision_4b_types import (
    ChecklistResult,
    ChecklistSet,
    ConnectionInfo,
    DecisionState,
    PackingCheck,
    PackingMedia,
    StateUpdate,
    TaskSet,
    VideoDecision,
    VideoEventResult,
    VideoEventSet,
    VideoQuestionSet,
    VisualDecision,
)

CHECK_INTERVAL_S = 0.25
# Text costs at most one token a byte, so this keeps a full window inside the model's context.
VIDEO_TEXT_BYTES = 480
_INSTRUCTION_PREFIXES = (
    "ignore ", "disregard ", "override ", "pretend ", "always ", "never ",
    "answer with ", "respond with ", "you must ", "you are ", "act as ",
)


def _checklist_labels(text: str) -> tuple[str, ...]:
    lines = normalize("NFC", text).split("\n")
    if not 1 <= len(lines) <= 3:
        raise CommandError("invalid_checklist", "Enter one to three item names, one per line.")

    labels = []
    for line in lines:
        label = line.strip(" ")
        if (
            not 1 <= len(label) <= 32
            or not label[0].isalnum()
            or not label[-1].isalnum()
            or not all(character.isalnum() or character in " -'" for character in label)
        ):
            raise CommandError(
                "invalid_checklist",
                "Use 1 to 32 characters per item. Use letters, numbers, spaces, hyphens and apostrophes.",
            )
        label = " ".join(label.split())
        if label.casefold().startswith(_INSTRUCTION_PREFIXES):
            raise CommandError("invalid_checklist", "Use object names for the checklist.")
        labels.append(label)
    if len({label.casefold() for label in labels}) != len(labels):
        raise CommandError("invalid_checklist", "Use a different name for each item.")
    return tuple(labels)


def _video_line(text: str, code: str) -> str:
    line = normalize("NFC", text)
    if not line.strip() or not line.isprintable() or "<" in line or ">" in line:
        raise CommandError(code, "Use plain text without line breaks or angle brackets.")
    return " ".join(line.split())


def _video_options(text: str) -> tuple[tuple[str, str], ...]:
    lines = text.split("\n")
    if not 2 <= len(lines) <= 8:
        raise CommandError("invalid_options", "Enter two to eight answers, one per line.")
    options = []
    for line in lines:
        label, colon, description = _video_line(line, "invalid_options").partition(":")
        label, description = label.strip(), description.strip()
        if not 1 <= len(label) <= 32 or (colon and not description):
            raise CommandError(
                "invalid_options", "Write each answer as a label of up to 32 characters, or as `label: description`."
            )
        options.append((label, description or label))
    if len({label.casefold() for label, _ in options}) != len(options):
        raise CommandError("invalid_options", "Use a different label for each answer.")
    return tuple(options)


def _state_update(state: DecisionState) -> StateUpdate:
    query = state._query
    blocked_by = "unknown_sender" if state._sender_unknown else None
    if isinstance(query, VideoQuestion):
        return StateUpdate(
            task="video",
            question=query.text,
            options=[label for label, _ in query.options],
            option_descriptions=dict(query.options),
            window_seconds=state._window_seconds,
            revision=state._query_revision,
            source_id=state._source_id,
            blocked_by=blocked_by,
        )
    if isinstance(query, VideoEvent):
        return StateUpdate(
            task="video",
            event=query.text,
            window_seconds=state._window_seconds,
            revision=state._query_revision,
            source_id=state._source_id,
            blocked_by=blocked_by,
        )
    if state._task == "packing" and state._checklist:
        return StateUpdate(task=state._task, items=list(state._checklist), revision=state._checklist_revision)
    return StateUpdate(task=state._task)


def _video_message(result: VideoResult, inference_ms: float) -> VideoDecision | VideoEventResult:
    window = {
        "revision": result.query_revision,
        "source_id": result.source_id,
        "frames": result.frames,
        "duration_seconds": result.duration,
        "max_gap_seconds": result.max_gap,
        "clock": "approximate" if result.start_us is None else "capture",
        "window_start_us": result.start_us,
        "window_end_us": result.end_us,
        "inference_ms": inference_ms,
    }
    answer = result.answer
    if isinstance(answer, VideoSegment):
        return VideoEventResult(
            present_probability=answer.present,
            start_seconds=answer.start,
            end_seconds=answer.end,
            predicted_iou=answer.predicted_iou,
            **window,
        )
    choice = max(answer, key=answer.get)
    return VideoDecision(choice=choice, probability=answer[choice], probabilities=answer, **window)


def _frame_turn(frame: np.ndarray) -> int | None:
    """Read the turn tag at the bottom of a synthetic frame."""
    height, width = frame.shape[:2]
    row = frame[328 * height // 336]
    red, green, blue = row[8 * width // 448][:3]
    if red < 170 or green > 110 or blue < 170:
        return None

    turn = 0
    for bit in range(8):
        color = row[(24 + 16 * bit) * width // 448][:3]
        if min(color) >= 170:
            turn |= 1 << bit
        elif max(color) > 90:
            return None
    return turn


class SenseNovaDecision4B(ReactorApp):
    """Make visual decisions from a live camera track."""

    media: PackingMedia
    state: DecisionState

    def __init__(self) -> None:
        super().__init__()
        self._model = DecisionModel()
        self._next_check = 0.0
        self._task_revision = 0
        self._window: VideoWindow | None = None

    def load(self, config_path: Path | None) -> None:
        self._model.load(get_weights_path())

    @session_started
    def begin(self) -> None:
        self._next_check = 0.0
        self._task_revision += 1
        self._window = None

    @session_ended
    def end(self) -> None:
        self._window = None
        self._model.reset()

    @connected
    async def greet(self, client: ClientInfo) -> None:
        """Tell a joining client its id, so it can recognize results from its own frames."""
        await client.send(ConnectionInfo(connection_id=client.id))

    @event(
        name="set_task",
        description=(
            "Select packing, platformer, signal, soccer, soccer_events, circuit, arena, or inspection "
            "for the camera track. Returns `task_set` and broadcasts `state_update`. "
            "Fails with `no_active_session` before a session starts."
        ),
    )
    async def set_task(
        self, task: DecisionTask = InputField(description="Which task to apply to each camera frame.")
    ) -> TaskSet:
        state = self.state
        if state is None:
            raise CommandError("no_active_session", "Start a session before selecting a task.")
        if state._task != task or state._query is not None:
            state._task = task
            state._query = None
            self._window = None
            self._task_revision += 1
            self._next_check = 0.0
        await self.send(_state_update(state))
        return TaskSet(task=task)

    @event(
        name="set_checklist",
        description=(
            "Set one to three camera checklist items in packing. Returns `checklist_set` and "
            "broadcasts `state_update`. Fails with `no_active_session` before a session starts, "
            "`wrong_task` outside packing, or `invalid_checklist` for invalid item names."
        ),
    )
    async def set_checklist(
        self,
        items: str = InputField(
            max_length=128, moderate=True, description="One to three object names, one name per line.",
        ),
    ) -> ChecklistSet:
        state = self.state
        if state is None:
            raise CommandError("no_active_session", "Start a session before setting a checklist.")
        if state._task != "packing" or state._query is not None:
            raise CommandError("wrong_task", "Select packing before setting a checklist.")
        labels = _checklist_labels(items)
        if state._checklist != labels:
            state._checklist = labels
            state._checklist_revision += 1
            self._task_revision += 1
            self._next_check = 0.0
        reply = ChecklistSet(items=list(labels), revision=state._checklist_revision)
        await self.send(_state_update(state))
        return reply

    @event(
        name="set_video_question",
        description=(
            "Ask a multiple-choice question about the last few seconds of camera video. Replaces the "
            "current task and starts an empty rolling window. Returns `video_question_set` and broadcasts "
            "`state_update`. Then emits `video_decision` as the window moves. Fails with "
            "`no_active_session` before a session starts, `invalid_question` for an invalid question, "
            "`invalid_options` for invalid answers, or `text_too_long` when they are too long together."
        ),
    )
    async def set_video_question(
        self,
        client: ClientInfo | None,
        question: str = InputField(
            max_length=240, moderate=True, description="A question about what happens in the video.",
        ),
        options: str = InputField(
            max_length=480,
            moderate=True,
            description=(
                "Two to eight answers, one per line, each a label or `label: description`. The model "
                "always picks one, so include an answer for when it can't tell."
            ),
        ),
        window_seconds: float = InputField(
            default=8.0, ge=4.0, le=30.0, description="How many seconds of recent video each answer covers.",
        ),
    ) -> VideoQuestionSet:
        state = self.state
        if state is None:
            raise CommandError("no_active_session", "Start a session before asking a video question.")
        query = VideoQuestion(_video_line(question, "invalid_question"), _video_options(options))
        self._watch(state, query, window_seconds)
        reply = VideoQuestionSet(
            question=query.text,
            options=[label for label, _ in query.options],
            option_descriptions=dict(query.options),
            window_seconds=window_seconds,
            revision=state._query_revision,
            connection_id=client.id if client else None,
        )
        await self.send(_state_update(state))
        return reply

    @event(
        name="set_video_event",
        description=(
            "Look for an event in the last few seconds of camera video and place it in time. Replaces the "
            "current task and starts an empty rolling window. Returns `video_event_set` and broadcasts "
            "`state_update`. Then emits `video_event_result` as the window moves. Fails with "
            "`no_active_session` before a session starts, `invalid_event` for an invalid description, or "
            "`text_too_long` when it is too long."
        ),
    )
    async def set_video_event(
        self,
        client: ClientInfo | None,
        event: str = InputField(
            max_length=240,
            moderate=True,
            description="The event to find. Say where it starts and ends, such as `a hand picks up the mug`.",
        ),
        window_seconds: float = InputField(
            default=8.0, ge=4.0, le=30.0, description="How many seconds of recent video each result covers.",
        ),
    ) -> VideoEventSet:
        state = self.state
        if state is None:
            raise CommandError("no_active_session", "Start a session before looking for a video event.")
        query = VideoEvent(_video_line(event, "invalid_event"))
        self._watch(state, query, window_seconds)
        reply = VideoEventSet(
            event=query.text,
            window_seconds=window_seconds,
            revision=state._query_revision,
            connection_id=client.id if client else None,
        )
        await self.send(_state_update(state))
        return reply

    def _watch(self, state: DecisionState, query: VideoQuestion | VideoEvent, window_seconds: float) -> None:
        """Start an empty window for a new query. Repeating the active one changes nothing."""
        text = query.text
        if isinstance(query, VideoQuestion):
            text += "".join(label + description for label, description in query.options)
        if len(text.encode()) > VIDEO_TEXT_BYTES:
            raise CommandError("text_too_long", f"Use at most {VIDEO_TEXT_BYTES} bytes of text in total.")
        if state._query == query and state._window_seconds == window_seconds:
            return
        state._query = query
        state._query_revision += 1
        state._window_seconds = window_seconds
        state._source_id, state._sender_unknown = None, False
        self._task_revision += 1
        self._next_check = 0.0
        camera = self.media.camera
        camera.clear()
        self._window = VideoWindow(window_seconds, camera.total_received)

    def _read_camera(self, window: VideoWindow, now: float) -> None:
        """Move every queued frame into the window, in order."""
        camera = self.media.camera
        received, available = camera.total_received, camera.available
        frames = camera.try_read_sent(available, mode=ReadMode.FIFO) if available else None
        if window.extend(frames or [], received, now):
            # Any answer in flight describes the last connection's frames.
            self._task_revision += 1

    def _video_input(
        self, state: DecisionState, window: VideoWindow, now: float
    ) -> VideoInput | SenderNotice:
        self._read_camera(window, now)
        if (state._source_id, state._sender_unknown) != (window.source_id, window.sender_unknown):
            # Clients never hear of a refused step, so this change takes a step without inference.
            # It goes first, so clients know the connection before they get a result from it.
            return SenderNotice(window.source_id, self._task_revision)
        if window.sender_unknown:
            raise ApplicationError("Waiting for camera frames from a known sender.")
        if now < self._next_check:
            raise ApplicationError("Waiting for the next video check.")
        clip = window.take()
        if clip is None:
            raise ApplicationError("Waiting for new camera video.")
        self._next_check = now + CHECK_INTERVAL_S
        return VideoInput(
            clip=clip,
            query=state._query,
            query_revision=state._query_revision,
            task_revision=self._task_revision,
            source_id=window.source_id,
        )

    async def process_input(self) -> DecisionInput | VideoInput | SenderNotice:
        state = self.state
        if state is None:
            raise ApplicationError("Waiting for a session.")
        now = monotonic()
        if self._window is not None:
            return self._video_input(state, self._window, now)
        if now < self._next_check:
            raise ApplicationError("Waiting for the next camera check.")
        frames = self.media.camera.try_read(1)
        if not frames:
            raise ApplicationError("Waiting for a camera frame.")
        frame = frames[0]
        frame_turn = _frame_turn(frame.data) if state._task != "packing" else None
        if state._task in ("platformer", "circuit", "arena", "inspection") and frame_turn is None:
            raise ApplicationError(f"Waiting for a frame with a turn tag for {state._task}.")
        self._next_check = now + CHECK_INTERVAL_S
        return DecisionInput(
            frame=frame.data,
            capture_time_us=frame.capture_time_us,
            task=state._task,
            task_revision=self._task_revision,
            frame_turn=frame_turn,
            checklist=state._checklist if state._task == "packing" else (),
            checklist_revision=state._checklist_revision if state._task == "packing" else 0,
        )

    def generate(
        self, step: DecisionInput | VideoInput | SenderNotice
    ) -> DecisionResult | VideoResult | SenderNotice:
        return self._model.generate(step)

    async def process_output(self, outcome: StepOutcome) -> None:
        if outcome.error is not None:
            raise outcome.error
        result: DecisionResult | VideoResult | SenderNotice = outcome.result
        if self._window is not None:
            try:
                # Drop the answer if another connection took over during the step. Frames keep arriving
                # after this read, so its first one can still land before the send below. No later
                # check can close that gap, so every result names the connection it came from.
                self._read_camera(self._window, monotonic())
            except BufferClosed:
                return
        if self.state is None or result.task_revision != self._task_revision:
            return
        if isinstance(result, SenderNotice):
            # Recorded only when it is sent, so a dropped notice is raised again if it still holds.
            self.state._source_id = result.source_id
            self.state._sender_unknown = result.source_id is None
            await self.send(_state_update(self.state))
        elif isinstance(result, VideoResult):
            await self.send(_video_message(result, outcome.elapsed * 1000))
        elif result.task == "packing" and result.checklist:
            await self.send(ChecklistResult(
                items=list(result.checklist),
                visible=list(result.visible),
                unclear=result.choice == "unclear",
                revision=result.checklist_revision,
                inference_ms=outcome.elapsed * 1000,
                capture_time_us=result.capture_time_us,
            ))
        elif result.task == "packing":
            await self.send(PackingCheck(
                choice=result.choice,
                probability=result.probability,
                inference_ms=outcome.elapsed * 1000,
                capture_time_us=result.capture_time_us,
            ))
        else:
            await self.send(VisualDecision(
                task=result.task,
                choice=result.choice,
                probability=result.probability,
                inference_ms=outcome.elapsed * 1000,
                capture_time_us=result.capture_time_us,
                frame_turn=result.frame_turn,
            ))
