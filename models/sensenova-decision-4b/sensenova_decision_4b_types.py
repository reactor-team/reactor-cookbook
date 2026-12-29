"""A camera track in and structured decisions out."""

from typing import Literal

from reactor_runtime import InputState, MediaInput, MessageField, ModelMessage, Video

from sensenova_decision_4b_model import DecisionTask, VideoEvent, VideoQuestion, VisualTask


class PackingMedia(MediaInput):
    camera: Video


class DecisionState(InputState):
    _task: DecisionTask = "packing"
    _checklist: tuple[str, ...] = ()
    _checklist_revision: int = 0
    # Set while the session watches a rolling window, in place of `_task`.
    _query: VideoQuestion | VideoEvent | None = None
    _query_revision: int = 0
    _window_seconds: float = 0.0
    # The connection last announced to clients as the camera's sender.
    _source_id: int | None = None
    _sender_unknown: bool = False


class ConnectionInfo(ModelMessage):
    """Tell one client its own connection id, when it connects."""

    connection_id: int = MessageField(
        description="Your own connection id. Video results from your frames have it as their `source_id`."
    )


class PackingCheck(ModelMessage):
    """Which kit items are visible in the sampled camera frame."""

    type = "packing_check"
    choice: str = MessageField(
        default="unclear", description="One of both, mug, notebook, neither, or unclear."
    )
    probability: float = MessageField(default=0.0, description="Model probability for the selected answer.")
    inference_ms: float = MessageField(default=0.0, description="Wall time for one model step in milliseconds.")
    capture_time_us: int | None = MessageField(
        default=None, description="Timestamp attached to the sampled camera frame, when available."
    )


class TaskSet(ModelMessage):
    """Confirm the selected camera task to the caller."""

    task: DecisionTask = MessageField(description="The active task.")


class StateUpdate(ModelMessage):
    """Report the session's selected camera task to all clients."""

    task: Literal[DecisionTask, "video"] = MessageField(
        description="The active task. `video` means a video question or a video event is active."
    )
    items: list[str] | None = MessageField(default=None, description="The active custom checklist, if set.")
    revision: int | None = MessageField(
        default=None, description="Revision of the active custom checklist, video question or video event."
    )
    question: str | None = MessageField(default=None, description="The active video question, if set.")
    options: list[str] | None = MessageField(
        default=None, description="Answer labels of the active video question, if set."
    )
    option_descriptions: dict[str, str] | None = MessageField(
        default=None, description="What each answer label of the active video question means, if set."
    )
    event: str | None = MessageField(default=None, description="The active video event, if set.")
    window_seconds: float | None = MessageField(
        default=None, description="Length of the rolling video window, while one is active."
    )
    source_id: int | None = MessageField(
        default=None,
        description=(
            "Id of the connection the video window's frames come from. Sent before the first result from "
            "that connection. Null until its first frame is read, and while the sender is unknown. It "
            "stays the same if that connection switches to another camera."
        ),
    )
    blocked_by: Literal["unknown_sender"] | None = MessageField(
        default=None,
        description=(
            "Why the active video question or event gets no results, if something stops it. "
            "`unknown_sender`: the camera frames came without a sender, so the model can't tell whether "
            "they are all from one connection. Results start once frames arrive from a known connection."
        ),
    )


class VideoQuestionSet(ModelMessage):
    """Confirm the video question to the caller."""

    question: str = MessageField(description="The accepted question.")
    options: list[str] = MessageField(description="The accepted answer labels, in order.")
    option_descriptions: dict[str, str] = MessageField(
        description="What each answer label means. A label sent without a description describes itself."
    )
    window_seconds: float = MessageField(description="Length of the rolling window in seconds.")
    revision: int = MessageField(description="Revision carried by every answer to this question.")
    connection_id: int | None = MessageField(
        default=None,
        description="Your own connection id. Results from your frames have it as their `source_id`.",
    )


class VideoEventSet(ModelMessage):
    """Confirm the video event to the caller."""

    event: str = MessageField(description="The accepted event description.")
    window_seconds: float = MessageField(description="Length of the rolling window in seconds.")
    revision: int = MessageField(description="Revision carried by every result for this event.")
    connection_id: int | None = MessageField(
        default=None,
        description="Your own connection id. Results from your frames have it as their `source_id`.",
    )


class VideoDecision(ModelMessage):
    """Answer the video question for the current window of camera video."""

    revision: int = MessageField(description="Revision of the question this answers.")
    source_id: int = MessageField(
        description=(
            "Id of the connection that sent the window's frames. Compare it with your own `connection_id`. "
            "When another connection takes over, one more result from the last one can still arrive, with "
            "the last one's id. The id stays the same if a connection switches to another camera, and the "
            "window can then mix both. Start a new session to switch cameras."
        )
    )
    choice: str = MessageField(description="The answer label with the highest probability.")
    probability: float = MessageField(description="Model probability for the selected answer.")
    probabilities: dict[str, float] = MessageField(description="Model probability for every answer label.")
    frames: int = MessageField(description="Number of frames in the window the model saw.")
    duration_seconds: float = MessageField(
        description="Seconds from the window's first frame to its last. Shorter while the window fills."
    )
    max_gap_seconds: float = MessageField(
        description="Longest time between two frames in the window. An action shorter than this can be missed."
    )
    clock: Literal["capture", "approximate"] = MessageField(
        description=(
            "Where the window's times come from. `capture`: the sender's timestamps. `approximate`: the "
            "frames carried none, so each has the time the model read it, which includes delivery delay."
        )
    )
    window_start_us: int | None = MessageField(
        default=None, description="Capture timestamp of the window's first frame. Null on an approximate clock."
    )
    window_end_us: int | None = MessageField(
        default=None, description="Capture timestamp of the window's last frame. Null on an approximate clock."
    )
    inference_ms: float = MessageField(description="Wall time for one model step in milliseconds.")


class VideoEventResult(ModelMessage):
    """Say how likely the event is to be in the current window of camera video, and where."""

    revision: int = MessageField(description="Revision of the event this describes.")
    source_id: int = MessageField(
        description=(
            "Id of the connection that sent the window's frames. Compare it with your own `connection_id`. "
            "When another connection takes over, one more result from the last one can still arrive, with "
            "the last one's id. The id stays the same if a connection switches to another camera, and the "
            "window can then mix both. Start a new session to switch cameras."
        )
    )
    present_probability: float = MessageField(
        description=(
            "The model's estimate, from 0 to 1, that the event happens in the window. It isn't calibrated, "
            "so no value confirms a detection."
        )
    )
    start_seconds: float = MessageField(
        description=(
            "Start of the predicted interval, in seconds after the window's first frame. Given even when "
            "the event is unlikely."
        )
    )
    end_seconds: float = MessageField(
        description=(
            "End of the predicted interval, in seconds after the window's first frame. Never later than "
            "`duration_seconds`."
        )
    )
    predicted_iou: float = MessageField(
        description=(
            "The model's estimate, from 0 to 1, of the overlap between the predicted interval and the "
            "true one. It isn't the probability that the event happened."
        )
    )
    frames: int = MessageField(description="Number of frames in the window the model saw.")
    duration_seconds: float = MessageField(
        description="Seconds from the window's first frame to its last. Shorter while the window fills."
    )
    max_gap_seconds: float = MessageField(
        description="Longest time between two frames in the window. An action shorter than this can be missed."
    )
    clock: Literal["capture", "approximate"] = MessageField(
        description=(
            "Where the window's times come from. `capture`: the sender's timestamps. `approximate`: the "
            "frames carried none, so each has the time the model read it, which includes delivery delay."
        )
    )
    window_start_us: int | None = MessageField(
        default=None, description="Capture timestamp of the window's first frame. Null on an approximate clock."
    )
    window_end_us: int | None = MessageField(
        default=None, description="Capture timestamp of the window's last frame. Null on an approximate clock."
    )
    inference_ms: float = MessageField(description="Wall time for one model step in milliseconds.")


class ChecklistSet(ModelMessage):
    """Confirm the packing checklist and revision to the caller."""

    items: list[str] = MessageField(description="The accepted item names in checklist order.")
    revision: int = MessageField(description="Revision of the accepted checklist.")


class ChecklistResult(ModelMessage):
    """Report which custom checklist items are visible in the sampled frame."""

    items: list[str] = MessageField(description="The item names checked in this frame.")
    visible: list[str] = MessageField(description="The item names selected as visible.")
    unclear: bool = MessageField(description="Whether the view is too unclear to check the items.")
    revision: int = MessageField(description="Revision of the checklist used to classify this frame.")
    inference_ms: float = MessageField(description="Wall time for one model step in milliseconds.")
    capture_time_us: int | None = MessageField(
        default=None, description="Timestamp attached to the sampled camera frame, when available."
    )


class VisualDecision(ModelMessage):
    """Report the selected visual task's decision for a sampled camera frame."""

    task: VisualTask = MessageField(description="Task used to classify the frame.")
    choice: str = MessageField(
        description=(
            "Platformer: move, jump, or wait. Signal: go, caution, stop, or unclear. "
            "Soccer: open_play, goal_area, stopped, or unclear. "
            "Soccer events: pass, shot, save, shot_save, none, or unclear. "
            "Circuit: left, right, straight, brake, or boost. Arena: left, right, fire, or wait. "
            "Inspection: pass, reject, or review."
        ),
    )
    probability: float = MessageField(description="Model probability for the selected answer.")
    inference_ms: float = MessageField(description="Wall time for one model step in milliseconds.")
    capture_time_us: int | None = MessageField(
        default=None, description="Timestamp attached to the sampled camera frame, when available."
    )
    frame_turn: int | None = MessageField(
        default=None, description="The turn tag encoded in the canvas frame, when present."
    )
