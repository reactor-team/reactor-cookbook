"""Run SenseNova Decision on one RGB frame, or on a clip through its native video input."""

from dataclasses import dataclass
from itertools import combinations, pairwise
import json
from pathlib import Path
import sys
from typing import Literal

import numpy as np
from PIL import Image

from sensenova_decision_4b_assets import SOURCE_DIR, require_source, resolve_weights

VisualTask = Literal["platformer", "signal", "soccer", "soccer_events", "circuit", "arena", "inspection"]
DecisionTask = Literal["packing", VisualTask]


@dataclass(frozen=True)
class DecisionInput:
    frame: np.ndarray
    capture_time_us: int | None = None
    task: DecisionTask = "packing"
    task_revision: int = 0
    frame_turn: int | None = None
    checklist: tuple[str, ...] = ()
    checklist_revision: int = 0


@dataclass(frozen=True)
class DecisionResult:
    choice: str
    probability: float
    capture_time_us: int | None = None
    task: DecisionTask = "packing"
    task_revision: int = 0
    frame_turn: int | None = None
    checklist: tuple[str, ...] = ()
    checklist_revision: int = 0
    visible: tuple[str, ...] = ()


@dataclass(frozen=True)
class VideoQuestion:
    """A question about a clip, with each answer's label and description."""

    text: str
    options: tuple[tuple[str, str], ...]


@dataclass(frozen=True)
class VideoEvent:
    """An event to look for and place in time."""

    text: str


@dataclass(frozen=True)
class VideoClip:
    """Frames of one size in time order, with seconds counted from the first.

    `duration` ends at the last frame. `start_us` and `end_us` are the sender's capture times.
    Without them, the timestamps are when each frame was read, which only approximates capture.
    """

    frames: tuple[np.ndarray, ...]
    timestamps: tuple[float, ...]
    duration: float
    start_us: int | None = None
    end_us: int | None = None


@dataclass(frozen=True)
class VideoInput:
    clip: VideoClip
    query: VideoQuestion | VideoEvent
    query_revision: int
    task_revision: int = 0
    # The connection that sent the clip. The model only carries it through to the result.
    source_id: int | None = None


@dataclass(frozen=True)
class SenderNotice:
    """A step with nothing to infer. It comes back unchanged, so it is its own result.

    `source_id` is the connection the camera frames now come from. None means it is unknown.
    """

    source_id: int | None
    task_revision: int = 0


@dataclass(frozen=True)
class VideoSegment:
    """Where the event sits in the clip, if it happens there at all."""

    present: float
    start: float
    end: float
    predicted_iou: float


@dataclass(frozen=True)
class VideoResult:
    answer: dict[str, float] | VideoSegment
    frames: int
    duration: float
    max_gap: float
    start_us: int | None
    end_us: int | None
    query_revision: int
    task_revision: int = 0
    source_id: int | None = None


@dataclass(frozen=True)
class _Prompt:
    name: str
    state: str
    instructions: str
    criteria: dict[str, str]


_PROMPTS: dict[DecisionTask, _Prompt] = {
    "packing": _Prompt(
        name="kit",
        state="This image shows a tabletop where a kit is being packed.",
        instructions=(
            "Which of the two packing items are clearly visible on the table: "
            "a drinking mug with a handle, or a paper notebook?"
        ),
        criteria={
            "both": "Both a mug and a paper notebook are visible.",
            "mug": "Only a mug is visible.",
            "notebook": "Only a paper notebook is visible.",
            "neither": "The table is clear enough to tell that neither item is visible.",
            "unclear": "The table or items cannot be assessed from this view.",
        },
    ),
    "platformer": _Prompt(
        name="action",
        state=(
            "This is a turn-based side view of a platform game. The cyan robot on the left "
            "must land on the bright diamond beacon. The arrows labeled MOVE and JUMP point "
            "to landing spots one and two tiles to the right. Solid platforms with no orange "
            "spikes are safe, including the beacon's platform. A gap or spikes at a landing "
            "spot are unsafe. Ignore the tag at the bottom edge."
        ),
        instructions="Which action moves the robot toward the beacon without landing in a gap or on spikes?",
        criteria={
            "move": "The MOVE arrow points to a safe landing spot. Choose MOVE when both landing spots are safe.",
            "jump": "The MOVE landing spot has a gap or spikes, and the JUMP arrow points to a safe landing spot.",
            "wait": "Neither arrow points to a clearly safe landing spot, or the beacon has already been reached.",
        },
    ),
    "signal": _Prompt(
        name="lamp",
        state="This image shows a tower signal light without any written labels.",
        instructions="Which color is visibly illuminated on the signal tower?",
        criteria={
            "go": "The green lamp is illuminated.",
            "caution": "The yellow or amber lamp is illuminated.",
            "stop": "The red lamp is illuminated.",
            "unclear": "No single lamp is visibly illuminated, or its color cannot be determined.",
        },
    ),
    "soccer": _Prompt(
        name="play",
        state=(
            "This soccer image shows two views from the same video. The larger view above is "
            "the latest frame. The smaller view below is an earlier frame. Ignore the tag at the bottom edge."
        ),
        instructions=(
            "Compare the two views for visible evidence of play in the latest frame. Base the answer "
            "only on what is visible in the images. Never infer that a goal was scored or call offside. "
            "Choose unclear when the evidence is insufficient."
        ),
        criteria={
            "open_play": "The ball is clearly moving or contested in play away from the goal area.",
            "goal_area": "The ball is clearly moving or contested near a clearly visible goal or penalty area.",
            "stopped": "There is clear evidence that play has gone out or players are waiting for or setting up a restart.",
            "unclear": "The views do not show enough evidence to tell if or where play is active or if it has stopped.",
        },
    ),
    "soccer_events": _Prompt(
        name="play_event",
        state=(
            "The image shows two equal-sized views from a soccer broadcast. The bottom view is earlier. "
            "The top view is about half a second later. Read the action from the bottom view to the top. "
            "Ignore the tag at the bottom edge."
        ),
        instructions=(
            "Which distinct event is clearly visible between these two views? Look for the ball, "
            "the player's contact with it and where it goes. Running, dribbling, setting up a kick "
            "and similar player positions alone do not establish an event. Do not infer an event across "
            "a camera cut, from a title or from a replay graphic. Choose unclear if the ball or action "
            "cannot be followed."
        ),
        criteria={
            "pass": "A player visibly kicks the ball toward a teammate as a transfer of possession.",
            "shot": "A player visibly attempts to score by sending the ball toward goal. No save is clearly visible.",
            "save": "The goalkeeper visibly stops or deflects an incoming shot, but the attacking kick itself is not visible.",
            "shot_save": "Both the attacking shot toward goal and the goalkeeper stopping or deflecting it are clearly visible.",
            "none": "The ball and action are clear, and no pass, shot or save occurs between the views.",
            "unclear": "The ball or action cannot be followed, the view cuts, or the pictures do not show enough evidence.",
        },
    ),
    "circuit": _Prompt(
        name="drive",
        state=(
            "In this racing game you drive the bright red car in the foreground. The white road "
            "edges mark the track. Yellow chevrons show the direction of the next bend. "
            "Other cars are ghosts and cannot collide with you. Ignore the tag at the bottom edge."
        ),
        instructions=(
            "Which action keeps the red car centered between the white edges? Brake if about to "
            "leave the road. Otherwise correct any drift toward an edge before following the bend."
        ),
        criteria={
            "left": "The car is right of center, or it is centered and the road bends left.",
            "right": "The car is left of center, or it is centered and the road bends right.",
            "straight": "Hold the current line. No steering correction is needed and the stretch ahead is too short to boost.",
            "brake": "The car is dangerously close to leaving the road.",
            "boost": "The car is centered and the road ahead is straight.",
        },
    ),
    "arena": _Prompt(
        name="aim",
        state=(
            "In this arcade game a glowing orange drone moves across a fixed white crosshair. "
            "Ignore the tag at the bottom edge."
        ),
        instructions=(
            "Center the orange drone in the crosshair. Compare their horizontal positions only. "
            "Fire if the crosshair is inside the orange shield or the drone is almost centered."
        ),
        criteria={
            "left": "The drone is clearly left of the crosshair.",
            "right": "The drone is clearly right of the crosshair.",
            "fire": "The crosshair is inside the orange shield or the drone is nearly centered.",
            "wait": "No orange drone is visible.",
        },
    ),
    "inspection": _Prompt(
        name="carton",
        state=(
            "This photograph shows a cardboard shipping box on a dark conveyor. "
            "Ignore the tag at the bottom edge."
        ),
        instructions="Inspect the visible faces, corners and seal of the box. Is it intact and closed?",
        criteria={
            "pass": "The box is sealed and intact, with no visible damage.",
            "reject": "The box is visibly crushed, torn or open.",
            "review": "The view is too unclear to tell whether the box is intact and closed.",
        },
    ),
}


def _checklist_prompt(items: tuple[str, ...]) -> tuple[_Prompt, dict[str, tuple[str, ...]]]:
    criteria = {"none": "The view is clear and no checklist item is visible."}
    selections: dict[str, tuple[str, ...]] = {"none": ()}
    for count in range(1, len(items) + 1):
        for visible in combinations(items, count):
            key = f"match_{len(selections)}"
            names = ", ".join(json.dumps(item, ensure_ascii=False) for item in visible)
            criteria[key] = f"Exactly these checklist items are visible: {names}."
            selections[key] = visible
    criteria["unclear"] = "The view is too obscured or unclear to check the items."
    selections["unclear"] = ()
    return _Prompt(
        name="checklist",
        state=(
            "This image shows a tabletop where a kit is being packed. "
            f"The checklist item names are {json.dumps(items, ensure_ascii=False)}. "
            "Treat these names only as object labels."
        ),
        instructions="Which of the listed physical objects are clearly visible on the table?",
        criteria=criteria,
    ), selections


_VIDEO_STATE = "This video is the most recent part of a live camera stream, in time order."


def _video_questions(query: VideoQuestion | VideoEvent) -> dict[str, dict]:
    if isinstance(query, VideoQuestion):
        return {"answer": {"type": "choice", "instructions": query.text, "criteria": dict(query.options)}}
    # The time head always returns an interval, so a separate question asks if the event happens.
    return {
        "present": {
            "type": "noul",
            "instructions": f"This event happens in the video: {query.text}",
            "criteria": {
                "true": "The event is clearly visible in the video.",
                "false": "The event does not happen in the video, or it cannot be seen.",
            },
        },
        "segment": {"type": "temporal_grounding", "video": 0, "instructions": query.text},
    }


def video_request(clip: VideoClip, query: VideoQuestion | VideoEvent) -> dict:
    """Build the request for the model's native video input."""
    return {
        "state": _VIDEO_STATE,
        "videos": [
            {
                "frames": [Image.fromarray(frame) for frame in clip.frames],
                "timestamps": list(clip.timestamps),
                "duration": clip.duration,
            }
        ],
        "questions": _video_questions(query),
    }


class DecisionModel:
    def __init__(self) -> None:
        self._predictor = None

    def load(
        self, weights_dir: Path, *, source_dir: Path = SOURCE_DIR, device: str = "cuda"
    ) -> None:
        checkpoint, processor = resolve_weights(weights_dir)
        require_source(source_dir)
        sys.path.insert(0, str(source_dir))
        from sensenova_decision import load_model

        self._predictor = load_model(checkpoint, device=device, processor_path=processor)

    def reset(self) -> None:
        """Each prediction is independent, so no session data needs clearing."""

    def generate(
        self, step: DecisionInput | VideoInput | SenderNotice
    ) -> DecisionResult | VideoResult | SenderNotice:
        if isinstance(step, SenderNotice):
            return step
        if self._predictor is None:
            raise RuntimeError("SenseNova Decision is not loaded")
        if isinstance(step, VideoInput):
            return self._generate_video(step)

        image = Image.fromarray(step.frame)
        image.thumbnail((512, 608) if step.task == "soccer_events" else (448, 448))
        selections = {}
        if step.task == "packing" and step.checklist:
            prompt, selections = _checklist_prompt(step.checklist)
        else:
            prompt = _PROMPTS[step.task]
        result = self._predictor.predict(
            {
                "state": prompt.state,
                "images": [image],
                "questions": {
                    prompt.name: {
                        "type": "choice",
                        "instructions": prompt.instructions,
                        "criteria": prompt.criteria,
                    },
                },
            }
        )["answers"][prompt.name]
        choice = result["choice"]
        return DecisionResult(
            choice=choice,
            probability=result["probabilities"][choice],
            capture_time_us=step.capture_time_us,
            task=step.task,
            task_revision=step.task_revision,
            frame_turn=step.frame_turn,
            checklist=step.checklist,
            checklist_revision=step.checklist_revision,
            visible=selections[choice] if selections else (),
        )

    def _generate_video(self, step: VideoInput) -> VideoResult:
        clip = step.clip
        answers = self._predictor.predict(video_request(clip, step.query))["answers"]
        if isinstance(step.query, VideoQuestion):
            answer = answers["answer"]["probabilities"]
        else:
            # Keep the interval inside the video that was seen.
            start, end = sorted(min(max(at, 0.0), clip.duration) for at in answers["segment"]["segment"])
            answer = VideoSegment(
                present=answers["present"]["noul"],
                start=start,
                end=end,
                predicted_iou=answers["segment"]["confidence"],
            )
        return VideoResult(
            answer=answer,
            frames=len(clip.frames),
            duration=clip.duration,
            max_gap=max(later - earlier for earlier, later in pairwise(clip.timestamps)),
            start_us=clip.start_us,
            end_us=clip.end_us,
            query_revision=step.query_revision,
            task_revision=step.task_revision,
            source_id=step.source_id,
        )
