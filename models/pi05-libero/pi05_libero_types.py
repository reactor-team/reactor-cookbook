"""Public fields, camera tracks and action messages for Pi0.5 LIBERO."""

from reactor_runtime import (
    InputField,
    InputState,
    MediaInput,
    MessageField,
    ModelMessage,
    Video,
)


class Pi05LiberoMedia(MediaInput):
    """One observation from each LIBERO camera, in policy orientation."""

    agentview: Video
    wrist: Video


class Pi05LiberoState(InputState):
    """Supply both fields with the camera frames in each policy step."""

    prompt: str = InputField(
        default="",
        max_length=500,
        moderate=True,
        description="Natural-language task instruction for this observation.",
    )
    proprioception: list[float] = InputField(
        default=None,
        min_length=8,
        max_length=8,
        description=(
            "Measured LIBERO state for this step: three end-effector position values, "
            "three axis-angle orientation values and two gripper joint positions."
        ),
    )


class ActionPrediction(ModelMessage):
    """The predicted LIBERO action chunk for the current observation."""

    action: list[list[float]] = MessageField(
        description=(
            "Ten action rows of seven values each: six LIBERO end-effector "
            "delta controls followed by the gripper command."
        ),
    )
