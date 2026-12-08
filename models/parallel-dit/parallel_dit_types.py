"""What a Parallel DiT client sees: its settings, its track, and the step-time message."""

from __future__ import annotations

from reactor_runtime import InputField, InputState, MessageField, ModelMessage, Output, Video


class DiTOutput(Output):
    """Four generated frames per step."""

    main_video: Video


class DiTState(InputState):
    """What a client can set. Each public field is a ``set_<field>`` command."""

    prompt: str = InputField(
        default="a quiet street at dusk",
        max_length=500,
        moderate=True,
        description="What to generate. Each prompt picks its own scene.",
    )
    guidance: float = InputField(
        default=4.0,
        ge=1.0,
        le=12.0,
        description="Classifier-free guidance scale.",
    )

    _step: int = 0  # the step count of this session, which seeds each step's noise


class StepTiming(ModelMessage):
    """How long the last steps took, sent every 24 steps."""

    strategy: str = MessageField(description="How the step splits across GPUs.")
    gpus: int = MessageField(description="The number of GPUs that run each step.")
    mean_ms: float = MessageField(description="The mean step time over the last 24 steps, in ms.")
