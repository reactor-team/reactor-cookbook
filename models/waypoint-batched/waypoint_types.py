"""What a Waypoint client sees: the settings it sends, the track, and the status message."""

from __future__ import annotations

import numpy as np
from reactor_runtime import InputField, InputState, MessageField, ModelMessage, Output, Video

# WASD shorthand to the Owl-Control VK keycodes the model reads
# (W=0x57, A=0x41, S=0x53, D=0x44).
ACTION_KEYS: dict[str, frozenset[int]] = {
    "idle": frozenset(),
    "forward": frozenset({0x57}),
    "back": frozenset({0x53}),
    "left": frozenset({0x41}),
    "right": frozenset({0x44}),
    "forward_left": frozenset({0x57, 0x41}),
    "forward_right": frozenset({0x57, 0x44}),
    "back_left": frozenset({0x53, 0x41}),
    "back_right": frozenset({0x53, 0x44}),
}


class WaypointOutput(Output):
    """The generated world, four frames per step."""

    main_video: Video


class WaypointState(InputState):
    """What a client can set. Each public field is a ``set_<field>`` command."""

    paused: bool = InputField(
        default=False, description="Hold generation. The stream freezes on the last frame."
    )
    action: str = InputField(
        default="idle",
        choices=list(ACTION_KEYS),
        description="Movement shorthand, applied on every step until changed.",
    )
    buttons: str = InputField(
        default="",
        max_length=128,
        description="Extra pressed keycodes as a comma-separated list, for example `32,16`.",
    )
    mouse_x: float = InputField(
        default=0.0,
        description="Horizontal mouse velocity, held until changed; 0 keeps the view still.",
    )
    mouse_y: float = InputField(
        default=0.0,
        description="Vertical mouse velocity, held until changed; 0 keeps the view still.",
    )
    scroll_wheel: int = InputField(
        default=0,
        ge=-1,
        le=1,
        description="Scroll direction, held until changed: -1 down, 0 none, 1 up.",
    )

    # Session scratch the client never sees: the seed frame, already decoded
    # and fitted; the id that tells one seed from the next; and the id of the
    # seed the model reported it holds, so the frame rides on a step input only
    # when the model has not applied it yet.
    _seed: np.ndarray | None = None
    _seed_id: int = 0
    _applied_seed_id: int | None = None

    def button_set(self) -> frozenset[int]:
        """Merge the action's keycodes with the extra buttons."""
        keys = set(ACTION_KEYS.get(self.action, frozenset()))
        for token in self.buttons.split(","):
            token = token.strip()
            if token.isdigit() and 0 <= int(token) <= 255:
                keys.add(int(token))
        return frozenset(keys)


class WaypointStatus(ModelMessage):
    """A snapshot of the session, sent on connect, after a change, and on a cadence."""

    has_image: bool = MessageField(description="Whether a seed frame has been accepted.")
    paused: bool = MessageField(description="Whether generation is held.")
    step_index: int = MessageField(
        description="The last completed step within the current world, or -1 before the first."
    )

    @classmethod
    def of(cls, state: WaypointState, step_index: int) -> WaypointStatus:
        """Build the snapshot from the live state and the model's step index."""
        return cls(has_image=state._seed is not None, paused=state.paused, step_index=step_index)
