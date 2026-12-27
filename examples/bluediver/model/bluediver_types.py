"""The client contract of BlueDiver: tracks, state, and messages.

Everything a client can see or set is declared here. The desktop comes in as
one video track and the microphone as one audio track; the instruction, the
desktop's context, and the echo of each executed chunk come in as state; each
chunk of actions, each transcribed utterance, and the task's status go out as
messages on the data channel. The model produces no media.
"""

from __future__ import annotations

from typing import Any

from reactor_runtime import (
    Audio,
    InputField,
    InputState,
    MediaInput,
    MessageField,
    ModelMessage,
    Video,
)

LISTENER_SAMPLE_RATE = 16_000


class Microphone(Audio):
    """The user's microphone, delivered at the rate utterances are transcribed at."""

    sample_rate = LISTENER_SAMPLE_RATE
    buffer_seconds = 30


class BlueDiverMedia(MediaInput):
    """What the client publishes: the screen, and the microphone while listening."""

    screen: Video
    mic: Microphone


class BlueDiverState(InputState):
    """The desktop's side of the loop, refreshed by the client as it acts."""

    listening: bool = InputField(
        default=True,
        description=(
            "Whether speech on the `mic` track is transcribed. While false the "
            "audio is discarded and no `transcript` is sent. Speech is also off "
            "in a deployment that has no speech-to-text key."
        ),
    )
    live_listening: bool = InputField(
        default=True,
        description=(
            "Whether speech is transcribed while it is spoken, so its words are "
            "known when the user stops and `stop` is heard as it is said. While "
            "false, each utterance is sent in one request once it has ended, "
            "which is slower and costs less. It has no effect in a deployment "
            "set up for one request per utterance."
        ),
    )
    live_final: bool = InputField(
        default=False,
        description=(
            "Act on the live listener's own final text. By default an utterance "
            "is also sent to the one-shot model, which hears better, and its "
            "words are the ones acted on; this skips that, for a slightly sooner "
            "start and one request fewer. It has no effect in a deployment set "
            "up that way already."
        ),
    )
    live_delay: str = InputField(
        default="",
        max_length=16,
        moderate=False,
        description=(
            "How long the live listener waits before it writes text: `minimal`, "
            "`low`, `medium`, `high` or `xhigh`. Less is sooner; more hears "
            "better. Empty, or anything else, is the deployment's own setting."
        ),
    )
    desktop_json: str = InputField(
        default="",
        max_length=2000,
        # Machine-written context, refreshed as the user changes windows.
        moderate=False,
        description=(
            'Optional context for the next step as JSON: `{"app": <frontmost '
            'application>, "window": <its title>}`. Both keys are optional.'
        ),
    )
    executed_json: str = InputField(
        default="",
        max_length=2000,
        # The client's echo of the chunk it ran, sent every step.
        moderate=False,
        description=(
            'JSON `{"step": <int>, "outcome": "ok" | "denied" | "interrupted" | '
            '"held" | "failed"}` echoing the `actions` chunk the client just handled. '
            "`step` must strictly increase; the next `actions` chunk is sent "
            "only once it does and a fresh `screen` frame has arrived. An "
            "optional integer `observation_time_us` gives the capture time of "
            "the first frame taken after the chunk ran, on the clock the "
            "client stamps its frames with: a fresh frame is then one captured "
            "at or after it. Without it, a fresh frame is one that arrives "
            "after the echo. `denied` reports a chunk the user refused, "
            "`interrupted` one the user cut short by taking the mouse or "
            "keyboard, and `held` one the client stopped or did not run because "
            "the user started to speak."
        ),
    )

    # Session scratch the client never sees. The task: its number (0 before
    # the first), its instruction, whether the pilot has taken that
    # instruction, and whether it is still running. The loop: the step number
    # of the last chunk sent (-1 before the first), the highest echoed step, an
    # advanced echo still waiting for a fresh frame, whether the pilot has said
    # the task is finished and is checking, what it is told about how the
    # last chunk went, and how many chunks in a row changed nothing.
    _task: int = 0
    _instruction: str = ""
    _instruction_taken: bool = False
    _active: bool = False
    _sent: int = -1
    _echoed: int = -1
    _pending_echo: int | None = None
    _checking: bool = False
    _feedback: str = ""
    _steer: str = ""
    _unchanged: int = 0


class Actions(ModelMessage):
    """One chunk of actions for the client to run in order, then echo with
    `executed_json`. Coordinates are integers from 0 to 1000 across the frame
    the client published, origin top-left.

    Each action is an object with a `kind` and that kind's fields:
    `click` (`x`, `y`, `label`: what is being clicked, optional `button` of
    `right`, optional `count` of 2), `drag` (`x`, `y`, `x2`, `y2`, `label`),
    `scroll` (`x`, `y`, `dx`, `dy` in wheel notches, positive `dy` up), `type`
    (`text`), `key` (`keys`, such as `cmd+shift+t`), `wait` (`ms`), and `done`
    (`text`: the task is finished)."""

    step: int = MessageField(default=0, description="Monotonic chunk counter for the session.")
    task: int = MessageField(default=0, description="The task this chunk belongs to.")
    actions: list[dict[str, Any]] = MessageField(default=None, description="The actions to run, in order.")
    note: str = MessageField(default="", description="A few words on what the chunk does, for the overlay.")
    thought: str = MessageField(
        default="",
        description=(
            "What the pilot reasoned before it chose these actions, on a step "
            "where it reasoned; empty on a step where it answered directly. "
            "For a log or an overlay. It is the pilot's own account, not an instruction."
        ),
    )
    confirm: bool = MessageField(
        default=False,
        description=(
            "The chunk looks hard to undo: it clicks something labelled send, "
            "delete, pay or the like. Ask the user before running it, and echo "
            "`denied` if they refuse."
        ),
    )


class Transcript(ModelMessage):
    """What the user said, as it was transcribed. A finished utterance is taken
    as an instruction, a steer, a stop, or the answer to a confirmation. With
    the live listener, `partial` messages come first, while the user speaks."""

    text: str = MessageField(default="", description="The utterance, or as much of it as has been said.")
    partial: bool = MessageField(
        default=False,
        description=(
            "The user is still speaking: `text` is what has been said so far, "
            "for showing, and nothing has been done about it. A message without "
            "it follows when the utterance ends."
        ),
    )


class Approval(ModelMessage):
    """The user said yes or no aloud while the `actions` chunk numbered `step`
    had not been echoed. It answers a client that is asking about that chunk,
    for `confirm` or for a rule of its own; a client that is not ignores it."""

    step: int = MessageField(default=0, description="The chunk the answer is for.")
    approved: bool = MessageField(default=False, description="Whether the user said to go ahead.")


class TaskStatus(ModelMessage):
    """Where the session's task stands. Sent when a task starts, finishes, or
    is stopped, and returned by `instruct` and `stop`."""

    task: int = MessageField(default=0, description="The task's number, 0 before the first.")
    state: str = MessageField(default="idle", description="`idle`, `acting`, or `done`.")
    detail: str = MessageField(default="", description="The instruction, or what the task finished with.")
