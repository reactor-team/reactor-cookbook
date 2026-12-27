"""BlueDiver with FlashCUA, against a stand-in for its server that keeps the server's rules."""

from __future__ import annotations

import json
import re
import struct
import subprocess
import zlib
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml
from reactor_runtime.interface.model.contract import ModelContract

import bluediver_flashcua_model as model_module
from bluediver_assets import read_config
from bluediver_flashcua import BlueDiverFlashCUA
from bluediver_flashcua_engine import CTRL, FRAME, HEIGHT, LOG, SAY, TOKENS, WIDTH, Conversation, FlashCUAError
from bluediver_flashcua_model import Event, FlashCUAModel, UnsupportedError, read_event, to_actions
from bluediver_model import BlueDiverInput, PilotReplyError

REPOSITORY = Path(__file__).resolve().parents[2]
SCREEN = np.full((720, 1280, 3), 40, np.uint8)
ENDS = re.compile(r"[«>](done|fail|answer)!")


class FakeServer:
    """The server's end of a link.

    It answers an unused screenshot when it is awake and the last program was
    carried out, rests after done and stop, and objects to words that arrive
    with no screenshot to go with them.
    """

    def __init__(self, *answers: Any) -> None:
        self.answers = list(answers)  # text, (thought, text), or a list of growing texts
        self.inbox: list[tuple[int, bytes]] = []
        self.awake = False
        self.fresh: int | None = None
        self.number = 0
        self.acted = 0
        self.frames: list[np.ndarray] = []
        self.said: list[str] = []
        self.controls: list[dict[str, Any]] = []
        self.growing: list[str] = []
        self.thought = ""
        self.frame = -1
        self.dead = False
        self.closed = False

    def send(self, kind: int, data: bytes) -> None:
        if self.dead:
            raise ConnectionError("closed")
        if kind == CTRL:
            message = json.loads(data)
            self.controls.append(message)
            if "ping" in message:
                self._log(pong=message["ping"])
            if message.get("stop"):
                self.awake, self.growing = False, []
        elif kind == FRAME:
            number, _, base, width, height, acted, _, _ = struct.unpack_from("<IdIHHIHH", data)
            assert base == 0xFFFFFFFF and data[28:32] == b"KEY1"
            pixels = np.frombuffer(zlib.decompress(data[32:]), np.uint8).reshape(height, width, 3)
            self.frames.append(pixels)
            self.fresh, self.acted = number, acted
            self._log(seen=[number, 0, 0])
        elif kind == SAY:
            assert self.fresh is not None, "words arrived without a screenshot"
            self.said.append(data[8:].decode())
            self.awake = True
        self._think()

    def _think(self) -> None:
        if not self.awake or self.fresh is None or self.acted < self.number or not self.answers:
            return
        answer = self.answers.pop(0)
        self.number += 1
        self.frame, self.fresh = self.fresh, None
        self.thought, texts = answer if isinstance(answer, tuple) else ("", answer)
        self.growing = [texts] if isinstance(texts, str) else list(texts)

    def recv(self, ms: float) -> tuple[int, bytes] | None:
        if self.dead:
            raise ConnectionError("closed")
        if self.inbox:
            return self.inbox.pop(0)
        if not self.growing:
            return None
        text = self.growing.pop(0)
        final = not self.growing
        if final:
            self._log(turn={"n": self.number, "text": text, "thought": f"<think>{self.thought}</think>"})
            self.awake = self.awake and not ENDS.search(text)
        body = text.encode()
        return TOKENS, bytes([1]) + struct.pack("<IIBH", self.number, self.frame, final, len(body)) + body

    def _log(self, **message: Any) -> None:
        self.inbox.append((LOG, json.dumps(message).encode()))

    def close(self) -> None:
        self.closed = True


class _Server:
    """FlashCUAServer by shape: hands out one fake server per conversation."""

    def __init__(self, *links: FakeServer) -> None:
        self.links = list(links)

    def check(self) -> None:
        pass

    def open(self) -> Conversation:
        return Conversation(self.links.pop(0))


def _model(*links: FakeServer) -> FlashCUAModel:
    model = FlashCUAModel()
    model._server = _Server(*links)  # type: ignore[assignment]
    return model


def _look(**fields: Any) -> BlueDiverInput:
    return BlueDiverInput(**{"frame": SCREEN, "task": 1, "instruction": "Open the notes", **fields})


def _pings(link: FakeServer) -> list[dict[str, Any]]:
    return [message for message in link.controls if "ping" not in message]


# -- programs ------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "event"),
    [
        ("«click!511,413»", Event("click", ("511", "413"))),
        ('I type. «type!"a, (b) > \\"c\\"\\n"»', Event("type", ('a, (b) > "c"\n',))),
        ("«key!cmd,space»", Event("key", ("cmd", "space"))),
        ('«key!"+"»', Event("key", ("+",))),
        ("«click!5,6(shift)»", Event("click", ("5", "6"), ("shift",))),
        ('«done!"All set."»', Event("done", ("All set.",))),
        ("«done!»", Event("done", ("",))),
        ("«noop!»", Event("noop")),
        ("No program.", None),
    ],
)
def test_reads_a_whole_program(text: str, event: Event | None) -> None:
    assert read_event(text, True) == event


def test_reads_text_while_it_grows_and_nothing_else() -> None:
    assert read_event("«click!51", False) is None
    assert read_event("«click!51,41>", False) == Event("click", ("51", "41"))
    assert read_event('«done!"Fini', False) is None
    whole = 'He said \\"hi\\" \\u00e9 \\ud83d\\ude00 end'
    previous = ""
    for end in range(len(whole) + 1):
        event = read_event(f'«type!"{whole[:end]}', False)
        assert event is not None
        # What was typed can only be added to.
        assert event.arguments[0].startswith(previous)
        previous = event.arguments[0]
    assert previous == 'He said "hi" é 😀 end'


@pytest.mark.parametrize(
    ("event", "action"),
    [
        (Event("click", ("640", "368")), {"kind": "click", "x": 500, "y": 501, "label": ""}),
        (Event("right", ("0", "0")), {"kind": "click", "x": 0, "y": 1, "label": "", "button": "right"}),
        (Event("double", ("1279", "735")), {"kind": "click", "x": 1000, "y": 999, "label": "", "count": 2}),
        (Event("click"), {"kind": "click", "x": 10, "y": 20, "label": ""}),
        (Event("move", ("640", "368")), {"kind": "move", "x": 500, "y": 501}),
        (Event("scroll", ("-5",)), {"kind": "scroll", "x": 10, "y": 20, "dx": 0, "dy": -5}),
        (Event("key", ("Command", "Shift", "T")), {"kind": "key", "keys": "cmd+shift+t"}),
        (Event("key", ("enter",)), {"kind": "key", "keys": "return"}),
        (Event("key", ("cmd", "+")), {"kind": "key", "keys": "cmd+plus"}),
        (Event("fail", ("No such file",)), {"kind": "done", "text": "Could not finish: No such file"}),
    ],
)
def test_translates_events(event: Event, action: dict[str, Any]) -> None:
    actions, _ = to_actions(event, (10, 20))
    assert actions == (action,)


@pytest.mark.parametrize(
    "event",
    [
        Event("click", ("5", "6"), ("shift",)),
        Event("mousedown", ("5", "6")),
        Event("middle", ("5", "6")),
        Event("click", ("1280", "6")),
        Event("click", ("nan", "6")),
        Event("drag", ("5", "6")),
        Event("key", ("a", "b")),
        Event("key", ("hyper", "b")),
    ],
)
def test_refuses_what_a_client_cannot_do(event: Event) -> None:
    with pytest.raises(UnsupportedError):
        to_actions(event, (10, 20))


# -- the conversation ----------------------------------------------------------


def test_a_task_from_its_first_screen_to_its_end() -> None:
    link = FakeServer(("Notes is in the dock.", "«click!640,368»"), "«noop!»", '«done!"Notes is open."»')
    model = _model(link)

    first = model.generate(_look())
    assert link.said == ["Open the notes"]
    assert link.frames[0].shape == (HEIGHT, WIDTH, 3)
    assert first.actions == ({"kind": "click", "x": 500, "y": 501, "label": "Notes is in the dock."},)
    assert first.thought == "Notes is in the dock." and not first.confirm

    waiting = model.generate(_look(age_s=0.05))
    assert waiting.actions == ()
    done = next(message for message in link.controls if "did" in message)
    assert done["did"] == 1 and done["got"] - done["done"] == pytest.approx(50)

    last = model.generate(_look(age_s=0.4))
    assert last.actions == ({"kind": "done", "text": "Notes is open."},)

    # A second task continues the same conversation, and wakes it with a screenshot.
    link.answers = ["«key!cmd,n»"]
    again = model.generate(_look(task=2, instruction="Start a note"))
    assert again.actions == ({"kind": "key", "keys": "cmd+n"},)
    assert link.said == ["Open the notes", "Start a note"]


def test_words_during_a_task_replace_what_it_was_about_to_do() -> None:
    link = FakeServer("«click!1,1»", "«click!2,2»")
    model = _model(link)
    model.generate(_look())
    model.generate(_look(steer="No, the other one", age_s=0.1))
    assert link.said == ["Open the notes", "No, the other one"]
    assert {"stop": True} in link.controls


def test_the_pilot_is_told_why_nothing_happened() -> None:
    link = FakeServer("«click!1,1»", "«middle!5,5»", "«click!2,2»")
    model = _model(link)
    model.generate(_look())
    assert model.generate(_look(feedback="The user did not allow it.", age_s=0.1)).actions == ()
    model.generate(_look(age_s=0.2))
    errors = [message for message in link.controls if "error" in message]
    assert errors[0] == {"error": "The user did not allow it.", "act": 1}
    assert errors[1]["act"] == 2 and "middle is not available" in errors[1]["error"]


def test_a_click_the_pilot_calls_final_needs_approval() -> None:
    link = FakeServer(("Click Send to send the email.", "«click!1,1»"), ("Click the search box.", "«click!1,1»"))
    model = _model(link)
    assert model.generate(_look()).confirm
    assert not model.generate(_look(age_s=0.1)).confirm


# -- long text -----------------------------------------------------------------


@pytest.fixture
def at_once(monkeypatch: pytest.MonkeyPatch) -> None:
    """Pass text on as soon as there is any."""
    monkeypatch.setattr(model_module, "STREAM_AFTER_S", 0.0)


def _story(*pieces: str) -> list[str]:
    texts, text = [], '«type!"'
    for piece in pieces:
        text += piece
        texts.append(text)
    return [*texts, text + '"»']


def test_long_text_is_passed_on_as_it_is_written(at_once: None) -> None:
    link = FakeServer(_story("Once ", "upon ", "a time"), "«done!»")
    model = _model(link)
    typed = []
    for _ in range(4):
        result = model.generate(_look(age_s=0.0))
        typed += [action["text"] for action in result.actions]
    assert typed == ["Once ", "upon ", "a time"]
    # One screenshot started it all, and the next is only asked for at its end.
    assert len(link.frames) == 1
    assert model.generate(_look(age_s=0.1)).actions[0]["kind"] == "done"
    assert [message["did"] for message in link.controls if "did" in message] == [1]


@pytest.mark.parametrize("fields", [{"feedback": "The user did not allow it."}, {"steer": "Stop typing, close it"}])
def test_text_that_was_cut_short_is_not_typed_further(at_once: None, fields: dict[str, str]) -> None:
    link = FakeServer(_story("rm ", "-rf ", "/"), "«key!escape»")
    model = _model(link)
    model.generate(_look())
    result = model.generate(_look(age_s=0.1, **fields))
    assert {"stop": True} in link.controls
    assert result.actions == ({"kind": "key", "keys": "escape"},)
    assert len(link.said) == 2


def test_a_new_task_during_long_text_drops_the_rest(at_once: None) -> None:
    link = FakeServer(_story("Once ", "upon "), "«click!1,1»")
    model = _model(link)
    model.generate(_look())
    result = model.generate(_look(task=2, instruction="Open the calendar"))
    assert result.actions[0]["kind"] == "click"
    assert link.said[-1] == "Open the calendar"


# -- failures ------------------------------------------------------------------


def test_a_lost_connection_is_replaced_and_keeps_the_task() -> None:
    first, second = FakeServer("«click!1,1»"), FakeServer("«click!2,2»")
    model = _model(first, second)
    model.generate(_look())
    first.dead = True
    with pytest.raises(PilotReplyError):
        model.generate(_look(age_s=0.1))
    model.generate(_look(age_s=0.3))
    assert second.said == ["Open the notes"]


def test_no_answer_ends_the_conversation(monkeypatch: pytest.MonkeyPatch) -> None:
    import bluediver_flashcua_engine as engine

    monkeypatch.setattr(engine, "ANSWER_TIMEOUT_S", 0.05)
    conversation = Conversation(FakeServer())
    conversation.show(np.zeros((HEIGHT, WIDTH, 3), np.uint8), say="Go")
    with pytest.raises(FlashCUAError, match="no answer"):
        conversation.answer()


def test_a_session_leaves_nothing_behind() -> None:
    first, second = FakeServer("«click!1,1»"), FakeServer("«click!2,2»")
    model = _model(first, second)
    model.begin()
    model.generate(_look())
    model.reset()
    assert first.closed
    model.begin()
    model.generate(_look(instruction="Something else"))
    assert second.said == ["Something else"]


# -- the application and the workspace -----------------------------------------


def _wire(schema: Any) -> dict[str, Any]:
    fields = {name: value for name, value in vars(schema).items() if name not in ("description", "docs")}
    return {name: {k: repr(v) for k, v in value.items()} if isinstance(value, dict) else repr(value) for name, value in fields.items()}


def test_the_application_keeps_bluedivers_contract() -> None:
    from bluediver import BlueDiver

    assert BlueDiverFlashCUA.self_paced and BlueDiverFlashCUA.model_half is FlashCUAModel
    theirs, ours = (ModelContract.of(app).render_schema(name="bluediver") for app in (BlueDiver, BlueDiverFlashCUA))
    # The description is the class's own. What a client can send and receive is the same.
    assert _wire(ours) == _wire(theirs)


def test_the_workspace_names_one_checkpoint() -> None:
    folder = REPOSITORY / "model/flashcua"
    manifest = yaml.safe_load((folder / "reactor.yaml").read_text())
    assert manifest["runtime"]["weights_path"] == read_config(folder / "bluediver.yaml").pilot.reference


def test_the_staged_workspace_is_complete() -> None:
    script = REPOSITORY / "scripts/stage-flashcua.sh"
    stage = Path(subprocess.run([script, "someone/bluediver-fast"], check=True, capture_output=True, text=True).stdout.strip())
    assert yaml.safe_load((stage / "reactor.yaml").read_text())["model"]["name"] == "someone/bluediver-fast"
    names = {path.name for path in stage.iterdir()}
    assert {"Dockerfile", "bluediver.yaml", "fastapi.override", "processor.sha256", "bluediver_flashcua.py"} <= names
    assert "pyproject.toml" not in names
    assert subprocess.run([script, "Not A Name"], capture_output=True).returncode == 2
