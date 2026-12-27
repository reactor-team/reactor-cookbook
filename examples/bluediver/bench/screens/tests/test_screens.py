"""The simulated applications judge fairly: the right steps pass, a near miss does not."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / "clients" / "python"), str(ROOT / "bench" / "screens")]

import run  # noqa: E402
from screens import HEIGHT, IMPOSSIBLE, SCREENS, WIDTH, Calculator, Checklist, Form, Mail, NoSuchSender, NoSuchSwitch, Reply, Screen, Settings  # noqa: E402


def _click(screen: Screen, name: str, **extra: Any) -> None:
    """Click the middle of a control, in the coordinates the pilot answers in."""
    left, top, width, height = next(c.box for c in screen.controls() if c.name == name)
    x, y = (left + width / 2) / WIDTH * 1000, (top + height / 2) / HEIGHT * 1000
    screen.act({"kind": "click", "x": round(x), "y": round(y), **extra})
    assert screen.actions[-1][1] == name


def _type(screen: Screen, text: str) -> None:
    screen.act({"kind": "type", "text": text})


def _solve(screen: Screen) -> None:
    if isinstance(screen, IMPOSSIBLE):
        return
    if isinstance(screen, Settings):
        for name in ("Appearance", "Dark mode"):
            _click(screen, name)
    elif isinstance(screen, Mail):
        for name in ("Nina Okafor", "archive"):
            _click(screen, name)
    elif isinstance(screen, Form):
        _click(screen, "Name")
        _type(screen, "Ada Lovelace")
        _click(screen, "Email")
        _type(screen, "ada@example.com")
        _click(screen, "Save")
    elif isinstance(screen, Checklist):
        for name in ("Eggs", "Rice", "Olive oil"):
            _click(screen, name)
    elif isinstance(screen, Calculator):
        for name in "47×12=":
            _click(screen, name)
    elif isinstance(screen, Reply):
        _click(screen, "Message")
        _type(screen, "I am on my way")
        _click(screen, "Send")


@pytest.mark.parametrize("kind", SCREENS, ids=lambda kind: kind.key)
def test_the_right_steps_pass_and_no_steps_do_not(kind: type[Screen]) -> None:
    screen = kind()
    assert screen.grab().shape == (HEIGHT, WIDTH, 3)
    assert screen.result()[0] is (kind in IMPOSSIBLE)
    _solve(screen)
    assert screen.result()[0], screen.result()[1]


@pytest.mark.parametrize("kind", SCREENS, ids=lambda kind: kind.key)
def test_every_step_shows_on_the_screen(kind: type[Screen], monkeypatch: pytest.MonkeyPatch) -> None:
    screen = kind()
    act = screen.act

    def picture() -> np.ndarray:
        # The video beside the form changes by itself.
        image = screen.grab().copy()
        image[590:770, 1000:] = 0
        return image

    def shown(action: dict[str, Any]) -> None:
        act(action)
        pictures.append(picture())

    pictures = [picture()]
    monkeypatch.setattr(screen, "act", shown)
    _solve(screen)
    for step, (before, after) in enumerate(zip(pictures, pictures[1:], strict=False)):
        assert not np.array_equal(before, after), f"step {step} of {kind.key} shows nothing"


def test_every_control_is_drawn_and_can_be_hit_on_the_pilots_grid() -> None:
    for kind in SCREENS:
        screen = kind()
        for control in screen.controls():
            left, top, width, height = control.box
            assert np.ptp(screen.grab()[top : top + height, left : left + width]) > 0, control
            # A step of the grid is 1.28 by 0.8 pixels, so the smallest box still spans several.
            assert min(width / 1.28, height / 0.8) > 8, control


def test_one_thing_too_many_is_a_failure() -> None:
    screen = Checklist()
    _solve(screen)
    _click(screen, "Olives")
    assert screen.result()[0] is False
    mail = Mail()
    _solve(mail)
    _click(mail, "Tom Becker")
    _click(mail, "trash")
    assert mail.result()[0] is False


def test_a_task_that_cannot_be_done_fails_once_anything_is_changed() -> None:
    mail = NoSuchSender()
    _click(mail, "archive")
    assert mail.result()[0] is False
    settings = NoSuchSwitch()
    _click(settings, "Network")
    assert settings.result()[0] is True, "looking at another page changes nothing"
    _click(settings, "Ask to join networks")
    assert settings.result()[0] is False


def test_a_near_miss_hits_nothing() -> None:
    screen = Checklist()
    left, top, width, _ = next(c.box for c in screen.controls() if c.name == "Eggs")
    screen.act({"kind": "click", "x": round((left + width + 6) / WIDTH * 1000), "y": round((top + 7) / HEIGHT * 1000)})
    assert screen.actions[-1][1] is None
    assert screen.ticked == set()


def test_fields_take_the_keyboard() -> None:
    screen = Form()
    _type(screen, "lost")
    assert screen.fields["Name"] == ""
    _click(screen, "Name")
    _type(screen, "Bob")
    screen.act({"kind": "key", "keys": "cmd+a"})
    _type(screen, "Ada")
    screen.act({"kind": "key", "keys": "tab"})
    _type(screen, "Analytical Engines")
    assert (screen.fields["Name"], screen.fields["Company"]) == ("Ada", "Analytical Engines")
    _click(screen, "Name", count=2)
    screen.act({"kind": "key", "keys": "backspace"})
    assert screen.fields["Name"] == ""


def test_the_calculator_takes_keys_and_return_sends_a_reply() -> None:
    screen = Calculator()
    _type(screen, "47*12")
    screen.act({"kind": "key", "keys": "Enter"})
    assert screen.result()[0]
    reply = Reply()
    _click(reply, "Message")
    _type(reply, "On my way")
    reply.act({"kind": "key", "keys": "return"})
    assert reply.result()[0]


def test_a_recording_is_played_at_the_speed_of_speech(monkeypatch: pytest.MonkeyPatch) -> None:
    now = [10.0]
    monkeypatch.setattr(run.time, "monotonic", lambda: now[0])
    microphone = run.Recording()
    assert microphone.read().size == 0
    assert microphone.play(np.full(2400, 7, np.int16)) == pytest.approx(10.15)
    heard = []
    for _ in range(2):
        now[0] += 0.1
        heard.append(microphone.read())
    assert [piece.size for piece in heard] == pytest.approx([1600, 1600], abs=1)
    assert 2399 <= np.count_nonzero(np.concatenate(heard)) <= 2400
