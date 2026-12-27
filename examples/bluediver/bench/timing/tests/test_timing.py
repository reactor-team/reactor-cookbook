"""The timing run measures what it says: a notice's time starts when it shows, and every ask has its control."""

from __future__ import annotations

import importlib.util
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / "clients" / "python"), str(ROOT / "bench" / "screens")]

from screens import HEIGHT, WIDTH  # noqa: E402

# Loaded by its path: the simulated-apps run is also a module called `run`.
_spec = importlib.util.spec_from_file_location("timing_run", ROOT / "bench" / "timing" / "run.py")
assert _spec is not None and _spec.loader is not None
timing = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(timing)


def _click(screen: timing.Notices, name: str) -> None:
    left, top, width, height = next(c.box for c in screen.controls() if c.name == name)
    screen.act({"kind": "click", "x": round((left + width / 2) / WIDTH * 1000), "y": round((top + height / 2) / HEIGHT * 1000)})
    assert screen.actions[-1][1] == name


def test_every_ask_names_a_control_on_its_screen() -> None:
    for kind, instruction, wanted in timing.ASKS:
        assert wanted in [control.name for control in kind().controls()], instruction


def test_a_notice_is_timed_from_the_frame_that_shows_it_to_the_click_on_its_button() -> None:
    screen = timing.Notices((0.05, 0.05))
    before = screen.grab().copy()
    assert screen.place is None and "Dismiss" not in [c.name for c in screen.controls()]
    time.sleep(0.06)
    shown = screen.grab()
    assert screen.place is not None and (before != shown).any()
    first = screen.place
    time.sleep(0.03)
    _click(screen, "Dismiss")
    ((appeared, clicked),) = screen.reactions
    assert 0.03 <= clicked - appeared < 0.2
    # It goes at once, and the next comes after the pause, somewhere else.
    assert screen.place is None
    screen.grab()
    assert screen.place is None
    time.sleep(0.06)
    screen.grab()
    assert screen.place not in (None, first)


def test_a_click_on_the_notice_itself_does_not_reach_the_inbox_under_it() -> None:
    screen = timing.Notices()
    screen.grab()
    opened = screen.open
    _click(screen, "notice")
    assert screen.open == opened and not screen.reactions


def test_the_summary_gives_the_middle_and_the_ends() -> None:
    assert timing.summary([300, 100, 200]) == "median 200 ms, p90 300 ms, range 100 to 300 ms"


@pytest.mark.parametrize("pause", [(0.0, 0.0), (1.0, 3.0)])
def test_notices_are_drawn_over_the_inbox(pause: tuple[float, float]) -> None:
    screen = timing.Notices((0.0, 0.0))
    frame = screen.grab()
    left, top = screen.place or (0, 0)
    assert frame.shape == (HEIGHT, WIDTH, 3)
    assert (frame[top + 5 : top + 30, left + 5 : left + 200] > 200).mean() > 0.8, "the notice is paper, not the rows under it"
