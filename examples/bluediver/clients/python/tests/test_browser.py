"""Test the browser computer on a page of its own. Skipped where no browser is installed."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("playwright")
from browser import BrowserComputer  # noqa: E402

PAGE = """data:text/html,<style>*{margin:0} button,input{position:absolute;width:200px;height:60px}</style>
<button style="left:100px;top:100px" onclick="this.style.background='red';window.hits=(window.hits||0)+1"
 aria-label="Send">x</button><input id=t style="left:100px;top:300px"><input id=p type=password style="left:100px;top:500px">"""


@pytest.fixture
def page(tmp_path: Path) -> Any:
    # Playwright's own Chromium, or else an installed Chrome with an empty profile.
    for channel in (None, "chrome"):
        try:
            computer = BrowserComputer(PAGE.replace("\n", ""), headless=True, record=tmp_path, channel=channel)
        except Exception:
            continue
        yield computer
        computer.close()
        return
    pytest.skip("no browser is installed")


def _at(computer: BrowserComputer, x: int, y: int) -> dict[str, int]:
    return {"x": round(x / computer.width * 1000), "y": round(y / computer.height * 1000)}


def test_it_clicks_types_and_shows_the_result(page: BrowserComputer, tmp_path: Path) -> None:
    assert page.grab().shape == (736, 1280, 3)
    page.act({"kind": "click", **_at(page, 200, 130)})
    assert page.evaluate("window.hits") == 1
    # The picture taken after an action is of the page after it.
    assert page.grab()[110, 110].tolist()[1] < 60
    page.act({"kind": "click", **_at(page, 200, 330)})
    page.act({"kind": "type", "text": "hello wörld"})
    page.act({"kind": "key", "keys": "backspace"})
    assert page.evaluate("document.getElementById('t').value") == "hello wörl"
    assert (tmp_path / "frames.jsonl").read_text().count("\n") >= 2


def test_it_knows_real_names_and_leaves_passwords_alone(page: BrowserComputer) -> None:
    assert page.control_name(*_at(page, 200, 130).values()) == "Send"
    assert page.control_name(999, 999) is None
    page.act({"kind": "click", **_at(page, 200, 530)})
    with pytest.raises(PermissionError):
        page.act({"kind": "type", "text": "secret"})
    assert page.evaluate("document.getElementById('p').value") == ""


def test_an_action_that_changes_nothing_does_not_wait_long(page: BrowserComputer) -> None:
    began = time.monotonic()
    page.act({"kind": "move", "x": 900, "y": 900})
    assert time.monotonic() - began < 0.5
