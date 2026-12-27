"""The pages count what is clicked, checked with a clicker that knows where the target is."""

import importlib.util
from pathlib import Path

import pytest

pytest.importorskip("playwright")
# By its path: every benchmark here has a run.py.
_spec = importlib.util.spec_from_file_location("browser_bench", Path(__file__).resolve().parents[1] / "run.py")
bench = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(bench)

from browser import BrowserComputer  # noqa: E402

PAGE = (bench.ROOT / "bench/browser/pages.html").as_uri()
CENTER = "(() => { const r = document.querySelector('.on, .target').getBoundingClientRect(); return [r.x + r.width / 2, r.y + r.height / 2]; })()"


@pytest.fixture
def opened():
    computers = []

    def open_page(query: str) -> BrowserComputer:
        try:
            computers.append(BrowserComputer(f"{PAGE}?{query}", headless=True, channel="chrome"))
        except Exception as error:  # noqa: BLE001 - no Chrome on this machine
            pytest.skip(f"no browser: {error}")
        return computers[-1]

    yield open_page
    for computer in computers:
        computer.close()


@pytest.mark.parametrize("query", ["page=aim&count=5", "page=grid&seconds=0.5"])
def test_hits_are_counted_until_the_end(opened, query):
    computer = opened(query)
    for _ in range(100):
        if computer.evaluate("window.result.ended"):
            break
        x, y = computer.evaluate(CENTER)
        computer.act({"kind": "click", "x": x / 1280 * 1000, "y": y / 736 * 1000})
    result = computer.evaluate("window.result")
    assert result["ended"] and result["misses"] == 0
    assert bench.summarize(result)["hits"] >= 5


def test_a_click_beside_the_target_is_a_miss(opened):
    computer = opened("page=aim&count=5")
    x, y = computer.evaluate(CENTER)
    computer.act({"kind": "click", "x": (x + (200 if x < 640 else -200)) / 1280 * 1000, "y": y / 736 * 1000})
    assert computer.evaluate("window.result.misses") == 1


def test_the_first_hit_is_left_out():
    hits = [{"shown": 0, "at": 900}, {"shown": 900, "at": 1100}, {"shown": 1100, "at": 1320}]
    assert bench.summarize({"hits": hits, "misses": 0})["mean_ms"] == 210
