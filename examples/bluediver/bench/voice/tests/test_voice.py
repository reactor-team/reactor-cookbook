"""The voice run speaks what it says it speaks, and every spoken ask has its control."""

from __future__ import annotations

import importlib.util
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / "clients" / "python"), str(ROOT / "bench" / "screens")]

# Loaded by its path: the simulated-apps run is also a module called `run`.
_spec = importlib.util.spec_from_file_location("voice_run", ROOT / "bench" / "voice" / "run.py")
assert _spec is not None and _spec.loader is not None
voice = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(voice)


def test_every_phrase_the_run_speaks_is_recorded_with_the_same_words() -> None:
    script = (ROOT / "bench" / "voice" / "phrases.sh").read_text()
    recorded = dict(re.findall(r'^record "\$1" (\w+) "(.+)"$', script, re.MULTILINE))
    assert recorded == voice.WORDS


def test_every_spoken_ask_names_a_recording_and_a_control_on_its_screen() -> None:
    for name, kind, wanted in voice.ASKS:
        assert name in voice.WORDS
        assert wanted in [control.name for control in kind().controls()], name


def test_times_are_whole_milliseconds_and_missing_when_nothing_happened() -> None:
    assert voice.ms(10.2504, 10.0) == 250
    assert voice.ms(None, 10.0) is None
