"""Test the live listener without a network: the connection, and how an utterance is followed through it."""

from __future__ import annotations

import base64
import json
import queue
import time
from typing import Any

import numpy as np
import pytest

from bluediver_assets import BlueDiverConfig, ListenerConfig
from bluediver_backend import Heard, LiveListener
from bluediver_model import SAMPLE_RATE, LiveHearing

# A twentieth of a second of each, so the quiet rules can be counted in pieces.
LOUD = (np.sin(np.arange(SAMPLE_RATE // 20) * 0.3) * 8000).astype(np.int16)
QUIET = np.zeros(SAMPLE_RATE // 20, np.int16)
STOP = frozenset({"stop"})


class FakeLive:
    """The live listener by shape. The test says what it hears."""

    def __init__(self) -> None:
        self.fed: list[int] = []
        self.commits = 0
        self.lost = 0
        self.opened = self.closed = 0
        self._heard: list[Heard] = []

    def open(self) -> None:
        self.opened += 1

    def set_delay(self, delay: str) -> None:
        self.delay = delay

    def feed(self, samples: np.ndarray) -> None:
        self.fed.append(samples.size)

    def commit(self) -> int:
        self.commits += 1
        return self.commits - 1

    def poll(self) -> list[Heard]:
        heard, self._heard = self._heard, []
        return heard

    def close(self) -> None:
        self.closed += 1

    def hears(self, turn: int, text: str, final: bool = False) -> None:
        self._heard.append(Heard(turn, text, final))


class Whole:
    """The one-shot listener by shape."""

    def __init__(self, text: str = "the whole utterance", error: Exception | None = None) -> None:
        self.text, self.error = text, error
        self.heard: list[int] = []

    def transcribe(self, samples: np.ndarray) -> str:
        self.heard.append(samples.size)
        if self.error:
            raise self.error
        return self.text


def _hearing(fallback: Whole | None = None, final: str = "live") -> tuple[LiveHearing, FakeLive]:
    live = FakeLive()
    config = BlueDiverConfig(listener=ListenerConfig(final=final))
    # The check runs at once, on the caller's thread, so a test sees its result without waiting.
    return LiveHearing(live, config, fallback, start=lambda work: work()), live


def _feed(hearing: LiveHearing, *pieces: np.ndarray, urgent: frozenset[str] = frozenset()) -> list[tuple[str, str]]:
    return [hearing.feed(piece, urgent) for piece in pieces]


def test_an_utterance_is_taken_when_its_final_text_is_in_and_the_quiet_has_lasted() -> None:
    hearing, live = _hearing()
    assert _feed(hearing, QUIET, QUIET) == [("", ""), ("", "")]
    assert live.fed == [], "quiet before speech is not sent"
    _feed(hearing, LOUD, LOUD)
    live.hears(0, "Turn on")
    assert hearing.feed(LOUD, frozenset()) == ("", "Turn on")
    # A fifth of a second of quiet asks for the final text.
    assert _feed(hearing, *[QUIET] * 3) == [("", "")] * 3 and live.commits == 0
    hearing.feed(QUIET, frozenset())
    assert live.commits == 1
    sent = len(live.fed)
    live.hears(0, "Turn on dark mode.", final=True)
    # It is the utterance once the quiet has lasted 0.6 s, and not before.
    assert _feed(hearing, *[QUIET] * 7) == [("", "Turn on dark mode.")] + [("", "")] * 6
    assert hearing.feed(QUIET, frozenset()) == ("Turn on dark mode.", "")
    assert len(live.fed) == sent, "nothing is sent after the turn is committed"
    assert not hearing.speaking


def test_the_audio_sent_opens_with_what_came_just_before_the_first_word() -> None:
    hearing, live = _hearing()
    _feed(hearing, *[QUIET] * 10, LOUD)
    assert live.fed == [int(0.3 * SAMPLE_RATE), LOUD.size]


def test_speech_that_starts_again_before_the_end_is_the_same_utterance() -> None:
    hearing, live = _hearing()
    _feed(hearing, LOUD, LOUD, *[QUIET] * 5)
    live.hears(0, "Click A.", final=True)
    # Quiet for 0.45 s: the first turn is final, and it is still not acted on.
    assert [utterance for utterance, _ in _feed(hearing, *[QUIET] * 4)] == [""] * 4
    _feed(hearing, LOUD, LOUD, *[QUIET] * 5)
    assert live.commits == 2
    live.hears(1, "No, wait, click B.", final=True)
    heard = [utterance for utterance, _ in _feed(hearing, *[QUIET] * 7)]
    assert heard == [""] * 6 + ["Click A. No, wait, click B."]


def test_stop_said_alone_is_taken_as_it_is_heard() -> None:
    hearing, live = _hearing()
    _feed(hearing, LOUD, LOUD, urgent=STOP)
    live.hears(0, "Stop")
    assert _feed(hearing, QUIET, QUIET, urgent=STOP) == [("", "Stop"), ("", "")]
    # 0.15 s of quiet after the word, well before the turn would be committed.
    assert hearing.feed(QUIET, STOP) == ("Stop", "")
    assert live.commits == 1, "the turn is ended so the next one starts clean"
    # Its final text, when it comes, is not a second utterance.
    live.hears(0, "Stop.", final=True)
    assert _feed(hearing, *[QUIET] * 14, urgent=STOP) == [("", "")] * 14
    _feed(hearing, LOUD, *[QUIET] * 5)
    live.hears(1, "Open the calculator.", final=True)
    assert [utterance for utterance, _ in _feed(hearing, *[QUIET] * 7)][-1] == "Open the calculator."


def test_stop_followed_by_more_words_is_not_taken_early() -> None:
    hearing, live = _hearing()
    _feed(hearing, LOUD, urgent=STOP)
    live.hears(0, "Stop")
    assert hearing.feed(LOUD, STOP) == ("", "Stop")
    live.hears(0, "Stop the video")
    assert _feed(hearing, LOUD, *[QUIET] * 4, urgent=STOP) == [("", "Stop the video")] + [("", "")] * 4


def test_stop_is_an_ordinary_word_when_nothing_is_urgent() -> None:
    hearing, live = _hearing()
    _feed(hearing, LOUD)
    live.hears(0, "Stop")
    assert [utterance for utterance, _ in _feed(hearing, *[QUIET] * 5)] == [""] * 5


def test_an_utterance_the_connection_lost_is_sent_whole_to_the_one_shot_listener() -> None:
    whole = Whole()
    hearing, live = _hearing(whole)
    _feed(hearing, LOUD, LOUD)
    live.lost += 1
    heard = [utterance for utterance, _ in _feed(hearing, *[QUIET] * 12)]
    assert heard == [""] * 11 + ["the whole utterance"]
    assert whole.heard == [2 * LOUD.size + 12 * QUIET.size]


def test_a_final_text_that_does_not_come_is_not_waited_for_long() -> None:
    whole = Whole()
    hearing, live = _hearing(whole)
    _feed(hearing, LOUD, *[QUIET] * 5)
    live.hears(0, "Turn on dark")
    heard = [utterance for utterance, _ in _feed(hearing, *[QUIET] * 40)]
    assert heard.count("the whole utterance") == 1 and heard.index("the whole utterance") == 38


def test_with_no_one_shot_listener_what_was_heard_so_far_is_the_utterance() -> None:
    hearing, live = _hearing(None)
    _feed(hearing, LOUD)
    live.hears(0, "Turn on dark")
    live.lost += 1
    assert [utterance for utterance, _ in _feed(hearing, *[QUIET] * 12)][-1] == "Turn on dark"
    failing = Whole(error=TimeoutError("timed out"))
    hearing, live = _hearing(failing)
    _feed(hearing, LOUD)
    live.hears(0, "Turn on")
    live.lost += 1
    assert [utterance for utterance, _ in _feed(hearing, *[QUIET] * 12)][-1] == "Turn on"


def test_the_words_acted_on_are_the_one_shot_listeners_asked_at_the_first_pause() -> None:
    whole = Whole("Tick pasta on the shopping list.")
    hearing, live = _hearing(whole, final="one_shot")
    _feed(hearing, LOUD, LOUD)
    live.hears(0, "Tick past")
    assert hearing.feed(QUIET, frozenset()) == ("", "Tick past"), "the live words are still shown"
    _feed(hearing, *[QUIET] * 3)
    # Asked when the turn was committed, 0.2 s into the quiet, with the utterance so far.
    assert whole.heard == [2 * LOUD.size + 4 * QUIET.size]
    live.hears(0, "Tick past on the shopping list", final=True)
    heard = [utterance for utterance, _ in _feed(hearing, *[QUIET] * 8)]
    assert heard == [""] * 7 + ["Tick pasta on the shopping list."]
    assert len(whole.heard) == 1


def test_a_change_of_mind_is_checked_whole_and_the_earlier_check_is_left_behind() -> None:
    whole = Whole("Tick milk on the shopping list. No, wait, tick bread.")
    hearing, live = _hearing(whole, final="one_shot")
    _feed(hearing, LOUD, *[QUIET] * 6, LOUD, LOUD)
    whole.text = "Tick milk on the shopping list. No, wait, tick bread."
    heard = [utterance for utterance, _ in _feed(hearing, *[QUIET] * 12)]
    assert heard.count("Tick milk on the shopping list. No, wait, tick bread.") == 1 and heard[:11] == [""] * 11
    assert len(whole.heard) == 2 and whole.heard[1] > whole.heard[0]


def test_a_check_that_fails_leaves_the_live_words() -> None:
    hearing, live = _hearing(Whole(error=TimeoutError("timed out")), final="one_shot")
    _feed(hearing, LOUD, *[QUIET] * 4)
    live.hears(0, "Turn on dark mode.", final=True)
    assert [utterance for utterance, _ in _feed(hearing, *[QUIET] * 8)][-1] == "Turn on dark mode."


def test_stop_is_still_taken_from_the_live_words_when_utterances_are_checked() -> None:
    whole = Whole("Stop.")
    hearing, live = _hearing(whole, final="one_shot")
    _feed(hearing, LOUD, LOUD, urgent=STOP)
    live.hears(0, "Stop")
    assert _feed(hearing, QUIET, QUIET, QUIET, urgent=STOP)[-1] == ("Stop", "")
    assert whole.heard == [], "nothing is asked of the one-shot listener for it"


def test_a_session_can_act_on_the_live_words_alone() -> None:
    hearing, _ = _hearing(Whole(), final="one_shot")
    assert hearing.checks and hearing.checked
    hearing, _ = _hearing(Whole(), final="live")
    assert not hearing.checks
    hearing, _ = _hearing(None, final="one_shot")
    assert not hearing.checks, "with no one-shot listener there is nothing to check with"


def test_a_noise_with_no_words_in_it_is_not_an_utterance() -> None:
    hearing, live = _hearing()
    _feed(hearing, LOUD, *[QUIET] * 5)
    live.hears(0, "", final=True)
    assert _feed(hearing, *[QUIET] * 8) == [("", "")] * 8
    assert not hearing.speaking


def test_reset_closes_the_connection_and_open_makes_it() -> None:
    hearing, live = _hearing()
    closed = live.closed
    hearing.open()
    _feed(hearing, LOUD)
    hearing.reset()
    assert (live.opened, live.closed) == (1, closed + 1)
    assert not hearing.speaking


def test_a_session_can_choose_the_one_shot_listener_and_change_back() -> None:
    from bluediver_model import BlueDiverInput, BlueDiverModel

    model, live, whole = BlueDiverModel(), FakeLive(), Whole("open the calculator")
    model._listener = whole
    model._hearing = LiveHearing(live, BlueDiverConfig(listener=ListenerConfig(final="live")), whole)
    long, still = np.tile(LOUD, 4), np.tile(QUIET, 4)

    for audio in (long, still, still, still):
        heard = model.generate(BlueDiverInput(audio=audio, live=False)).heard
    assert heard == "open the calculator" and live.fed == []

    model.generate(BlueDiverInput(audio=long, live=True))
    assert live.fed != [] and model._hearing.speaking
    # Changing back mid-utterance gives that utterance up.
    model.generate(BlueDiverInput(audio=still, live=False))
    assert not model._hearing.speaking and live.commits == 1


def test_a_session_can_ask_for_a_longer_delay_and_an_unknown_one_is_the_configured_one() -> None:
    hearing, live = _hearing()
    hearing.set_delay("low")
    assert live.delay == "low"
    for unknown in ("", "fastest"):
        hearing.set_delay(unknown)
        assert live.delay == "minimal"


def test_a_change_of_delay_is_sent_on_the_open_connection(monkeypatch: pytest.MonkeyPatch) -> None:
    listener, sockets, _ = _listener(monkeypatch)
    listener.set_delay("low")
    listener.open()
    _until(lambda: sockets and sockets[0].sent, "the session")
    assert sockets[0].sent[0]["session"]["audio"]["input"]["transcription"]["delay"] == "low"
    listener.set_delay("low")
    listener.set_delay("minimal")
    _until(lambda: len(sockets[0].sent) == 2, "the change")
    assert sockets[0].sent[1]["session"]["audio"]["input"]["transcription"]["delay"] == "minimal"
    listener.close()


def test_the_listener_settings_are_checked() -> None:
    with pytest.raises(ValueError, match="live or one_shot"):
        ListenerConfig(mode="stream")
    with pytest.raises(ValueError, match="final must be"):
        ListenerConfig(final="both")
    with pytest.raises(ValueError, match="rise in that order"):
        BlueDiverConfig(commit_silence_s=0.8)


# -- the connection ---------------------------------------------------------------------


class FakeSocket:
    """The service's end of the connection."""

    def __init__(self) -> None:
        self.sent: list[dict[str, Any]] = []
        self.incoming: queue.Queue[str | Exception] = queue.Queue()
        self.closed = False

    def send(self, text: str) -> None:
        self.sent.append(json.loads(text))

    def recv(self, timeout: float) -> str:
        try:
            item = self.incoming.get(timeout=timeout)
        except queue.Empty:
            raise TimeoutError from None
        if isinstance(item, Exception):
            raise item
        return item

    def close(self) -> None:
        self.closed = True

    def says(self, kind: str, **fields: Any) -> None:
        self.incoming.put(json.dumps({"type": f"conversation.item.input_audio_transcription.{kind}", **fields}))


def _until(met: Any, what: str) -> None:
    deadline = time.monotonic() + 2
    while not met():
        assert time.monotonic() < deadline, f"waited for {what}"
        time.sleep(0.005)


def _listener(monkeypatch: pytest.MonkeyPatch) -> tuple[LiveListener, list[FakeSocket], list[tuple[str, str]]]:
    import bluediver_backend

    monkeypatch.setattr(bluediver_backend, "LIVE_RETRY_S", 0.05)
    sockets: list[FakeSocket] = []
    asked: list[tuple[str, str]] = []

    def connect(url: str, key: str) -> FakeSocket:
        asked.append((url, key))
        sockets.append(FakeSocket())
        return sockets[-1]

    listener = LiveListener("wss://speech.example/v1", "gpt-live-transcribe", "sk-test", "minimal", ("stop", "yes"), connect)
    return listener, sockets, asked


def test_the_connection_is_set_up_for_transcription_and_carries_the_audio_at_the_services_rate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    listener, sockets, asked = _listener(monkeypatch)
    assert sockets == [], "nothing is connected until it is opened or fed"
    listener.feed(np.full(1601, 1000, np.int16))
    listener.feed(np.full(159, 1000, np.int16))
    assert listener.commit() == 0
    _until(lambda: sockets and len(sockets[0].sent) == 4, "the audio and the commit")
    assert asked == [("wss://speech.example/v1", "sk-test")]
    session, first, second, commit = sockets[0].sent
    assert session["type"] == "session.update" and session["session"]["type"] == "transcription"
    audio = session["session"]["audio"]["input"]
    assert audio["format"] == {"type": "audio/pcm", "rate": 24_000} and audio["turn_detection"] is None
    assert audio["transcription"] == {"model": "gpt-live-transcribe", "delay": "minimal", "keywords": ["stop", "yes"]}
    # 16 kHz in, 24 kHz out: three samples for every two, none lost between pieces.
    sizes = [len(base64.b64decode(message["audio"])) // 2 for message in (first, second)]
    assert sizes == [2400, 240] and first["type"] == "input_audio_buffer.append"
    assert commit == {"type": "input_audio_buffer.commit"}
    listener.close()
    assert sockets[0].closed


def test_text_arrives_by_turn_as_it_is_written_and_whole_when_it_is_final(monkeypatch: pytest.MonkeyPatch) -> None:
    listener, sockets, _ = _listener(monkeypatch)
    listener.open()
    _until(lambda: sockets, "the connection")
    sockets[0].says("delta", item_id="item_a", delta=" Turn")
    sockets[0].says("delta", item_id="item_a", delta=" on")
    sockets[0].says("completed", item_id="item_a", transcript="Turn on dark mode.")
    sockets[0].says("delta", item_id="item_b", delta=" Yes")
    sockets[0].says("failed", item_id="item_b", error={"message": "no"})
    sockets[0].incoming.put(json.dumps({"type": "session.updated"}))
    heard: list[Heard] = []
    _until(lambda: heard.extend(listener.poll()) or len(heard) == 5, "five pieces of text")
    assert heard == [
        Heard(0, "Turn", False), Heard(0, "Turn on", False), Heard(0, "Turn on dark mode.", True),
        Heard(1, "Yes", False), Heard(1, "Yes", True),
    ]
    listener.close()


def test_a_lost_connection_is_counted_and_made_again(monkeypatch: pytest.MonkeyPatch) -> None:
    listener, sockets, _ = _listener(monkeypatch)
    listener.open()
    _until(lambda: sockets, "the connection")
    assert listener.commit() == 0
    sockets[0].incoming.put(ConnectionError("gone"))
    _until(lambda: len(sockets) == 2, "a second connection")
    assert listener.lost == 1 and sockets[0].closed
    # A turn begun on the new connection is the next turn, not the first again.
    sockets[1].says("completed", item_id="item_new", transcript="Stop.")
    heard: list[Heard] = []
    _until(lambda: heard.extend(listener.poll()) or heard, "the text")
    assert heard == [Heard(1, "Stop.", True)]
    sockets[1].incoming.put(json.dumps({"type": "error", "error": {"message": "bad model"}}))
    _until(lambda: listener.lost == 2, "the refusal to count as a loss")
    listener.close()


def test_closing_forgets_the_turns_and_the_next_audio_connects_again(monkeypatch: pytest.MonkeyPatch) -> None:
    listener, sockets, _ = _listener(monkeypatch)
    listener.feed(np.zeros(160, np.int16))
    assert listener.commit() == 0
    _until(lambda: sockets, "the connection")
    listener.close()
    assert listener.commit() == 0
    _until(lambda: len(sockets) == 2, "a new connection")
    listener.close()
