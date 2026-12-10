"""LiveAvatar's app class and the model half's CPU helpers, without a GPU or weights.

The runtime's ReactorAvatarApp runs the avatar's loop and is tested in the runtime; these tests check that
LiveAvatar's class serves its contract and hands each call to the model half. Run from the model folder::

    PYTHONPATH=. python -m pytest tests/ -q
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from reactor_runtime.apps.avatar import AvatarControls, AvatarInput
from reactor_runtime.apps.avatar.contract import CallKind
from reactor_runtime.interface.model.contract import ModelContract
from reactor_runtime.manifest import check_livekit_block, load_config, resolve_livekit

from liveavatar_app import LiveAvatar
from liveavatar_engine import BLOCK_FRAMES
from liveavatar_model import BLOCK_SAMPLES, LiveAvatarModel, NoAvatar, crop_portrait

HERE = Path(__file__).resolve().parents[1]


def voiced(n: int) -> np.ndarray:
    t = np.arange(n) / 24_000
    return (8000 * np.sin(2 * np.pi * 220 * t)).astype(np.int16)


@pytest.fixture
def app(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> LiveAvatar:
    """The class with a portrait of its own: the default one lives in the image's upstream checkout."""
    portrait = tmp_path / "portrait.png"
    Image.new("RGB", (64, 48), (90, 90, 90)).save(portrait)
    monkeypatch.setattr(LiveAvatar, "default_portrait", str(portrait))
    app = LiveAvatar()
    app.liveavatar = FakeLiveAvatar()
    return app


class FakeLiveAvatar:
    """LiveAvatar by shape: one 0.48 s block per call."""

    def __init__(self) -> None:
        self.calls: list[tuple[np.ndarray, bool, np.ndarray | None]] = []
        self.resets = 0

    def generate(
        self, audio: np.ndarray, *, listening: bool, portrait: np.ndarray | None = None
    ) -> np.ndarray:
        self.calls.append((audio, listening, portrait))
        return np.zeros((BLOCK_FRAMES, 8, 8, 3), dtype=np.uint8)

    def reset(self) -> None:
        self.resets += 1


def _input(kind: CallKind, *, portrait: np.ndarray | None = None) -> AvatarInput:
    return AvatarInput(
        call=0,
        audio=voiced(BLOCK_SAMPLES),
        next_audio=None,
        kind=kind,
        portrait=portrait,
        controls=AvatarControls(),
    )


def test_the_class_serves_the_avatar_contract() -> None:
    contract = ModelContract.of(LiveAvatar)

    assert {"set_avatar", "clear_buffer", "user_speaking_state"} <= set(
        contract.commands
    )
    assert {"playback_started", "playback_finished", "avatar_failed"} <= set(
        contract.messages
    )


def test_the_class_brings_livekits_avatar_protocol_so_the_manifest_needs_none() -> None:
    manifest = load_config(HERE / "reactor.yaml").livekit
    livekit = resolve_livekit(LiveAvatar, manifest)

    assert not manifest.rpc and not manifest.media_inputs
    assert {entry.method for entry in livekit.rpc} == {
        "lk.clear_buffer",
        "lk.playback_started",
        "lk.playback_finished",
    }
    assert dict(livekit.media_inputs) == {"lk.audio_stream": "agent_audio"}
    check_livekit_block(livekit, ModelContract.of(LiveAvatar))


def test_a_speech_call_renders_on_the_speaking_prompt_and_the_rest_listen(
    app: LiveAvatar,
) -> None:
    portrait = np.zeros((4, 4, 3), dtype=np.uint8)

    for kind in ("speech", "silent", "listening"):
        out = app.generate(
            _input(kind, portrait=portrait if kind == "speech" else None)
        )
        assert out.frames.shape[0] == BLOCK_FRAMES

    calls = app.liveavatar.calls
    assert [listening for _, listening, _ in calls] == [False, True, True]
    assert calls[0][2] is portrait and calls[1][2] is None


async def test_a_session_start_forgets_the_last_sessions_portrait(
    app: LiveAvatar,
) -> None:
    await app.fresh_clip()

    assert app.liveavatar.resets == 1


# -- the model half's CPU helpers ---------------------------------------------------------------------------------


def test_crop_portrait_covers_and_centres_the_output_size() -> None:
    frame = crop_portrait(np.full((48, 64, 3), 9, dtype=np.uint8), 512, 512)

    assert frame.shape == (512, 512, 3) and frame.dtype == np.uint8


def test_speech_resamples_to_the_encoders_block_without_an_edge() -> None:
    model = LiveAvatarModel()
    tone = voiced(2 * BLOCK_SAMPLES)
    a = model._to_encoder_rate(tone[:BLOCK_SAMPLES])
    b = model._to_encoder_rate(tone[BLOCK_SAMPLES:])

    assert a.shape == b.shape == (BLOCK_SAMPLES * 2 // 3,)
    assert np.abs(np.diff(np.concatenate([a, b]))).max() < 0.05


class FakeEngine:
    """The engine by shape: records whether each block was rendered as listening."""

    width = height = 512

    def __init__(self, *, bound: bool) -> None:
        self.bound = bound
        self.listening: list[bool] = []

    def render(self, audio: np.ndarray, *, listening: bool = False) -> np.ndarray:
        self.listening.append(listening)
        return np.zeros((BLOCK_FRAMES, 8, 8, 3), dtype=np.uint8)


def test_a_listening_block_renders_on_the_listening_prompt() -> None:
    model = LiveAvatarModel()
    engine = FakeEngine(bound=True)
    model.engine = engine  # type: ignore[assignment]  # the engine by shape

    model.generate(voiced(BLOCK_SAMPLES), listening=False)
    model.generate(np.zeros(BLOCK_SAMPLES, dtype=np.int16), listening=True)

    assert engine.listening == [False, True]


def test_a_block_before_any_portrait_is_refused_before_any_gpu_work() -> None:
    model = LiveAvatarModel()
    model.engine = FakeEngine(bound=False)  # type: ignore[assignment]  # the engine by shape

    with pytest.raises(NoAvatar):
        model.generate(voiced(BLOCK_SAMPLES), listening=False)
