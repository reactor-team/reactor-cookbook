"""AURA's app class and the model half's CPU helpers, without a GPU or weights.

The runtime's ReactorAvatarApp runs the avatar's loop and is tested in the runtime; these tests check that AURA's
class serves its contract and hands each call to the model half. Run from the model folder::

    PYTHONPATH=. python -m pytest tests/ -q
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from reactor_runtime.apps.avatar import AvatarControls, AvatarInput
from reactor_runtime.interface.model.contract import ModelContract
from reactor_runtime.manifest import check_livekit_block, load_config, resolve_livekit

from aura_app import AuraAvatar
from aura_model import (
    BLOCK_FRAMES,
    BLOCK_SAMPLES,
    SAMPLE_RATE,
    TALKING,
    AuraModel,
    NoAvatar,
    feature_positions,
)

HERE = Path(__file__).resolve().parents[1]


class FakeAura:
    """AURA by shape: 16 frames per 1.0 s chunk, 13 on the first chunk of a clip."""

    def __init__(self) -> None:
        self.calls: list[tuple[np.ndarray, np.ndarray | None, str | None]] = []
        self.resets = 0

    def generate(
        self,
        audio: np.ndarray,
        *,
        portrait: np.ndarray | None = None,
        description: str | None = None,
    ) -> np.ndarray:
        self.calls.append((audio, portrait, description))
        return np.zeros(
            (13 if portrait is not None else BLOCK_FRAMES, 8, 8, 3), dtype=np.uint8
        )

    def reset(self) -> None:
        self.resets += 1


def _input(
    *, portrait: np.ndarray | None, description: str | None = None
) -> AvatarInput:
    return AvatarInput(
        call=0,
        audio=np.full(BLOCK_SAMPLES, 100, dtype=np.int16),
        next_audio=None,
        kind="speech",
        portrait=portrait,
        controls=AvatarControls(),
        portrait_description=description,
    )


def test_the_class_serves_the_avatar_contract() -> None:
    contract = ModelContract.of(AuraAvatar)

    assert {"set_avatar", "clear_buffer", "user_speaking_state"} <= set(
        contract.commands
    )
    assert {"playback_started", "playback_finished", "avatar_failed"} <= set(
        contract.messages
    )


def test_the_class_brings_livekits_avatar_protocol_so_the_manifest_needs_none() -> None:
    manifest = load_config(HERE / "reactor.yaml").livekit
    livekit = resolve_livekit(AuraAvatar, manifest)

    assert not manifest.rpc and not manifest.media_inputs
    assert {entry.method for entry in livekit.rpc} == {
        "lk.clear_buffer",
        "lk.playback_started",
        "lk.playback_finished",
    }
    assert dict(livekit.media_inputs) == {"lk.audio_stream": "agent_audio"}
    check_livekit_block(livekit, ModelContract.of(AuraAvatar))


def test_a_call_hands_its_speech_and_portrait_to_aura() -> None:
    app = AuraAvatar()
    app.aura = FakeAura()
    portrait = np.zeros((4, 4, 3), dtype=np.uint8)

    first = app.generate(_input(portrait=portrait))
    later = app.generate(_input(portrait=None))

    assert first.frames.shape[0] == 13 and later.frames.shape[0] == BLOCK_FRAMES
    (audio, given, _), (_, none, _) = app.aura.calls
    assert audio.shape == (BLOCK_SAMPLES,) and given is portrait and none is None


def test_the_portraits_description_reaches_aura_with_the_portrait() -> None:
    app = AuraAvatar()
    app.aura = FakeAura()
    portrait = np.zeros((4, 4, 3), dtype=np.uint8)

    app.generate(_input(portrait=portrait, description="A woman in a navy sweater."))

    assert app.aura.calls[0][2] == "A woman in a navy sweater."


def test_a_clip_renders_under_its_description_or_the_configured_prompt() -> None:
    model = AuraModel()
    model.prompt = "A person talks."
    encoded: list[str] = []
    model._encode = lambda text: encoded.append(text) or text  # type: ignore[method-assign]

    assert (
        model._context(" A woman in a navy sweater. ")
        == f"A woman in a navy sweater. {TALKING}"
    )
    assert model._context(None) == "A person talks."
    assert model._context("") == "A person talks."
    model._context("A woman in a navy sweater.")

    assert encoded == [f"A woman in a navy sweater. {TALKING}", "A person talks."]


def test_a_session_start_forgets_the_last_sessions_portrait() -> None:
    app = AuraAvatar()
    app.aura = FakeAura()

    app.on_session_started()

    assert app.aura.resets == 1


def test_a_chunk_before_any_portrait_is_refused_before_any_gpu_work() -> None:
    with pytest.raises(NoAvatar):
        AuraModel().generate(np.zeros(BLOCK_SAMPLES, np.int16))


def test_features_are_read_where_the_reference_reads_a_whole_file() -> None:
    first = feature_positions(0, 0)
    assert first[0] == 0 and np.all(np.diff(first) >= 0) and first[-1] < 12.5
    history = 4 * SAMPLE_RATE
    later = feature_positions(5, history)
    assert later[0] == pytest.approx(4 * 12.5)
    assert np.all(later >= 4 * 12.5) and np.all(later < 5 * 12.5)
