# Copyright (c) 2026 Reactor Technologies, Inc. All rights reserved.
"""Check that the image source and deployment weight set can be staged independently."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml
from edenlive_assets import GAMES, REQUIRED_WEIGHTS, SOURCE_REVISION, resolve_assets
from prepare_weights import prepare

MODEL_DIR = Path(__file__).resolve().parents[1]


def test_serve_manifest_pins_source_and_uses_separate_weights():
    manifest = yaml.safe_load((MODEL_DIR / "reactor.yaml").read_text())
    config = yaml.safe_load((MODEL_DIR / "edenlive.yaml").read_text())
    source_step = next(step for step in manifest["build"]["run"] if SOURCE_REVISION in step)
    assert config["source"] in source_step
    assert "npm --prefix" in source_step
    assert manifest["runtime"]["weights_path"] == "./weights"
    assert manifest["build"]["runtime_env"]["HF_HUB_OFFLINE"] == "1"
    assert "weights/" in (MODEL_DIR / ".dockerignore").read_text().splitlines()


def test_prepared_weights_are_used_without_the_hub(tmp_path, monkeypatch):
    source = tmp_path / "image" / "eden-live"
    games = source / "realtime" / "games"
    for game in GAMES:
        directory = games / game
        directory.mkdir(parents=True)
        (directory / "cover.png").write_bytes(b"cover")
    (games / "registry.json").write_text(
        json.dumps({"games": [{"slug": game, "cover": "cover.png"} for game in GAMES]})
    )
    config = tmp_path / "edenlive.yaml"
    config.write_text(yaml.safe_dump({"source": str(source)}))
    weights = tmp_path / "mounted-checkpoint"

    def snapshot_download(*, repo_id, revision, allow_patterns, local_dir):
        assert repo_id == "VAST-AI/EdenLive"
        assert revision == "fc9ad921b7fab8fa6a82fe66071fe6d3bd55b429"
        assert set(allow_patterns) == {
            "dit-5b/*",
            "vae-5b/*",
            "decoder-5b/*",
            "umt5/*",
            "vision-encoder/*",
            "scheduler-5b/*",
        }
        for name in REQUIRED_WEIGHTS:
            path = local_dir / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"checkpoint")

    monkeypatch.setitem(sys.modules, "huggingface_hub", SimpleNamespace(snapshot_download=snapshot_download))
    prepare(weights)
    monkeypatch.setitem(sys.modules, "huggingface_hub", None)
    resolved_source, resolved_weights, entries, *_ = resolve_assets(config, weights)
    assert resolved_source == source
    assert resolved_weights == weights
    assert set(entries) == set(GAMES)

    missing = weights / "umt5/text_encoder/model.safetensors"
    missing.unlink()
    before = list(weights.rglob("*"))
    with pytest.raises(FileNotFoundError, match="model.safetensors.*prepare_weights.py"):
        resolve_assets(config, weights)
    assert list(weights.rglob("*")) == before
    assert not missing.exists()
