"""Verify that meta initialization preserves the native generator's state."""

import json
import os
from pathlib import Path

import pytest


def test_generator_load_preserves_weights_rope_and_schedule(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    pytest.importorskip("accelerate")
    save_file = pytest.importorskip("safetensors.torch").save_file
    source = Path(os.environ.get("DREAMX_WORLD_PATH", "/opt/DreamX-World"))
    config = source / "configs/dreamx-ar/config.json"
    if not config.is_file():
        pytest.skip("set DREAMX_WORLD_PATH to the pinned upstream checkout")
    # The native T5 module calls this while evaluating a default argument.
    # The test only constructs and loads a small CPU camera generator.
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.syspath_prepend(str(source))
    from utils.wan_wrapper import WanDiffusionCameraWrapper

    from dreamx_loader import load_generator

    settings = json.loads(config.read_text())
    settings.update(
        dim=64,
        ffn_dim=128,
        freq_dim=32,
        in_dim=4,
        out_dim=4,
        num_heads=2,
        num_layers=2,
        cam_self_attn_layers=[0, 1],
    )
    reduced_config = tmp_path / "config.json"
    reduced_config.write_text(json.dumps(settings))
    args = {"model_config_path": str(reduced_config), "num_output_frames": 3}
    reference = WanDiffusionCameraWrapper(**args)
    checkpoint = tmp_path / "model.safetensors"
    save_file(reference.model.state_dict(), checkpoint)
    reference.to(dtype=torch.bfloat16)
    actual = load_generator(checkpoint, torch.bfloat16, **args)
    for name, expected in reference.state_dict().items():
        torch.testing.assert_close(actual.state_dict()[name], expected, rtol=0, atol=0)
    torch.testing.assert_close(
        actual.model.freqs, reference.model.freqs, rtol=0, atol=0
    )
    torch.testing.assert_close(
        actual.scheduler.timesteps, reference.scheduler.timesteps, rtol=0, atol=0
    )
    torch.testing.assert_close(
        actual.scheduler.sigmas, reference.scheduler.sigmas, rtol=0, atol=0
    )
