# Copyright (c) 2026 Reactor Technologies, Inc. All rights reserved.
"""Resolve the image's source and the mounted EdenLive 5B checkpoint."""

import json
from pathlib import Path

import yaml

GAMES = ("freeze", "spiders", "tracer", "bioshock", "godzilla", "arcadeduel", "dust2")
SOURCE_REVISION = "7499680ce87ee8b3b8ac4de1f3b360b0d78f1e12"
WEIGHTS_REPO = "VAST-AI/EdenLive"
WEIGHTS_REVISION = "fc9ad921b7fab8fa6a82fe66071fe6d3bd55b429"
WEIGHTS_COMPONENTS = ("dit-5b", "vae-5b", "decoder-5b", "umt5", "vision-encoder", "scheduler-5b")
REQUIRED_WEIGHTS = (
    "dit-5b/diffusion_pytorch_model.safetensors",
    "vae-5b/Wan2.2_VAE.pth",
    "decoder-5b/lighttaew2_2.pth",
    "vision-encoder/projection.safetensors",
    "vision-encoder/backbone/config.json",
    "vision-encoder/backbone/model.safetensors",
    "umt5/text_encoder/config.json",
    "umt5/text_encoder/model.safetensors",
    "umt5/tokenizer/tokenizer_config.json",
    "umt5/tokenizer/spiece.model",
)


def check_weights(weights: Path) -> None:
    """Require the files loaded by the 5B pipeline without writing to the mount."""
    for name in REQUIRED_WEIGHTS:
        path = weights / name
        if not path.is_file() or path.stat().st_size == 0:
            raise FileNotFoundError(
                f"Required EdenLive checkpoint is missing or empty: {path}. "
                "Run `python prepare_weights.py --output ./weights` "
                "and supply `--weights ./weights`."
            )


def resolve_assets(config_path: Path | None, weights: Path):
    if config_path is None:
        raise ValueError("EdenLive requires its edenlive.yaml config")
    config = yaml.safe_load(config_path.read_text())
    execution = {
        "attention_backend": config.get("attention_backend", "native"),
        "cuda_graph": config.get("cuda_graph", False),
        "compile_model": config.get("compile_model", False),
        "warmup": config.get("warmup", False),
    }
    if execution["attention_backend"] not in ("native", "fa4"):
        raise ValueError("attention_backend must be 'native' or 'fa4'")
    for key in ("cuda_graph", "compile_model", "warmup"):
        if type(execution[key]) is not bool:
            raise ValueError(f"{key} must be a boolean")
    capture = config.get("game_capture", [1280, 704])
    if (
        not isinstance(capture, list)
        or len(capture) != 2
        or not all(type(side) is int and side >= 64 for side in capture)
    ):
        raise ValueError("game_capture must be [width, height] in pixels")
    capture_format = config.get("capture_format", "raw")
    if capture_format not in ("jpeg", "raw"):
        raise ValueError("capture_format must be 'jpeg' or 'raw'")
    draft_video = config.get("draft_video", "sparse")
    if draft_video not in ("full", "sparse"):
        raise ValueError("draft_video must be 'full' or 'sparse'")
    play_fps = config.get("play_fps", 24)
    if type(play_fps) is not int or not 1 <= play_fps <= 120:
        raise ValueError("play_fps must be an integer from 1 to 120")
    preroll_s = config.get("preroll_s", 0)
    if type(preroll_s) not in (int, float) or not 0 <= preroll_s <= 120:
        raise ValueError("preroll_s must be a number of seconds from 0 to 120")
    source = Path(config["source"]).resolve()
    weights = weights.resolve()
    registry = source / "realtime/games/registry.json"
    if not registry.is_file():
        raise FileNotFoundError(
            f"EdenLive game registry is missing: {registry}. Rebuild the image."
        )
    check_weights(weights)
    entries = {entry["slug"]: entry for entry in json.loads(registry.read_text())["games"]}
    for slug in GAMES:
        if (
            slug not in entries
            or not (source / "realtime/games" / slug / entries[slug]["cover"]).is_file()
        ):
            raise FileNotFoundError(f"Missing official game or cover: {slug}")
    return (
        source,
        weights,
        entries,
        execution,
        tuple(capture),
        capture_format,
        draft_video,
        play_fps,
        float(preroll_s),
    )
