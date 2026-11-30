"""Use Matrix-Game's released components and streaming inference."""

from __future__ import annotations

import importlib.abc
import importlib.util
import subprocess
import sys
from argparse import Namespace
from dataclasses import dataclass
from functools import cache
from pathlib import Path

import numpy as np

MAX_CHUNKS = 8192


@dataclass(frozen=True)
class NativeSettings:
    source_dir: Path
    arguments: dict


class _LoaderFinder(importlib.abc.MetaPathFinder):
    def __init__(self, overlay: Path) -> None:
        self.overlay = overlay

    def find_spec(self, fullname, path=None, target=None):
        if fullname == "matrix_game.inference.loader":
            return importlib.util.spec_from_file_location(fullname, self.overlay)
        return None


@cache
def _load_native_components(source_dir: Path):
    overlay = Path(__file__).with_name("upstream_patched") / "matrix_game/inference/loader.py"
    revision = subprocess.check_output(
        ["git", "-C", str(source_dir), "rev-parse", "HEAD"], text=True
    ).strip()
    if f"# Upstream revision: {revision}\n" not in overlay.read_text():
        raise RuntimeError(f"Matrix-Game loader overlay does not match source revision {revision}")
    sys.path.insert(0, str(source_dir))
    finder = _LoaderFinder(overlay)
    sys.meta_path.insert(0, finder)
    try:
        from matrix_game.inference import loader
    finally:
        sys.meta_path.remove(finder)
    if Path(loader.__file__).resolve() != overlay.resolve():
        raise RuntimeError("Matrix-Game inference loader was imported before its overlay")
    return loader.ModelComponents


class MatrixGame4Backend:
    def __init__(self, settings: NativeSettings) -> None:
        components = _load_native_components(settings.source_dir)
        self.components = components(Namespace(**settings.arguments))
        self.components.load()
        self.stream = None
        self.prompt = self.components.args.prompt

    def start(self, seed: int) -> None:
        self.close()
        self.stream = self.components.stream(seed=seed, max_latents=MAX_CHUNKS)
        self.prompt = self.components.args.prompt

    def generate(self, frames: np.ndarray, frame_start: int, caption: str | None):
        from matrix_game.inference.preprocessing import (
            frames_to_tensor,
            tensor_to_uint8,
        )

        if caption is not None and caption != self.prompt:
            encoder = self.components.caption_encoder
            if encoder is None:
                raise ValueError(
                    "A changing caption requires the native dynamic caption mode"
                )
            self.stream.set_prompt(encoder(caption))
            self.prompt = caption
        # Preserve the original PIL/uint8 -> float32 operation order and the
        # native clean-KV-before-decode path used by offline inference.
        pixels = frames_to_tensor(frames)
        chunk = self.stream.push(pixels, frame_start=frame_start)
        return (
            tensor_to_uint8(chunk.pixels),
            chunk.index,
            chunk.frame_start,
            chunk.frame_end,
        )

    def close(self) -> None:
        if self.stream is not None:
            self.stream.close()
            self.stream = None
