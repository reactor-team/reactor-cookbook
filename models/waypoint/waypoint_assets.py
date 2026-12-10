"""Waypoint's settings and the layout of its weights folder.

``prepare_weights.py`` builds the weights folder; this module only reads it.
Nothing here downloads: a missing file is an error that names the file and the
command that supplies it.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

PREPARE = "uv run prepare_weights.py --output ./weights"


class MissingWeights(FileNotFoundError):
    """A file the model reads is not in the weights folder."""


@dataclass(frozen=True)
class WaypointConfig:
    """What ``config.yml`` sets: the quantization, the device, and the warmup."""

    quant: str | None = None
    device: str = "cuda"
    warmup_steps: int = 0

    @classmethod
    def read(cls, path: Path | None) -> WaypointConfig:
        if path is None:
            return cls()
        raw: dict[str, Any] = yaml.safe_load(path.read_text()) or {}
        return cls(
            quant=raw.get("quant"),
            device=str(raw.get("device", "cuda")),
            warmup_steps=int(raw.get("warmup_steps", 0)),
        )


@dataclass(frozen=True)
class WaypointWeights:
    """Where the engine finds its files inside the weights folder.

    Attributes:
        checkpoint: The Waypoint-1.5-1B folder: ``config.yaml`` and
            ``model.safetensors``.
        autoencoder: The folder that holds ``taehv1_5.pth``, the autoencoder
            the checkpoint's config names.
    """

    checkpoint: Path
    autoencoder: Path

    @classmethod
    def at(cls, root: Path) -> WaypointWeights:
        """Check the weights folder at *root* and return its layout.

        Raises:
            MissingWeights: A file the engine reads is not there.
        """
        layout = cls(checkpoint=root, autoencoder=root / "taehv1_5")
        for path in (
            layout.checkpoint / "config.yaml",
            layout.checkpoint / "model.safetensors",
            layout.autoencoder / "taehv1_5.pth",
        ):
            if not path.is_file():
                raise MissingWeights(f"{path} is missing; build the weights folder with `{PREPARE}`")
        return layout
