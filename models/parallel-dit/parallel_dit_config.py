"""Parallel DiT's settings, read from parallel_dit.yaml and checked against the strategy."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import yaml

STRATEGIES = ("none", "cfg", "sequence", "tensor", "cfg+sequence")


class BadSettings(ValueError):
    """The settings cannot run: a strategy and GPU count that do not fit the network."""


@dataclass(frozen=True)
class DiTSettings:
    """How big the network is, and how one step splits across GPUs."""

    strategy: str = "none"
    world_size: int = 1
    hidden: int = 1024
    heads: int = 16
    layers: int = 12
    channels: int = 16
    frames: int = 4
    grid: int = 32
    patch: int = 8
    denoise_steps: int = 4

    @property
    def tokens(self) -> int:
        return self.frames * self.grid * self.grid

    @property
    def cfg_ways(self) -> int:
        """How many GPUs share the conditional and unconditional passes: 2 or 1."""
        return 2 if self.strategy.startswith("cfg") else 1

    @property
    def split_ways(self) -> int:
        """How many GPUs split the tokens (sequence) or the weights (tensor)."""
        return self.world_size // self.cfg_ways

    @classmethod
    def read(cls, path: Path | None) -> DiTSettings:
        raw: dict[str, Any] = {} if path is None else (yaml.safe_load(path.read_text()) or {})
        unknown = sorted(set(raw) - set(cls.__dataclass_fields__))
        if unknown:
            raise BadSettings(f"unknown settings {unknown} in {path}")
        return cls(**raw).checked()

    def checked(self) -> DiTSettings:
        """Return these settings, or raise BadSettings naming what does not fit."""
        if self.strategy not in STRATEGIES:
            raise BadSettings(f"strategy {self.strategy!r} is not one of {', '.join(STRATEGIES)}")
        need = {
            "none": lambda w: w == 1,
            "cfg": lambda w: w == 2,
            "sequence": lambda w: w >= 2,
            "tensor": lambda w: w >= 2,
            "cfg+sequence": lambda w: w >= 4 and w % 2 == 0,
        }[self.strategy]
        if not need(self.world_size):
            raise BadSettings(f"strategy {self.strategy!r} cannot run on world_size {self.world_size}")
        if self.hidden % self.heads:
            raise BadSettings(f"hidden {self.hidden} does not divide by heads {self.heads}")
        if self.strategy != "none" and self.strategy != "cfg":
            ways = self.split_ways
            if self.heads % ways:
                raise BadSettings(f"heads {self.heads} do not divide by {ways} GPUs")
            if self.strategy in ("sequence", "cfg+sequence") and self.tokens % ways:
                raise BadSettings(f"{self.tokens} tokens do not divide by {ways} GPUs")
        return self

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)
