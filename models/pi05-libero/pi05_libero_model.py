"""Model-side interface for Pi0.5 LIBERO, independent of Reactor."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from pi05_libero_assets import resolve_assets


@dataclass(frozen=True)
class Pi05LiberoInput:
    prompt: str
    proprioception: np.ndarray
    agentview: np.ndarray
    wrist: np.ndarray


@dataclass(frozen=True)
class Pi05LiberoResult:
    actions: np.ndarray


class Pi05LiberoModel:
    def __init__(self) -> None:
        self._backend = None

    def load(self, config_path: Path | None, weights_root: Path | None) -> None:
        from upstream_backend import Pi05LiberoBackend

        self._backend = Pi05LiberoBackend(resolve_assets(config_path, weights_root))

    def generate(self, input: Pi05LiberoInput) -> Pi05LiberoResult:
        if self._backend is None:
            raise RuntimeError("Pi0.5 LIBERO was not loaded.")
        return Pi05LiberoResult(self._backend.generate(input))

    def reset(self) -> None:
        """OpenPI retains no observation or action context between predictions."""
