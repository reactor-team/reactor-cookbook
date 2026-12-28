"""Validate the prepared checkpoint and the pinned OpenPI environment."""

import os
import re
from dataclasses import dataclass
from pathlib import Path

import yaml

OPENPI_ROOT = Path("/opt/openpi")
DEFAULT_PYTHON = Path("/opt/openpi-env/bin/python")


@dataclass(frozen=True)
class Pi05LiberoAssets:
    checkpoint: Path
    tokenizer: Path
    python: Path


def resolve_assets(
    config_path: Path | None, weights_root: Path | None
) -> Pi05LiberoAssets:
    if config_path is None:
        raise ValueError("Set runtime.config to pi05_libero.yaml.")
    with config_path.open() as stream:
        revision = yaml.safe_load(stream)["openpi_revision"]
    if not isinstance(revision, str) or not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise ValueError(
            "Set openpi_revision to the full OpenPI commit SHA in pi05_libero.yaml."
        )

    if weights_root is None:
        raise FileNotFoundError(
            "Set runtime.weights_path after running python prepare_weights.py."
        )
    checkpoint = weights_root / "pi05_libero"
    tokenizer = weights_root / "paligemma_tokenizer.model"
    for path in (
        checkpoint / "params" / "manifest.ocdbt",
        checkpoint / "params" / "ocdbt.process_0" / "manifest.ocdbt",
        checkpoint / "assets" / "physical-intelligence" / "libero" / "norm_stats.json",
        tokenizer,
    ):
        if not path.is_file():
            raise FileNotFoundError(
                f"Missing {path}. Run python prepare_weights.py to prepare it."
            )

    source = Path(os.environ.get("PI05_OPENPI_ROOT", OPENPI_ROOT))
    python = Path(os.environ.get("PI05_OPENPI_PYTHON", DEFAULT_PYTHON))
    # Inspect the checkout without invoking Git or requiring a network connection.
    git = source / ".git"
    head = (git / "HEAD").read_text().strip() if (git / "HEAD").is_file() else ""
    if head.startswith("ref: refs/heads/"):
        ref = git / head.removeprefix("ref: ")
        head = ref.read_text().strip() if ref.is_file() else ""
    if head != revision or not os.access(python, os.X_OK):
        raise FileNotFoundError(
            f"OpenPI {revision} and its Python executable were not found. Rebuild with reactor build."
        )
    return Pi05LiberoAssets(
        checkpoint.resolve(), tokenizer.resolve(), python.absolute()
    )
