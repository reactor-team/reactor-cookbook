"""Resolve the mounted inference assets before worker startup."""

import json
import os
import subprocess
import tempfile
from pathlib import Path

import yaml

from movieroll_model import Settings

SOURCE_REVISION = "0b5f73e2d7cad86826dcf8fc420991d789d88646"
REVISIONS = {
    "movieroll": "fe3150d9233e54c504c04b4b42e12ebbc76b7765",
    "vae": "9b49404b3f5df2a8f0b31df27a0c7ab872e7b038",
    "llm": "cc594898137f460bfe9f0759e9844b3ce807cfb5",
    "byt5": "68377bdc18a2ffec8a0533fef03b1c513a4dd49d",
    "glyph": "b51a8604c03c9a4e71a389f4c7deeb526320f2e6",
}


def weights_complete(root: Path) -> bool:
    marker = root / "movieroll-assets.json"
    if not marker.is_file():
        return False
    manifest = json.loads(marker.read_text())
    return (
        manifest.get("revisions") == REVISIONS
        and bool(manifest.get("files"))
        and all(
            (root / name).is_file() and (root / name).stat().st_size == size
            for name, size in manifest["files"].items()
        )
    )


def prepare(config_path: Path, weights: Path) -> Settings:
    config = yaml.safe_load(config_path.read_text()) or {}
    unknown = set(config) - {
        "source_path",
        "session_path",
        "history_gib",
        "gpu_count",
    }
    if unknown:
        raise ValueError(f"Unknown MovieRoll settings: {sorted(unknown)}")
    source = Path(config["source_path"]).expanduser()
    if not source.is_absolute():
        source = config_path.parent / source
    source = source.resolve()
    revision = subprocess.check_output(
        ["git", "-C", str(source), "rev-parse", "HEAD"], text=True
    ).strip()
    if revision != SOURCE_REVISION:
        raise ValueError(f"Expected MovieRoll source {SOURCE_REVISION}, got {revision}")
    history_gib = config.get("history_gib", 16)
    if type(history_gib) is not int or not 1 <= history_gib <= 64:
        raise ValueError("history_gib must be an integer from 1 to 64")
    count = os.environ.get("MOVIEROLL_GPU_COUNT")
    gpu_count = int(count) if count is not None else config.get("gpu_count", 1)
    if type(gpu_count) is not int or gpu_count not in (1, 4):
        raise ValueError("gpu_count must be 1 or 4")
    sessions = Path(
        os.environ.get(
            "MOVIEROLL_SESSION_PATH",
            config.get(
                "session_path", str(Path(tempfile.gettempdir()) / "movieroll-sessions")
            ),
        )
    ).expanduser()
    if not sessions.is_absolute():
        sessions = config_path.parent / sessions
    weights = weights.expanduser().resolve()
    if not weights_complete(weights):
        raise FileNotFoundError(
            f"MovieRoll weights are incomplete at {weights}. Run "
            "`python prepare_weights.py --output ./weights` and pass `--weights ./weights`."
        )
    sessions.mkdir(parents=True, exist_ok=True)
    return Settings(
        source=source,
        weights=weights,
        sessions=sessions.resolve(),
        history_bytes=history_gib * 1024**3,
        gpu_count=gpu_count,
    )
