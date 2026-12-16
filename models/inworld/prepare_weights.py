"""Prepare the pinned InWorld checkpoint and trained connector overlay."""

import argparse
import subprocess
import sys
from pathlib import Path

from inworld_assets import (
    BASE_REPO,
    BASE_SHA,
    CHECKPOINT_NAME,
    CHECKPOINT_REPO,
    CHECKPOINT_SHA,
    SOURCE_SHA,
    connectors_valid,
)


def prepare_connectors(source: Path, checkpoint: Path, base: Path, output: Path) -> None:
    if connectors_valid(source, checkpoint, base, output):
        return
    script = source / "inference/scripts/materialize_connectors.py"
    subprocess.run(
        [
            sys.executable,
            str(script),
            "--checkpoint",
            str(checkpoint),
            "--base-dir",
            str(base),
            "--output-dir",
            str(output),
            "--verify-existing-hashes",
        ],
        check=True,
    )


def prepare_weights(weights_root: Path, source: Path) -> None:
    from huggingface_hub import hf_hub_download, snapshot_download

    head = subprocess.check_output(
        ["git", "-C", str(source), "rev-parse", "HEAD"], text=True
    ).strip()
    if head != SOURCE_SHA:
        raise ValueError(f"InWorld source must be pinned to {SOURCE_SHA}")
    weights_root.mkdir(parents=True, exist_ok=True)
    cache = weights_root / "hub"
    base = Path(
        snapshot_download(
            BASE_REPO,
            revision=BASE_SHA,
            cache_dir=cache,
            allow_patterns=[
                "model_index.json",
                "scheduler/*",
                "tokenizer/*",
                "text_encoder/*",
                "connectors/config.json",
                "connectors/*index.json",
                "connectors/*-of-00002.safetensors",
                "vae/*",
                "audio_vae/*",
                "vocoder/*",
                "duration_head/*",
                "diffusion_decoder/*",
                "transformer/config.json",
                "transformer/*index.json",
                "transformer/*-of-00004.safetensors",
            ],
        )
    )
    checkpoint = Path(
        hf_hub_download(
            CHECKPOINT_REPO,
            CHECKPOINT_NAME,
            revision=CHECKPOINT_SHA,
            cache_dir=cache,
        )
    )
    connectors = weights_root / "connectors-murea-fast"
    prepare_connectors(source, checkpoint, base / "connectors", connectors)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("weights"))
    parser.add_argument("--source", type=Path, default=Path("/app/upstream"))
    args = parser.parse_args()
    prepare_weights(args.output.expanduser().resolve(), args.source.expanduser().resolve())


if __name__ == "__main__":
    main()
