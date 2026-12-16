"""Prepare the released WaveForcing EMA, text encoder, tokenizer and VAE."""

import argparse
import json
import os
from pathlib import Path

from waveforcing_assets import BASE_FILES, BASE_REVISION, PROVENANCE, WAVE_REVISION, weights_ready


def prepare_weights(weights: Path) -> None:
    if weights_ready(weights):
        return
    from huggingface_hub import snapshot_download

    marker = weights / "waveforcing-assets.json"
    model = weights / "wan_models/Wan2.1-T2V-1.3B"

    base = Path(
        snapshot_download(
            "Wan-AI/Wan2.1-T2V-1.3B",
            revision=BASE_REVISION,
            allow_patterns=[*BASE_FILES, "google/umt5-xxl/*"],
            cache_dir=weights / "hub",
        )
    )
    wave = Path(
        snapshot_download(
            "SJTU-DENG-Lab/WaveForcing-1.3B",
            revision=WAVE_REVISION,
            allow_patterns=["4step/model.safetensors", "4step/configuration.json"],
            cache_dir=weights / "hub",
        )
    )
    model.mkdir(parents=True, exist_ok=True)
    links = {n: base / n for n in BASE_FILES}
    links["google"] = base / "google"
    links["diffusion_pytorch_model.safetensors"] = wave / "4step/model.safetensors"
    for name, target in links.items():
        path = model / name
        if path.is_symlink() and path.resolve() == target.resolve():
            continue
        if path.exists() or path.is_symlink():
            raise ValueError(f"Asset destination already exists: {path}. Prepare into a fresh --output directory.")
        path.symlink_to(
            os.path.relpath(target, path.parent), target_is_directory=target.is_dir()
        )
    marker.write_text(json.dumps(PROVENANCE, indent=2) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("weights"))
    args = parser.parse_args()
    prepare_weights(args.output.expanduser().resolve())


if __name__ == "__main__":
    main()
