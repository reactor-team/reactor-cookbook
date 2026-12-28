"""Prepare the pinned inference weights for the configured model."""

import argparse
from pathlib import Path

from fastframes_lingbot_assets import ASSETS


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("weights"))
    args = parser.parse_args()

    from huggingface_hub import snapshot_download

    for repo, revision, files in ASSETS.values():
        snapshot_download(repo, revision=revision, allow_patterns=list(files), cache_dir=args.output)


if __name__ == "__main__":
    main()
