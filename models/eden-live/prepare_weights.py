# Copyright (c) 2026 Reactor Technologies, Inc. All rights reserved.
"""Prepare the pinned EdenLive 5B weight set before building or deploying."""

import argparse
from pathlib import Path

from edenlive_assets import WEIGHTS_COMPONENTS, WEIGHTS_REPO, WEIGHTS_REVISION, check_weights


def prepare(output: Path) -> None:
    """Stage the 5B components at their repository paths and check completeness."""
    from huggingface_hub import snapshot_download

    snapshot_download(
        repo_id=WEIGHTS_REPO,
        revision=WEIGHTS_REVISION,
        allow_patterns=[f"{name}/*" for name in WEIGHTS_COMPONENTS],
        local_dir=output,
    )
    check_weights(output)


def main() -> None:
    """Prepare a weight set suitable for a local run or a Serve deployment."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent / "weights")
    args = parser.parse_args()
    prepare(args.output)
    print(f"Weights ready in {args.output}; deploy with --weights {args.output}")


if __name__ == "__main__":
    main()
