"""Download the pinned Helios-Distilled inference weights."""

import argparse
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("weights"))
    args = parser.parse_args()

    from huggingface_hub import snapshot_download

    snapshot_download(
        "BestWishYSH/Helios-Distilled",
        revision="b991c0379a018f4de3227d95468237f56066f5bb",
        local_dir=args.output,
        allow_patterns=[
            "model_index.json", "scheduler/*", "text_encoder/*", "tokenizer/*",
            "transformer/*", "vae/*", "README.md",
        ],
    )


if __name__ == "__main__":
    main()
