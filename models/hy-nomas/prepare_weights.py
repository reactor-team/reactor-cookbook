"""Prepare the pinned Hy-Nomas checkpoints for the selected inference precision."""

import argparse
from pathlib import Path

from hy_nomas_assets import MODEL_REVISION, TEXT_REVISION, checkpoint_files


def prepare(output: Path, precision: str) -> None:
    from huggingface_hub import snapshot_download

    snapshot_download(
        "tencent/Hy-Nomas",
        revision=MODEL_REVISION,
        allow_patterns=[*checkpoint_files(precision), "LICENSE"],
        local_dir=output / "model",
    )
    snapshot_download(
        "Qwen/Qwen2.5-VL-7B-Instruct",
        revision=TEXT_REVISION,
        allow_patterns=["*.json", "*.txt", "*.safetensors", "README.md"],
        local_dir=output / "text_encoder",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("weights"))
    parser.add_argument(
        "--precision", choices=("bf16", "fp8", "int8_fp8"), default="bf16"
    )
    args = parser.parse_args()
    prepare(args.output, args.precision)
