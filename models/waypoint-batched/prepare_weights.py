# /// script
# requires-python = ">=3.10"
# dependencies = ["huggingface_hub>=0.34,<1"]
# ///
"""Build the weights folder Waypoint reads: the checkpoint and its autoencoder.

    uv run prepare_weights.py --output ./weights

Every file is pinned to a commit and a SHA-256, so the folder is the same on
every run, and running it again only fetches what is missing or changed. The model reads this folder and
never downloads: deploy it with ``reactor deploy production --weights ./weights``.

    weights/
    ├── config.yaml          Overworld/Waypoint-1.5-1B
    ├── model.safetensors    Overworld/Waypoint-1.5-1B
    └── taehv1_5/
        └── taehv1_5.pth     Overworld-Models/taehv1_5
"""

from __future__ import annotations

import argparse
import hashlib
import shutil
from pathlib import Path

CHECKPOINT = ("Overworld/Waypoint-1.5-1B", "391f92827075edcf4a8b3c8a2ddae010698f8636")
AUTOENCODER = ("Overworld-Models/taehv1_5", "a0253886b13b9c4c3bd224bd479be03f5988a3df")

# (repository and revision, file in the repository, folder under the output, SHA-256)
FILES = [
    (CHECKPOINT, "config.yaml", ".", "5f335e4a0e12aa0c99691214ff509fac69449087ae12c5d2073272de96815feb"),
    (CHECKPOINT, "model.safetensors", ".", "b872ad07968bae082a120a29072e61a13565086f042384ad7fdb79a7b0c50994"),
    (AUTOENCODER, "taehv1_5.pth", "taehv1_5", "806f78a06266ba58bb982d8680add1a249aefcc96237e8a0aa60298617744682"),
]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            digest.update(block)
    return digest.hexdigest()


def prepare(output: Path) -> None:
    """Put every pinned file in *output*, fetching only what is missing or changed.

    A file already in *output* with the pinned SHA-256 is kept. Anything else is
    fetched through the Hugging Face cache, checked, and copied in, so only the
    files the model reads land in *output*.

    Raises:
        ValueError: A fetched file does not match its pinned SHA-256.
    """
    for (repo, revision), filename, folder, expected in FILES:
        target = output / folder / filename
        if not (target.is_file() and sha256(target) == expected):
            from huggingface_hub import hf_hub_download

            cached = Path(hf_hub_download(repo_id=repo, filename=filename, revision=revision))
            if sha256(cached) != expected:
                raise ValueError(f"{repo}@{revision}:{filename} does not match its pinned SHA-256")
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(cached, target)
        print(f"{target}  ({repo}@{revision[:12]})")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--output", type=Path, default=Path("weights"), help="the folder to build (default ./weights)")
    prepare(parser.parse_args().output)


if __name__ == "__main__":
    main()
