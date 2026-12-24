"""Prepare the pinned MovieRoll inference weight set."""

import argparse
import json
from pathlib import Path

from movieroll_assets import REVISIONS, weights_complete


def prepare_weights(root: Path) -> None:
    if weights_complete(root):
        return
    from huggingface_hub import snapshot_download

    root.mkdir(parents=True, exist_ok=True)
    # Request gated weights first so an unauthenticated launch fails before
    # downloading the large shared encoders. HF_TOKEN is read by the Hub client.
    snapshots = [
        (
            "yunyangge/MovieRoll",
            REVISIONS["movieroll"],
            ["distilled/t2v/*", "distilled/i2v/*", "LICENSE", "NOTICE"],
            root / "movieroll",
        ),
        ("tencent/HunyuanVideo-1.5", REVISIONS["vae"], ["vae/*"], root),
        (
            "Qwen/Qwen2.5-VL-7B-Instruct",
            REVISIONS["llm"],
            ["*.json", "*.safetensors", "*.txt", "*.jinja", "merges.txt", "vocab.json"],
            root / "text_encoder/llm",
        ),
        (
            "google/byt5-small",
            REVISIONS["byt5"],
            [
                "config.json",
                "pytorch_model.bin",
                "tokenizer_config.json",
                "special_tokens_map.json",
                "added_tokens.json",
            ],
            root / "text_encoder/byt5-small",
        ),
    ]
    for repo, revision, patterns, destination in snapshots:
        snapshot_download(
            repo, revision=revision, allow_patterns=patterns, local_dir=destination
        )
    from modelscope import snapshot_download as modelscope_download

    glyph = root / "text_encoder/Glyph-SDXL-v2"
    modelscope_download(
        "AI-ModelScope/Glyph-SDXL-v2",
        revision=REVISIONS["glyph"],
        allow_file_pattern=[
            "assets/multilingual_10-lang_idx.json",
            "assets/color_idx.json",
            "checkpoints/byt5_model.pt",
        ],
        local_dir=str(glyph),
    )
    required = [
        root / "movieroll/distilled" / mode / file
        for mode in ("t2v", "i2v")
        for file in ("config.json", "model.safetensors")
    ]
    required += [
        root / "vae/config.json",
        root / "vae/diffusion_pytorch_model.safetensors",
        root / "text_encoder/llm/config.json",
        root / "text_encoder/byt5-small/pytorch_model.bin",
        glyph / "assets/multilingual_10-lang_idx.json",
        glyph / "assets/color_idx.json",
        glyph / "checkpoints/byt5_model.pt",
    ]
    if not all(file.is_file() for file in required):
        raise FileNotFoundError("Incomplete MovieRoll inference assets")
    files = {
        str(p.relative_to(root)): p.stat().st_size
        for p in root.rglob("*")
        if p.is_file()
        and ".cache" not in p.relative_to(root).parts
        and p.name != "movieroll-assets.json"
    }
    temporary = root / "movieroll-assets.json.tmp"
    temporary.write_text(
        json.dumps({"revisions": REVISIONS, "files": files}, indent=2) + "\n"
    )
    temporary.replace(root / "movieroll-assets.json")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("weights"))
    args = parser.parse_args()
    prepare_weights(args.output.expanduser().resolve())


if __name__ == "__main__":
    main()
