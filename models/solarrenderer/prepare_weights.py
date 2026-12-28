"""Stage the pinned Ref2VA components and causal adapters before starting Reactor."""

import argparse
from pathlib import Path


def prepare(output: Path) -> None:
    from huggingface_hub import snapshot_download

    snapshot_download(
        "MiniMaxAI/MiniMax-H3",
        revision="12253298adb81e36757eabebb81d2ba1c0cc70cc",
        allow_patterns=[
            "transformer_ref/*",
            "text_encoder/*",
            "tokenizer/*",
            "processor/*",
            "vae/*",
            "audio_vae/*",
            "scheduler/*",
            "audio_scheduler/*",
            "model_index.json",
            "modular_model_index.json",
            "LICENSE",
        ],
        local_dir=output / "MiniMax-H3",
    )
    snapshot_download(
        "Enderfga/SolarRenderer",
        revision="c5512be825f297ed8db390cbeda0289fb0c24779",
        allow_patterns=[
            "solarrenderer_causal_control_lora.safetensors",
            "solarrenderer_causal_4step_lora.safetensors",
            "LICENSE",
            "NOTICE",
        ],
        local_dir=output,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("weights"))
    prepare(parser.parse_args().output)
