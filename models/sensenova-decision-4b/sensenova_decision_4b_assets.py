"""Resolve the mounted checkpoint and the source tree packaged in the image."""

from pathlib import Path

SOURCE_DIR = Path("/opt/sensenova-decision")
SOURCE_REVISION = "6320962c3725325120cf174a84d2b77f2eb7ddbe"
WEIGHTS_REF = "hf://sensenova/SenseNova-Decision-4B@66d5fc1631f7adc3f51c59b71c2ad3a494bfcf77"
PROCESSOR_FILES = (
    "config.json",
    "preprocessor_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "video_preprocessor_config.json",
)


def resolve_weights(weights_dir: Path) -> tuple[Path, Path]:
    checkpoint = weights_dir / "model.safetensors"
    processor = weights_dir / "native"
    for path in (checkpoint, *(processor / name for name in PROCESSOR_FILES)):
        if not path.is_file():
            raise FileNotFoundError(
                f"Missing {path}. Deploy with `reactor deploy production --weights {WEIGHTS_REF}`."
            )
    return checkpoint, processor


def require_source(source_dir: Path) -> None:
    if not (source_dir / "sensenova_decision" / "inference.py").is_file():
        raise FileNotFoundError(
            f"Missing SenseNova Decision source at {source_dir}. Run `reactor build --remote` to rebuild the image."
        )
