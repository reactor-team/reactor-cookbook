"""Resolve pinned source, weights and trained text connectors before worker startup."""

import socket
import subprocess
import sys
from pathlib import Path

import yaml

from inworld_model import InWorldSettings

SOURCE_SHA = "4f57b6fd56b3d12624aebe95a1e3c747c8074908"
BASE_REPO = "Lightricks/LTX-2.5-Diffusers"
CHECKPOINT_REPO = "MureaLabs/InWorld"
CHECKPOINT_NAME = "murea-fast.safetensors"
BASE_SHA = "a6de4b5354f078db24d9cf4778c14846788aea3d"
CHECKPOINT_SHA = "6f432abdd9fc0c2927122edf7c305c9e0e15c2a5"


def connectors_valid(
    source: Path, checkpoint: Path, base: Path, output: Path
) -> bool:
    """Reuse the pinned validator without taking its materialization write lock."""
    script = source / "inference/scripts/materialize_connectors.py"
    verify = """
import importlib.util, sys
from pathlib import Path
script, checkpoint, base, output = (Path(value).resolve() for value in sys.argv[1:])
spec = importlib.util.spec_from_file_location("connector_assets", script)
native = importlib.util.module_from_spec(spec)
spec.loader.exec_module(native)
valid = native.valid_existing(output, checkpoint, native.CHECKPOINT_SHA256, base,
    native.sha256(base / "diffusion_pytorch_model.safetensors.index.json"), verify_hashes=True)
if valid:
    manifest = native.load_json(output / "connector-overlay-manifest.json")
    if manifest.get("checkpoint_fingerprint") != native.fingerprint(checkpoint):
        valid = native.sha256(checkpoint) == native.CHECKPOINT_SHA256
sys.exit(0 if valid else 1)
"""
    verified = subprocess.run(
        [
            sys.executable,
            "-c",
            verify,
            str(script),
            str(checkpoint),
            str(base),
            str(output),
        ],
        check=False,
    )
    if verified.returncode not in (0, 1):
        verified.check_returncode()
    return verified.returncode == 0


def snapshot(cache: Path, repo: str, revision: str) -> Path:
    return cache / ("models--" + repo.replace("/", "--")) / "snapshots" / revision


def prepare_assets(weights_root: Path, config_path: Path | None) -> InWorldSettings:
    config_path = config_path or Path(__file__).with_name("inworld.yaml")
    config = yaml.safe_load(config_path.read_text()) or {}
    attention_backend = config.get("attention_backend", "fa")
    num_gpus = config.get("num_gpus", 1)
    cuda_graph = config.get("cuda_graph", True)
    if type(num_gpus) is not int or num_gpus not in (1, 2, 4):
        raise ValueError("num_gpus must be 1, 2 or 4")
    if type(cuda_graph) is not bool:
        raise ValueError("cuda_graph must be a boolean")
    if attention_backend not in ("torch_sdpa", "fa"):
        raise ValueError(
            "attention_backend must be torch_sdpa or fa (FlashAttention 4)"
        )
    source = Path(config.get("source", "upstream")).expanduser()
    if not source.is_absolute():
        source = config_path.parent / source
    source = source.resolve()
    actual = subprocess.check_output(
        ["git", "-C", str(source), "rev-parse", "HEAD"], text=True
    ).strip()
    if actual != SOURCE_SHA:
        raise ValueError(f"InWorld source must be pinned to {SOURCE_SHA}")
    weights_root = Path(weights_root).expanduser().resolve()
    cache = weights_root / "hub"
    base = snapshot(cache, BASE_REPO, BASE_SHA)
    checkpoint = snapshot(cache, CHECKPOINT_REPO, CHECKPOINT_SHA) / CHECKPOINT_NAME
    connectors = weights_root / "connectors-murea-fast"
    if not (
        (base / "model_index.json").is_file()
        and checkpoint.is_file()
        and connectors_valid(source, checkpoint, base / "connectors", connectors)
    ):
        raise FileNotFoundError(
            f"InWorld weights are incomplete at {weights_root}. "
            "Run `prepare_weights.py` as shown in the README and mount that directory."
        )
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    return InWorldSettings(
        source=source,
        base=base,
        checkpoint=checkpoint,
        connectors=connectors,
        master_port=port,
        attention_backend=attention_backend,
        num_gpus=num_gpus,
        cuda_graph=cuda_graph,
    )
