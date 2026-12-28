"""Run a pinned OpenPI inference worker with the prepared, read-only weights."""

import argparse
import copy
import os
import shutil
import socket
import sys
from dataclasses import fields, replace
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

# The parent launches Python in isolated mode, which removes the script
# directory from sys.path. Add only this workspace to import the IPC helpers.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from pi05_libero_wire import decode_observation, encode_actions, receive, send

IMAGE_SIZE = 224


def resize_camera(image: np.ndarray) -> np.ndarray:
    height, width = image.shape[:2]
    if (height, width) == (IMAGE_SIZE, IMAGE_SIZE):
        return image
    # OpenPI truncates each scaled dimension, which can round some squares down.
    if height != width or int(height / (height / IMAGE_SIZE)) != IMAGE_SIZE:
        from openpi_client.image_tools import resize_with_pad

        return resize_with_pad(image, IMAGE_SIZE, IMAGE_SIZE)

    from PIL import Image

    # Square images only need the same bilinear resize, without padding.
    return np.asarray(
        Image.fromarray(image).resize((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.BILINEAR)
    )


def prepare_observation(payload: bytearray) -> dict:
    observation = decode_observation(payload)
    # LiberoInputs creates its masked right wrist with zeros_like(agentview).
    # Pre-sizing the real cameras also creates that placeholder at target size.
    for name in ("observation/image", "observation/wrist_image"):
        observation[name] = resize_camera(observation[name])
    return observation


def warmup(policy) -> None:
    # The copy shares the compiled sampler and weights. OpenPI assigns each
    # split PRNG key to the calling policy, preserving the live policy's seed.
    image = np.zeros((IMAGE_SIZE, IMAGE_SIZE, 3), dtype=np.uint8)
    result = copy.copy(policy).infer(
        {
            "prompt": "pick up the bowl",
            "observation/state": np.zeros(8, dtype=np.float32),
            "observation/image": image,
            "observation/wrist_image": image,
        }
    )
    actions = np.asarray(result["actions"])
    if actions.shape != (10, 7) or not np.isfinite(actions).all():
        raise RuntimeError("OpenPI warmup returned an invalid LIBERO action chunk.")


def serve(channel: socket.socket, checkpoint: Path, tokenizer: Path) -> None:
    from openpi.policies.policy_config import create_trained_policy
    from openpi.training.config import get_config

    from openpi_libero_model import LiberoPi0Config
    from openpi_libero_policy import LiberoPolicy

    # Point OpenPI's dataset normalization and tokenizer lookup at prepared
    # files. The tokenizer's upstream GCS name resolves to this local cache hit.
    with TemporaryDirectory(prefix="pi05-openpi-") as cache:
        os.environ["OPENPI_DATA_HOME"] = cache
        token_path = Path(cache) / "big_vision" / "paligemma_tokenizer.model"
        token_path.parent.mkdir()
        shutil.copyfile(tokenizer, token_path)

        config = get_config("pi05_libero")
        assets = replace(config.data.assets, assets_dir=str(checkpoint / "assets"))
        model = LiberoPi0Config(
            **{
                field.name: getattr(config.model, field.name)
                for field in fields(config.model)
            }
        )
        config = replace(config, model=model, data=replace(config.data, assets=assets))
        policy = LiberoPolicy(create_trained_policy(config, checkpoint))
        warmup(policy)
        send(channel, b"ready")

        while True:
            try:
                payload = receive(channel)
            except EOFError:
                return
            result = policy.infer(prepare_observation(payload))
            send(channel, encode_actions(result["actions"]))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("socket_fd", type=int)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("tokenizer", type=Path)
    args = parser.parse_args()
    with socket.socket(fileno=args.socket_fd) as channel:
        serve(channel, args.checkpoint, args.tokenizer)


if __name__ == "__main__":
    main()
