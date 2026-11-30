"""Run a pinned OpenPI inference worker with the prepared, read-only weights."""

import argparse
import os
import shutil
import socket
import sys
from dataclasses import replace
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

# The parent launches Python in isolated mode, which removes the script
# directory from sys.path. Add only this workspace to import the IPC helpers.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from pi05_libero_wire import receive, send


def serve(channel: socket.socket, checkpoint: Path, tokenizer: Path) -> None:
    from openpi.policies.policy_config import create_trained_policy
    from openpi.training.config import get_config

    # Point OpenPI's dataset normalization and tokenizer lookup at prepared
    # files. The tokenizer's upstream GCS name resolves to this local cache hit.
    with TemporaryDirectory(prefix="pi05-openpi-") as cache:
        os.environ["OPENPI_DATA_HOME"] = cache
        token_path = Path(cache) / "big_vision" / "paligemma_tokenizer.model"
        token_path.parent.mkdir()
        shutil.copyfile(tokenizer, token_path)

        config = get_config("pi05_libero")
        assets = replace(config.data.assets, assets_dir=str(checkpoint / "assets"))
        config = replace(config, data=replace(config.data, assets=assets))
        policy = create_trained_policy(config, checkpoint)
        send(channel, b"ready")

        while True:
            try:
                payload = receive(channel)
            except EOFError:
                return
            with np.load(BytesIO(payload), allow_pickle=False) as observation:
                result = policy.infer(
                    {
                        "prompt": observation["prompt"].item(),
                        "observation/state": observation["proprioception"],
                        "observation/image": observation["agentview"],
                        "observation/wrist_image": observation["wrist"],
                    }
                )
            output = BytesIO()
            np.save(
                output,
                np.asarray(result["actions"], dtype=np.float32),
                allow_pickle=False,
            )
            send(channel, output.getbuffer())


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
