"""Run OpenPI's NumPy 1 environment separately from the Reactor Runtime."""

import atexit
import socket
import subprocess
from pathlib import Path

import numpy as np

from pi05_libero_assets import Pi05LiberoAssets
from pi05_libero_model import Pi05LiberoInput
from pi05_libero_wire import decode_actions, encode_observation, receive, send

# Startup includes checkpoint loading and the first JAX compilation.
STARTUP_TIMEOUT_SECONDS = 900
INFERENCE_TIMEOUT_SECONDS = 120


class Pi05LiberoBackend:
    def __init__(self, assets: Pi05LiberoAssets) -> None:
        self._channel, child = socket.socketpair()
        self._process: subprocess.Popen | None = None
        worker = Path(__file__).with_name("worker.py").resolve()
        try:
            with child:
                self._process = subprocess.Popen(
                    [
                        str(assets.python),
                        "-I",
                        "-u",
                        str(worker),
                        str(child.fileno()),
                        str(assets.checkpoint),
                        str(assets.tokenizer),
                    ],
                    pass_fds=(child.fileno(),),
                )
            self._channel.settimeout(STARTUP_TIMEOUT_SECONDS)
            if receive(self._channel) != b"ready":
                raise RuntimeError("Unexpected OpenPI worker startup response.")
            self._channel.settimeout(INFERENCE_TIMEOUT_SECONDS)
        except BaseException:
            self.close()
            raise
        atexit.register(self.close)

    def generate(self, input: Pi05LiberoInput) -> np.ndarray:
        payload = encode_observation(
            input.prompt, input.proprioception, input.agentview, input.wrist
        )
        try:
            send(self._channel, payload)
            actions = decode_actions(receive(self._channel))
        except Exception:
            self.close()
            raise
        return actions

    def close(self) -> None:
        atexit.unregister(self.close)
        self._channel.close()
        if self._process is None:
            return
        try:
            self._process.wait(timeout=3)
        except subprocess.TimeoutExpired:
            self._process.kill()
            self._process.wait()
