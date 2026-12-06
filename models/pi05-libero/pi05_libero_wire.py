"""Size-bounded binary messages on the private OpenPI worker socket."""

import struct
from socket import socket

import numpy as np

HEADER = struct.Struct("!I")
MAX_PAYLOAD_BYTES = 32 * 1024 * 1024
# Prompt byte count, followed by each RGB camera's height and width.
OBSERVATION_HEADER = struct.Struct("!5I")
FLOAT32 = np.dtype("<f4")
STATE_COUNT = 8
ACTION_SHAPE = (10, 7)


def _read_exact(channel: socket, size: int) -> bytearray:
    payload = bytearray(size)
    remaining = memoryview(payload)
    while remaining:
        received = channel.recv_into(remaining)
        if not received:
            raise EOFError("OpenPI worker connection closed.")
        remaining = remaining[received:]
    return payload


def receive(channel: socket) -> bytearray:
    (size,) = HEADER.unpack(_read_exact(channel, HEADER.size))
    if size > MAX_PAYLOAD_BYTES:
        raise ValueError("OpenPI worker message exceeds its size limit.")
    return _read_exact(channel, size)


def send(channel: socket, payload: bytes | memoryview) -> None:
    if len(payload) > MAX_PAYLOAD_BYTES:
        raise ValueError("OpenPI worker message exceeds its size limit.")
    channel.sendall(HEADER.pack(len(payload)))
    channel.sendall(payload)


def encode_observation(
    prompt: str,
    proprioception: np.ndarray,
    agentview: np.ndarray,
    wrist: np.ndarray,
) -> bytes:
    text = prompt.encode("utf-8")
    images = tuple(
        np.ascontiguousarray(image, dtype=np.uint8) for image in (agentview, wrist)
    )
    state = np.ascontiguousarray(proprioception, dtype=FLOAT32)
    header = OBSERVATION_HEADER.pack(len(text), *images[0].shape[:2], *images[1].shape[:2])
    return b"".join((header, memoryview(state), text, *map(memoryview, images)))


def decode_observation(payload: bytearray) -> dict[str, str | np.ndarray]:
    if len(payload) < OBSERVATION_HEADER.size:
        raise ValueError("OpenPI worker observation header is truncated.")
    prompt_size, agent_height, agent_width, wrist_height, wrist_width = (
        OBSERVATION_HEADER.unpack_from(payload)
    )
    state_start = OBSERVATION_HEADER.size
    prompt_start = state_start + STATE_COUNT * FLOAT32.itemsize
    agent_start = prompt_start + prompt_size
    agent_size = agent_height * agent_width * 3
    wrist_start = agent_start + agent_size
    wrist_size = wrist_height * wrist_width * 3
    if wrist_start + wrist_size != len(payload):
        raise ValueError("OpenPI worker observation has an invalid length.")
    return {
        "prompt": payload[prompt_start:agent_start].decode("utf-8"),
        "observation/state": np.frombuffer(
            payload, dtype=FLOAT32, count=STATE_COUNT, offset=state_start
        ),
        "observation/image": np.frombuffer(
            payload, dtype=np.uint8, count=agent_size, offset=agent_start
        ).reshape(agent_height, agent_width, 3),
        "observation/wrist_image": np.frombuffer(
            payload, dtype=np.uint8, count=wrist_size, offset=wrist_start
        ).reshape(wrist_height, wrist_width, 3),
    }


def encode_actions(actions: np.ndarray) -> memoryview:
    array = np.ascontiguousarray(actions, dtype=FLOAT32)
    if array.shape != ACTION_SHAPE:
        raise ValueError("OpenPI returned an invalid LIBERO action chunk.")
    return memoryview(array).cast("B")


def decode_actions(payload: bytearray) -> np.ndarray:
    if len(payload) != ACTION_SHAPE[0] * ACTION_SHAPE[1] * FLOAT32.itemsize:
        raise ValueError("OpenPI returned an invalid LIBERO action chunk.")
    actions = np.frombuffer(payload, dtype=FLOAT32).reshape(ACTION_SHAPE)
    if not np.isfinite(actions).all():
        raise ValueError("OpenPI returned an invalid LIBERO action chunk.")
    return actions
