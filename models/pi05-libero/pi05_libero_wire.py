"""Size-bounded binary messages on the private OpenPI worker socket."""

import struct
from socket import socket

HEADER = struct.Struct("!I")
MAX_PAYLOAD_BYTES = 32 * 1024 * 1024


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
