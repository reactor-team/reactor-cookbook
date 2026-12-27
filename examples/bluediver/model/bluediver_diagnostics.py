"""What a served model says about itself in its log: where it is stuck, and how much memory is in use.

The log is the only view into a deployed instance. Reading it needs no GPU
library in this process: the pilot's engine runs in a child process, so memory
is read for the whole device and the whole container.
"""

from __future__ import annotations

import faulthandler
import os
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

_CGROUP = Path("/sys/fs/cgroup")
_GIB = 2**30


@contextmanager
def stack_when_stuck(seconds: float) -> Iterator[None]:
    """Print every thread's stack to the log each ``seconds`` that the block is still running.

    The stack is this process's. One that ends in vLLM's client is waiting on
    the engine; one that ends in ``transcribe`` is waiting on the speech service.
    """
    faulthandler.dump_traceback_later(seconds, repeat=True, file=sys.__stderr__)
    try:
        yield
    finally:
        faulthandler.cancel_dump_traceback_later()


def memory_line() -> str:
    """Say how much GPU, host and shared memory is in use, against each limit."""
    return f"gpu {_gpu()}; host {_host()}; /dev/shm {_shared()}"


def _gpu() -> str:
    """Used and total memory of the first device, as its driver reports it."""
    try:
        import pynvml

        pynvml.nvmlInit()
        try:
            info = pynvml.nvmlDeviceGetMemoryInfo(pynvml.nvmlDeviceGetHandleByIndex(0))
        finally:
            pynvml.nvmlShutdown()
    except Exception:  # A log line must never be what stops the model.
        return "unknown"
    return f"{info.used / _GIB:.1f} of {info.total / _GIB:.1f} GiB"


def _host() -> str:
    """The container's own memory, without the file cache the weights fill, and its limit."""
    try:
        stat = dict(line.split() for line in (_CGROUP / "memory.stat").read_text().splitlines())
        used = int(stat["anon"]) + int(stat["shmem"])
        limit = (_CGROUP / "memory.max").read_text().strip()
    except (OSError, KeyError, ValueError):
        return "unknown"
    return f"{used / _GIB:.1f} of {'no limit' if limit == 'max' else f'{int(limit) / _GIB:.1f} GiB'}"


def _shared() -> str:
    try:
        stat = os.statvfs("/dev/shm")
    except OSError:
        return "unknown"
    total = stat.f_blocks * stat.f_frsize
    return f"{(total - stat.f_bavail * stat.f_frsize) / _GIB:.2f} of {total / _GIB:.1f} GiB"
