"""Time the batched model on this machine's GPU, for several world counts.

    python bench.py --weights ./weights 1 2 4 6 8

For each count, a fresh process loads the model with that many rows, starts a
world in every row, and times back-to-back steps of every row, as the model
server runs them while every session steps. It prints the step time, the
frames per second each world gets, and the GPU memory the process allocated.
A world plays in real time at 60 frames per second, a step every 66.7 ms.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from waypoint_model import WaypointInput, WaypointModel

WARMUP, TIMED = 24, 60


def _seed(row: int) -> np.ndarray:
    y, x = np.mgrid[0:720, 0:1280].astype(np.float32)
    rgb = [127 + 120 * np.sin(x / (60 + 10 * row)), 127 + 120 * np.sin(y / 70), 127 + 120 * np.sin((x + y) / 130)]
    return np.stack(rgb, -1).astype(np.uint8)


def one(weights: Path, rows: int, config: Path | None) -> dict[str, float | int | bool]:
    """Time *rows* worlds stepping together."""
    import torch

    started = time.monotonic()
    model = WaypointModel()
    model.load(config, weights, rows=rows)
    ready = time.monotonic() - started
    model.generate({row: WaypointInput(frozenset(), (0.0, 0.0), 0, _seed(row), 1) for row in range(rows)})
    walk = {row: WaypointInput(frozenset({0x57}), (0.02, 0.0), 0, None, 1) for row in range(rows)}
    for _ in range(WARMUP):
        model.generate(walk)
    torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(TIMED):
        model.generate(walk)
    torch.cuda.synchronize()
    step_ms = 1000 * (time.perf_counter() - t) / TIMED
    return {
        "worlds": rows,
        "step_ms": round(step_ms, 1),
        "fps_per_world": round(4000 / step_ms, 1),
        "fps_total": round(4000 * rows / step_ms, 1),
        "real_time": 4000 / step_ms >= 60,
        "gpu_gib": round(torch.cuda.max_memory_allocated() / 2**30, 1),
        "load_s": round(ready),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("worlds", type=int, nargs="+", help="world counts to time")
    parser.add_argument("--weights", type=Path, default=Path("weights"), help="the folder prepare_weights.py builds")
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("config.yml"))
    parser.add_argument("--one", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.one:
        print(json.dumps(one(args.weights, args.worlds[0], args.config)), flush=True)
        return
    for rows in args.worlds:
        # A process per count, so each starts with the GPU's memory to itself.
        command = [
            sys.executable,
            __file__,
            "--one",
            str(rows),
            "--weights",
            str(args.weights),
            "--config",
            str(args.config),
        ]
        subprocess.run(command, check=True)


if __name__ == "__main__":
    main()
