"""Time one step of Parallel DiT for each strategy on this machine's GPUs.

    python bench.py                       # every strategy that fits the GPUs here
    python bench.py --gpus 4 --steps 50   # only strategies that fit 4 GPUs

For each strategy, this starts one process per GPU, as DistributedRunner does
in a deployment, runs warm-up steps, then times --steps steps. It prints the
median step time, the speed-up over one GPU, and how far the frames are from
the one-GPU frames (in 8-bit pixel levels).
"""

from __future__ import annotations

import argparse
import os
import queue
import socket
import statistics
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from parallel_dit_config import DiTSettings
from parallel_dit_model import DiTInput, ParallelDiTModel

RUNS = [("none", 1), ("cfg", 2), ("sequence", 2), ("tensor", 2), ("sequence", 4), ("tensor", 4), ("cfg+sequence", 4),
        ("sequence", 8), ("tensor", 8), ("cfg+sequence", 8)]


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _rank(rank: int, world: int, port: int, settings: DiTSettings, steps: int, out) -> None:
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    torch.cuda.set_device(rank)
    if world > 1:
        dist.init_process_group("nccl", rank=rank, world_size=world, device_id=torch.device("cuda", rank))
    try:
        model = ParallelDiTModel()
        model.rank, model.world_size, model.device = rank, world, f"cuda:{rank}"
        model.load(settings)  # builds, then runs one warm-up step
        step = DiTInput(prompt_id=42, guidance=4.0, seed=1)
        for _ in range(5):
            model.generate(step)
        times = []
        for _ in range(steps):
            torch.cuda.synchronize()
            start = time.perf_counter()
            frames = model.generate(step).frames
            torch.cuda.synchronize()
            times.append(time.perf_counter() - start)
        if rank == 0:
            out.put((1000 * statistics.median(times), frames))
    finally:
        if world > 1:
            dist.destroy_process_group()


def run(settings: DiTSettings, steps: int) -> tuple[float, np.ndarray]:
    out = mp.get_context("spawn").Queue()
    ranks = mp.start_processes(_rank, args=(settings.world_size, _free_port(), settings, steps, out),
                               nprocs=settings.world_size, join=False, start_method="spawn")
    # Read before joining: a large result blocks its sender until it is read.
    while True:
        try:
            result = out.get(timeout=5.0)
            break
        except queue.Empty:
            ranks.join(timeout=0)  # raises if a rank failed
    while not ranks.join():
        pass
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--gpus", type=int, default=torch.cuda.device_count(), help="the most GPUs to use")
    parser.add_argument("--steps", type=int, default=30, help="timed steps per strategy (default 30)")
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("parallel_dit.yaml"))
    args = parser.parse_args()
    base = DiTSettings.read(args.config)
    print(f"{torch.cuda.get_device_name(0)}, {base.tokens} tokens per step, {base.layers} layers, "
          f"hidden {base.hidden}, {base.denoise_steps} denoising steps")
    print(f"{'strategy':<14}{'GPUs':>5}{'step ms':>10}{'speed-up':>10}{'max diff':>10}")
    reference = one_ms = None
    for strategy, world in RUNS:
        if world > args.gpus:
            continue
        ms, frames = run(replace(base, strategy=strategy, world_size=world).checked(), args.steps)
        if reference is None:
            reference, one_ms = frames, ms
        diff = int(np.abs(frames.astype(int) - reference.astype(int)).max())
        print(f"{strategy:<14}{world:>5}{ms:>10.1f}{one_ms / ms:>9.2f}x{diff:>10}", flush=True)


if __name__ == "__main__":
    main()
