"""Test Parallel DiT without a GPU: every strategy draws the frames one device draws."""

from __future__ import annotations

import ast
import asyncio
import os
import queue
import socket
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import yaml
from reactor_runtime import StepOutcome

from parallel_dit import TIMING_EVERY, ParallelDiT
from parallel_dit_config import BadSettings, DiTSettings
from parallel_dit_model import DiTInput, DiTResult, ParallelDiTModel
from parallel_dit_types import DiTState, StepTiming

HERE = Path(__file__).resolve().parents[1]
TINY = dict(hidden=64, heads=4, layers=2, channels=8, frames=2, grid=4, patch=4, denoise_steps=2)
STEP = DiTInput(prompt_id=42, guidance=4.0, seed=3)


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _rank(rank: int, world: int, port: int, settings: DiTSettings, out: Any) -> None:
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    dist.init_process_group("gloo", rank=rank, world_size=world)
    try:
        torch.set_num_threads(1)
        model = ParallelDiTModel()
        model.rank, model.world_size = rank, world
        model.load(settings)
        frames = model.generate(STEP).frames
        if rank == 0:
            out.put(frames)
        else:
            assert frames is None
    finally:
        dist.destroy_process_group()


def _collect(ranks: Any, out: Any, timeout: float) -> Any:
    """Rank 0's result, read before joining: a large result blocks its sender until it is read."""
    deadline = time.monotonic() + timeout
    while True:
        try:
            result = out.get(timeout=1.0)
            break
        except queue.Empty:
            ranks.join(timeout=0)  # raises ProcessRaisedException if a rank failed
            if time.monotonic() > deadline:
                raise TimeoutError(f"no result after {timeout:.0f} s") from None
    while not ranks.join():
        pass
    return result


def _frames(strategy: str, world: int) -> np.ndarray:
    settings = DiTSettings(strategy=strategy, world_size=world, **TINY).checked()
    if world == 1:
        model = ParallelDiTModel()
        model.load(settings)
        return model.generate(STEP).frames
    out = mp.get_context("spawn").Queue()
    ranks = mp.start_processes(_rank, args=(world, _free_port(), settings, out), nprocs=world, join=False, start_method="spawn")
    return _collect(ranks, out, timeout=300)


@pytest.fixture(scope="module")
def one_device() -> np.ndarray:
    return _frames("none", 1)


@pytest.mark.parametrize(
    ("strategy", "world"),
    [("cfg", 2), ("sequence", 2), ("sequence", 4), ("tensor", 2), ("tensor", 4), ("cfg+sequence", 4)],
)
def test_every_strategy_draws_the_one_device_frames(strategy: str, world: int, one_device: np.ndarray) -> None:
    frames = _frames(strategy, world)
    assert frames.shape == one_device.shape == (2, 16, 16, 3)
    # The collectives change the order of floating-point sums, so a pixel may round the other way.
    assert np.abs(frames.astype(int) - one_device.astype(int)).max() <= 1


def test_the_runtime_runner_serves_the_split_model(one_device: np.ndarray) -> None:
    from reactor_runtime.distributed import DistributedRunner

    settings = DiTSettings(strategy="cfg", world_size=2, **TINY).checked()
    runner = DistributedRunner(ParallelDiTModel, world_size=2, load_kwargs={"settings": settings})
    runner.start()
    try:
        frames = runner.generate(STEP).frames
    finally:
        runner.shutdown()
    assert np.abs(frames.astype(int) - one_device.astype(int)).max() <= 1


def test_the_prompt_and_the_guidance_change_the_frames(one_device: np.ndarray) -> None:
    model = ParallelDiTModel()
    model.load(DiTSettings(**TINY).checked())
    assert not np.array_equal(model.generate(DiTInput(7, 4.0, 3)).frames, one_device)
    assert not np.array_equal(model.generate(DiTInput(42, 1.0, 3)).frames, one_device)


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        (dict(strategy="pipeline"), "is not one of"),
        (dict(strategy="cfg", world_size=4), "cannot run on world_size 4"),
        (dict(strategy="cfg+sequence", world_size=2), "cannot run on world_size 2"),
        (dict(strategy="tensor", world_size=3), "heads 4 do not divide by 3"),
        (dict(strategy="sequence", world_size=3, heads=3, hidden=63), "tokens do not divide by 3"),
    ],
)
def test_settings_that_cannot_run_are_refused(changes: dict[str, Any], message: str) -> None:
    with pytest.raises(BadSettings, match=message):
        DiTSettings(**{**TINY, **changes}).checked()


def test_the_shipped_settings_load(tmp_path: Path) -> None:
    settings = DiTSettings.read(HERE / "parallel_dit.yaml")
    assert (settings.strategy, settings.world_size) == ("none", 1)
    bad = tmp_path / "bad.yaml"
    bad.write_text("strategy: none\nworld_size: 1\nhiden: 3\n")
    with pytest.raises(BadSettings, match="unknown settings"):
        DiTSettings.read(bad)


def test_the_model_half_imports_nothing_from_the_runtime() -> None:
    tree = ast.parse((HERE / "parallel_dit_model.py").read_text())
    names = [a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names]
    names += [n.module or "" for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)]
    assert not [n for n in names if n.startswith("reactor_runtime")]


def test_the_manifest_downloads_nothing() -> None:
    manifest = yaml.safe_load((HERE / "reactor.yaml").read_text())
    assert manifest["$schema"] == "reactor/v2"
    assert manifest["build"]["runtime_env"]["HF_HUB_OFFLINE"] == "1"
    assert "weights_path" not in manifest["runtime"]


# -- the application half ---------------------------------------------------------


class FakeRunner:
    def __init__(self) -> None:
        self.inputs: list[DiTInput] = []
        self.resets = 0
        self.stopped = False
        self.healthy = True

    def generate(self, input: DiTInput) -> DiTResult:
        self.inputs.append(input)
        return DiTResult(np.zeros((2, 16, 16, 3), np.uint8))

    def reset(self) -> None:
        self.resets += 1

    def shutdown(self) -> None:
        self.stopped = True


def _app() -> tuple[ParallelDiT, list[Any]]:
    app = ParallelDiT()
    app.state = DiTState()
    app.settings = DiTSettings(strategy="cfg", world_size=2)
    app.engine = FakeRunner()
    app.elapsed = []
    sent: list[Any] = []

    async def send(message: Any) -> None:
        sent.append(message)

    app.send = send  # type: ignore[method-assign]
    app.output = SimpleNamespace(flush=lambda: None)  # type: ignore[assignment]
    return app, sent


def test_each_step_has_its_own_seed_and_the_prompt_picks_the_scene() -> None:
    app, _ = _app()
    first, second = asyncio.run(app.process_input()), asyncio.run(app.process_input())
    assert (first.seed, second.seed) == (1, 2)
    assert first.prompt_id == second.prompt_id != 0
    app.state.prompt = "a forest"
    assert asyncio.run(app.process_input()).prompt_id != first.prompt_id


def test_step_timing_is_sent_every_24_steps() -> None:
    app, sent = _app()
    for _ in range(TIMING_EVERY):
        result = app.generate(asyncio.run(app.process_input()))
        out = asyncio.run(app.process_output(StepOutcome(result=result, elapsed=0.05)))
        assert out is not None
    assert len(sent) == 1 and isinstance(sent[0], StepTiming)
    assert (sent[0].strategy, sent[0].gpus, sent[0].mean_ms) == ("cfg", 2, 50.0)


def test_a_failed_step_ends_the_session_and_is_not_counted() -> None:
    app, sent = _app()
    with pytest.raises(RuntimeError, match="rank 1"):
        asyncio.run(app.process_output(StepOutcome(error=RuntimeError("rank 1 crashed"), elapsed=0.01)))
    assert app.elapsed == [] and sent == []
    assert not app.engine.stopped


def test_a_session_end_resets_a_healthy_runner_and_replaces_a_broken_one(monkeypatch: pytest.MonkeyPatch) -> None:
    app, _ = _app()
    app.on_session_ended()
    assert app.engine.resets == 1
    broken = app.engine
    broken.healthy = False
    started: list[FakeRunner] = []

    def start() -> None:
        app.engine = FakeRunner()
        started.append(app.engine)

    monkeypatch.setattr(app, "_start_engine", start)
    app.on_session_ended()
    assert broken.stopped and broken.resets == 1
    assert started == [app.engine]
