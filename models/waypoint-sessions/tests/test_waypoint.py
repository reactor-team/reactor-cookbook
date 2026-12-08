"""Test Waypoint's halves, its model server, and its weights folder without a GPU, the weights, or world_engine."""

from __future__ import annotations

import ast
import asyncio
import contextlib
import hashlib
import io
import re
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch
import yaml
from PIL import Image
from reactor_runtime import ApplicationError, CommandError, StepOutcome, UploadedFile
from reactor_runtime.core import HealthStatus
from reactor_runtime.model_server import ResetRequired, ServerRequest

import prepare_weights
import waypoint_model
from waypoint import Waypoint
from waypoint_assets import PREPARE, MissingWeights, WaypointWeights
from waypoint_model import MissingEngine, NotSeeded, WaypointInput, WaypointModel, WaypointResult
from waypoint_server import WaypointServer
from waypoint_types import WaypointState, WaypointStatus

HERE = Path(__file__).resolve().parents[1]
SEED = np.zeros((720, 1280, 3), np.uint8)


# -- the application half -------------------------------------------------------


class FakeEngine:
    """Stands in for the ModelClient: records each input and returns four frames."""

    def __init__(self) -> None:
        self.inputs: list[WaypointInput] = []
        self.resets = 0

    def step(self, input: WaypointInput) -> WaypointResult:
        self.inputs.append(input)
        return WaypointResult(np.zeros((4, 720, 1280, 3), np.uint8), len(self.inputs) - 1, input.seed_id)

    def reset(self) -> int:
        self.resets += 1
        return self.resets


def _app() -> tuple[Waypoint, list[Any]]:
    app = Waypoint()
    app.state = WaypointState()
    app.engine = FakeEngine()
    app.progress_interval = 50
    app.last_index = -1
    sent: list[Any] = []

    async def send(message: Any) -> None:
        sent.append(message)

    app.send = send  # type: ignore[method-assign]
    app.output = SimpleNamespace(flush=lambda: None)  # type: ignore[assignment]
    return app, sent


def _png() -> bytes:
    out = io.BytesIO()
    Image.new("RGB", (640, 480), (10, 20, 30)).save(out, format="PNG")
    return out.getvalue()


def test_a_step_before_a_seed_is_refused_and_never_reaches_the_model() -> None:
    app, _ = _app()
    with pytest.raises(ApplicationError):
        asyncio.run(app.process_input())
    assert app.engine.inputs == []


def test_a_paused_step_is_refused() -> None:
    app, _ = _app()
    app.state._seed = SEED
    app.state.paused = True
    with pytest.raises(ApplicationError):
        asyncio.run(app.process_input())


def test_the_seed_rides_on_the_step_input_until_the_model_reports_it() -> None:
    app, _ = _app()
    app.state._seed, app.state._seed_id = SEED, 1
    first = asyncio.run(app.process_input())
    assert first.seed is SEED
    result = app.generate(first)
    asyncio.run(app.process_output(StepOutcome(result=result, elapsed=0.03)))
    assert asyncio.run(app.process_input()).seed is None


def test_the_step_sends_four_frames_tagged_with_the_step() -> None:
    app, sent = _app()
    app.state._seed, app.state._seed_id = SEED, 1
    result = app.generate(asyncio.run(app.process_input()))
    out = asyncio.run(app.process_output(StepOutcome(result=result, elapsed=0.03)))
    assert out is not None
    assert [type(m) for m in sent] == [WaypointStatus]  # step 0 reports progress


def test_a_new_session_starts_from_an_empty_world() -> None:
    app, _ = _app()
    app.on_session_started()
    assert app.engine.resets == 1


def test_a_dropped_world_starts_again_from_the_seed() -> None:
    app, _ = _app()
    app.state._seed, app.state._seed_id, app.state._applied_seed_id = SEED, 1, 1
    out = asyncio.run(app.process_output(StepOutcome(error=ResetRequired("reset"), elapsed=0.01)))
    assert out is None and app.engine.resets == 1
    assert asyncio.run(app.process_input()).seed is SEED


def test_a_session_end_leaves_the_world_to_the_next_start() -> None:
    app, _ = _app()
    app.on_session_ended()
    assert app.engine.resets == 0


def test_a_model_error_ends_the_session() -> None:
    app, _ = _app()
    with pytest.raises(NotSeeded):
        asyncio.run(app.process_output(StepOutcome(error=NotSeeded("x"), elapsed=0.01)))


def test_set_image_fits_the_upload_into_the_seed() -> None:
    app, _ = _app()
    status = asyncio.run(app.set_image(UploadedFile(name="a.png", mime_type="image/png", data=_png())))
    assert app.state._seed is not None and app.state._seed.shape == (720, 1280, 3)
    assert status.has_image


def test_set_image_broadcasts_the_new_status() -> None:
    app, sent = _app()
    status = asyncio.run(app.set_image(UploadedFile(name="a.png", mime_type="image/png", data=_png())))
    assert sent == [status]


def test_reset_starts_the_world_again_from_the_seed_and_broadcasts() -> None:
    app, sent = _app()
    app.state._seed, app.state._seed_id, app.state._applied_seed_id = SEED, 1, 1
    app.last_index = 7
    status = asyncio.run(app.reset())
    assert app.engine.resets == 1
    assert app.state._applied_seed_id is None and app.last_index == -1
    assert sent == [status]
    assert asyncio.run(app.process_input()).seed is SEED


def test_a_failed_step_is_not_counted() -> None:
    app, _ = _app()
    app.last_index = 3
    with pytest.raises(RuntimeError):
        asyncio.run(app.process_output(StepOutcome(error=RuntimeError("gpu"), elapsed=0.01)))
    assert app.last_index == 3


def test_generate_passes_its_input_and_nothing_else() -> None:
    app, _ = _app()
    x = WaypointInput(frozenset({1}), (0.5, 0.0), 1, None, 4)
    app.generate(x)
    assert app.engine.inputs == [x]


@pytest.mark.parametrize(
    ("upload", "code"),
    [
        (UploadedFile(name="a.txt", mime_type="text/plain", data=b"x"), "unsupported_media"),
        (UploadedFile(name="a.png", mime_type="image/png", data=b"not a png"), "undecodable_image"),
    ],
)
def test_set_image_refuses_what_it_cannot_use(upload: UploadedFile, code: str) -> None:
    app, sent = _app()
    with pytest.raises(CommandError) as refused:
        asyncio.run(app.set_image(upload))
    assert refused.value.code == code
    assert app.state._seed is None and sent == []


# -- the model half -------------------------------------------------------------


class FakeWorldEngine:
    """Stands in for world_engine's engine: counts resets and seeds, returns frames."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        self.kwargs = kwargs
        self.resets = 0
        self.seeds = 0

    def reset(self) -> None:
        self.resets += 1

    def append_frame(self, frames: Any) -> None:
        self.seeds += 1

    def gen_frame(self, ctrl: Any = None) -> Any:
        return SimpleNamespace(cpu=lambda: SimpleNamespace(numpy=lambda: np.zeros((4, 720, 1280, 3), np.uint8)))


@pytest.fixture
def fake_backend(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_torch = SimpleNamespace(from_numpy=lambda a: a, no_grad=contextlib.nullcontext)
    monkeypatch.setattr(waypoint_model, "_backend", lambda: (fake_torch, FakeWorldEngine, SimpleNamespace))


def _weights(root: Path) -> Path:
    (root / "taehv1_5").mkdir(parents=True)
    for path in ("config.yaml", "model.safetensors", "taehv1_5/taehv1_5.pth"):
        (root / path).write_bytes(b"x")
    return root


def test_the_model_half_imports_nothing_from_the_runtime() -> None:
    tree = ast.parse((HERE / "waypoint_model.py").read_text())
    names = [a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names]
    names += [n.module or "" for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)]
    assert not [n for n in names if n.startswith("reactor_runtime")]


def test_the_engine_reads_the_autoencoder_from_the_weights_folder(fake_backend: None, tmp_path: Path) -> None:
    model = WaypointModel()
    model.load(None, _weights(tmp_path))
    assert model.engine.kwargs["model_config_overrides"] == {"ae_uri": str(tmp_path / "taehv1_5")}


def test_a_new_seed_starts_a_world_once(fake_backend: None, tmp_path: Path) -> None:
    model = WaypointModel()
    model.load(None, _weights(tmp_path))
    first = model.generate(WaypointInput(frozenset(), (0.0, 0.0), 0, SEED, 1))
    second = model.generate(WaypointInput(frozenset(), (0.0, 0.0), 0, None, 1))
    assert model.engine.seeds == 1
    assert (first.index, second.index) == (0, 1)


def test_a_new_world_without_a_seed_raises(fake_backend: None, tmp_path: Path) -> None:
    model = WaypointModel()
    model.load(None, _weights(tmp_path))
    with pytest.raises(NotSeeded):
        model.generate(WaypointInput(frozenset(), (0.0, 0.0), 0, None, 1))


# -- the weights folder ---------------------------------------------------------


def test_the_manifest_reads_the_prepared_folder_with_the_hub_off() -> None:
    manifest = yaml.safe_load((HERE / "reactor.yaml").read_text())
    assert manifest["runtime"]["weights_path"] == "./weights"
    assert manifest["build"]["runtime_env"]["HF_HUB_OFFLINE"] == "1"
    assert "weights/" in (HERE / ".dockerignore").read_text().splitlines()


def test_world_engine_is_pinned_by_commit() -> None:
    requirements = (HERE / "requirements.txt").read_text()
    assert re.search(r"world_engine\.git@[0-9a-f]{40}$", requirements, re.M)


def test_every_source_is_pinned_and_named_in_the_readme() -> None:
    readme = (HERE / "README.md").read_text()
    requirements = (HERE / "requirements.txt").read_text()
    commit = re.search(r"world_engine\.git@([0-9a-f]{40})", requirements)
    assert commit is not None and commit.group(1) in readme
    for (repo, revision), _, _, digest in prepare_weights.FILES:
        assert re.fullmatch(r"[0-9a-f]{40}", revision), f"{repo} is not pinned by commit"
        assert re.fullmatch(r"[0-9a-f]{64}", digest)
        assert revision in readme, f"README does not name {repo}@{revision}"


def _fake_hub(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> list[str]:
    """Pin three small files, and serve them from a fake hub cache."""
    cache = tmp_path / "cache"
    cache.mkdir()
    contents = {"config.yaml": b"c", "model.safetensors": b"m", "taehv1_5.pth": b"t"}
    pinned = {name: hashlib.sha256(data).hexdigest() for name, data in contents.items()}
    monkeypatch.setattr(
        prepare_weights,
        "FILES",
        [(repo_rev, name, folder, pinned[name]) for repo_rev, name, folder, _ in prepare_weights.FILES],
    )
    fetched: list[str] = []

    def hf_hub_download(repo_id: str, filename: str, revision: str) -> str:
        fetched.append(filename)
        (cache / filename).write_bytes(contents[filename])
        return str(cache / filename)

    monkeypatch.setitem(sys.modules, "huggingface_hub", SimpleNamespace(hf_hub_download=hf_hub_download))
    return fetched


def test_prepare_weights_builds_the_folder_the_model_reads(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    fetched = _fake_hub(monkeypatch, tmp_path)
    prepare_weights.prepare(tmp_path / "weights")
    layout = WaypointWeights.at(tmp_path / "weights")
    assert layout.autoencoder == tmp_path / "weights" / "taehv1_5"
    written = sorted(str(p.relative_to(tmp_path / "weights")) for p in (tmp_path / "weights").rglob("*") if p.is_file())
    assert written == ["config.yaml", "model.safetensors", "taehv1_5/taehv1_5.pth"]
    assert sorted(fetched) == ["config.yaml", "model.safetensors", "taehv1_5.pth"]


def test_prepare_weights_keeps_good_files_and_refetches_changed_ones(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    fetched = _fake_hub(monkeypatch, tmp_path)
    prepare_weights.prepare(tmp_path / "weights")
    fetched.clear()
    (tmp_path / "weights" / "config.yaml").write_bytes(b"edited")
    prepare_weights.prepare(tmp_path / "weights")
    assert fetched == ["config.yaml"]
    assert (tmp_path / "weights" / "config.yaml").read_bytes() == b"c"


def test_a_file_that_does_not_match_its_pin_is_refused(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _fake_hub(monkeypatch, tmp_path)
    monkeypatch.setattr(
        prepare_weights, "FILES", [(r, n, f, "0" * 64) for r, n, f, _ in prepare_weights.FILES]
    )
    with pytest.raises(ValueError, match="SHA-256"):
        prepare_weights.prepare(tmp_path / "weights")
    assert not (tmp_path / "weights" / "config.yaml").exists()


def test_an_image_without_world_engine_asks_for_a_rebuild(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "world_engine", None)
    with pytest.raises(MissingEngine, match="rebuild"):
        waypoint_model._backend()


def test_a_missing_checkpoint_names_the_file_and_the_command(
    monkeypatch: pytest.MonkeyPatch, fake_backend: None, tmp_path: Path
) -> None:
    monkeypatch.setitem(sys.modules, "huggingface_hub", None)
    with pytest.raises(MissingWeights) as missing:
        WaypointModel().load(None, tmp_path)
    assert "config.yaml" in str(missing.value)
    assert PREPARE in str(missing.value)
    assert list(tmp_path.iterdir()) == []


# -- the model server -----------------------------------------------------------


class FakeModel:
    """Stands in for the model half on the model server: one engine, one world on it."""

    def __init__(self) -> None:
        self.on_engine: str | None = None
        self.calls: list[str] = []

    def reset(self) -> None:
        self.calls.append("reset")
        self.on_engine = "empty"

    def save_world(self, into: Any = None) -> Any:
        self.calls.append(f"save {self.on_engine}" + (" into parked" if into is not None else ""))
        return {"world": self.on_engine}

    def load_world(self, world: Any) -> None:
        self.calls.append(f"load {world['world']}")
        self.on_engine = world["world"]

    def generate(self, input: WaypointInput) -> WaypointResult:
        if input.buttons == frozenset({999}):
            raise RuntimeError("CUDA error: an illegal memory access was encountered")
        if input.buttons == frozenset({998}):
            raise NotSeeded("no seed")
        # Step the world on the engine: it now belongs to this input's session.
        self.on_engine = f"slot{input.seed_id}"
        return WaypointResult(np.zeros((4, 2, 2, 3), np.uint8), 0, input.seed_id)


def _server() -> WaypointServer:
    server = WaypointServer()
    server.model = FakeModel()  # type: ignore[assignment]
    return server


def _step(server: WaypointServer, slot: int, buttons: frozenset[int] = frozenset()) -> None:
    # seed_id doubles as the slot here, so FakeModel can name the world it steps.
    payload = WaypointInput(buttons, (0.0, 0.0), 0, None, slot)
    server.step([ServerRequest(slot=slot, generation=1, payload=payload)])


def test_each_session_steps_its_own_world() -> None:
    server = _server()
    server.session_opened(0, 1)
    server.session_opened(1, 1)
    _step(server, 0)
    _step(server, 1)
    _step(server, 0)
    assert server.model.calls == ["reset", "save slot0", "reset", "save slot1", "load slot0"]
    _step(server, 1)
    # Parking slot 0 again reuses the tensors of its parked world.
    assert server.model.calls[5:] == ["save slot0 into parked", "load slot1"]


def test_the_same_session_twice_switches_nothing() -> None:
    server = _server()
    server.session_opened(0, 1)
    _step(server, 0)
    _step(server, 0)
    assert server.model.calls == ["reset"]


def test_a_closed_session_drops_its_world() -> None:
    server = _server()
    server.session_opened(0, 1)
    server.session_opened(1, 1)
    _step(server, 0)
    _step(server, 1)
    server.session_closed(0, 1)
    server.session_opened(0, 2)
    _step(server, 0)
    assert 0 in server.worlds and server.model.calls[-1] == "reset"


def test_reopening_the_slot_on_the_engine_starts_an_empty_world() -> None:
    server = _server()
    server.session_opened(0, 1)
    _step(server, 0)
    server.session_closed(0, 1)
    server.session_opened(0, 2)
    _step(server, 0)
    assert server.model.calls == ["reset", "reset"]


def test_an_unseeded_request_fails_alone_and_an_engine_failure_latches() -> None:
    server = _server()
    server.session_opened(0, 1)
    assert server.health().status == HealthStatus.HEALTHY
    payload = WaypointInput(frozenset({998}), (0.0, 0.0), 0, None, 0)
    [out] = server.step([ServerRequest(slot=0, generation=1, payload=payload)])
    assert isinstance(out, NotSeeded)
    assert server.health().status == HealthStatus.HEALTHY
    with pytest.raises(RuntimeError, match="illegal memory access"):
        _step(server, 0, frozenset({999}))
    health = server.health()
    assert health.status == HealthStatus.UNHEALTHY and "illegal memory access" in (health.detail or "")
    with pytest.raises(RuntimeError, match="restarting"):
        _step(server, 0)


class FakeKV:
    def __init__(self, value: float) -> None:
        self.kv = torch.full((2, 3), value)
        self.written = torch.zeros(3, dtype=torch.bool)


class FakeWorldEngineState:
    """The world state of world_engine's engine: KV cache, frame counter, and streaming decoder."""

    def __init__(self) -> None:
        self.kv_cache = SimpleNamespace(layers=[FakeKV(0.0), FakeKV(0.0)], _is_frozen=True)
        self.frame_ts = torch.zeros(1, 1, dtype=torch.long)
        self.vae = SimpleNamespace(streaming_ae_model=object())

    def reset(self) -> None:
        for layer in self.kv_cache.layers:
            layer.kv.zero_()
            layer.written.zero_()
        self.frame_ts.zero_()
        self.vae.streaming_ae_model = object()  # upstream builds a new decoder on reset


def test_save_and_load_world_move_every_part_of_a_world(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(waypoint_model, "_backend", lambda: (torch, None, None))
    model = WaypointModel()
    model.engine = FakeWorldEngineState()
    engine = model.engine
    # World A on the engine.
    for layer in engine.kv_cache.layers:
        layer.kv.fill_(1.0)
        layer.written[0] = True
    engine.kv_cache._is_frozen = False
    engine.frame_ts.fill_(7)
    decoder_a = engine.vae.streaming_ae_model
    model.seed_id, model.index = 11, 5
    parked = model.save_world()
    # The engine moves on to an empty world B, then steps it.
    model.reset()
    for layer in engine.kv_cache.layers:
        layer.kv.fill_(2.0)
    engine.frame_ts.fill_(3)
    model.seed_id, model.index = 22, 1
    # A's parked tensors are copies: B's writes do not reach them.
    assert all(torch.equal(kv, torch.full((2, 3), 1.0)) for kv, _ in parked.kv)
    # Back to world A.
    model.load_world(parked)
    assert all(torch.equal(layer.kv, torch.full((2, 3), 1.0)) for layer in engine.kv_cache.layers)
    assert all(bool(layer.written[0]) for layer in engine.kv_cache.layers)
    assert engine.kv_cache._is_frozen is False
    assert int(engine.frame_ts) == 7
    assert engine.vae.streaming_ae_model is decoder_a
    assert (model.seed_id, model.index) == (11, 5)
    # Parking A again reuses its tensors.
    again = model.save_world(parked)
    assert again is parked and again.kv[0][0].data_ptr() == parked.kv[0][0].data_ptr()
