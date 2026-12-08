"""Test Waypoint's halves, its model server, and its weights folder without a GPU, the weights, or world_engine."""

from __future__ import annotations

import ast
import asyncio
import hashlib
import io
import re
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import yaml
from PIL import Image
from reactor_runtime import ApplicationError, CommandError, StepOutcome, UploadedFile
from reactor_runtime.core import HealthStatus
from reactor_runtime.model_server import ResetRequired, ServerRequest

import prepare_weights
import waypoint_model
import waypoint_server
from waypoint import Waypoint
from waypoint_assets import PREPARE, MissingWeights, WaypointWeights
from waypoint_model import MissingEngine, NotSeeded, RowStep, WaypointInput, WaypointModel, WaypointResult
from waypoint_server import WaypointServer
from waypoint_types import WaypointState, WaypointStatus

HERE = Path(__file__).resolve().parents[1]
SEED = np.zeros((720, 1280, 3), np.uint8)


def _input(seed_id: int, seed: np.ndarray | None = None, buttons: frozenset[int] = frozenset()) -> WaypointInput:
    return WaypointInput(buttons, (0.0, 0.0), 0, seed, seed_id)


# -- the application half -------------------------------------------------------


class FakeClient:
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
    app.engine = FakeClient()  # type: ignore[assignment]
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
    asyncio.run(app.process_output(StepOutcome(result=result, elapsed=0.05)))
    assert asyncio.run(app.process_input()).seed is None


def test_the_step_sends_four_frames_tagged_with_the_step() -> None:
    app, sent = _app()
    app.state._seed, app.state._seed_id = SEED, 1
    result = app.generate(asyncio.run(app.process_input()))
    out = asyncio.run(app.process_output(StepOutcome(result=result, elapsed=0.05)))
    assert out is not None
    assert [type(m) for m in sent] == [WaypointStatus]  # step 0 reports progress


def test_generate_passes_its_input_and_nothing_else() -> None:
    app, _ = _app()
    x = WaypointInput(frozenset({1}), (0.5, 0.0), 1, None, 4)
    app.generate(x)
    assert app.engine.inputs == [x]


def test_a_session_starts_and_ends_on_an_empty_row() -> None:
    app, _ = _app()
    asyncio.run(app.on_session_started())
    assert app.engine.resets == 1
    app.last_index = 5
    asyncio.run(app.on_session_ended())
    assert app.engine.resets == 2 and app.last_index == -1


def test_a_dropped_world_starts_again_from_the_seed() -> None:
    app, _ = _app()
    app.state._seed, app.state._seed_id, app.state._applied_seed_id = SEED, 1, 1
    out = asyncio.run(app.process_output(StepOutcome(error=ResetRequired("reset"), elapsed=0.01)))
    assert out is None and app.engine.resets == 1
    assert asyncio.run(app.process_input()).seed is SEED


def test_a_model_error_ends_the_session_and_is_not_counted() -> None:
    app, _ = _app()
    app.last_index = 3
    with pytest.raises(NotSeeded):
        asyncio.run(app.process_output(StepOutcome(error=NotSeeded("x"), elapsed=0.01)))
    assert app.last_index == 3


def test_set_image_fits_the_upload_into_the_seed_and_broadcasts() -> None:
    app, sent = _app()
    status = asyncio.run(app.set_image(UploadedFile(name="a.png", mime_type="image/png", data=_png())))
    assert app.state._seed is not None and app.state._seed.shape == (720, 1280, 3)
    assert status.has_image and sent == [status]


def test_reset_starts_the_world_again_from_the_seed_and_broadcasts() -> None:
    app, sent = _app()
    app.state._seed, app.state._seed_id, app.state._applied_seed_id = SEED, 1, 1
    app.last_index = 7
    status = asyncio.run(app.reset())
    assert app.engine.resets == 1
    assert app.state._applied_seed_id is None and app.last_index == -1
    assert sent == [status]
    assert asyncio.run(app.process_input()).seed is SEED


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


class FakeBatchedEngine:
    """Stands in for the batched engine: records each step's work and returns each row's frames."""

    def __init__(self, checkpoint: Path, autoencoder: Path, rows: int, **kwargs: Any) -> None:
        self.checkpoint, self.autoencoder, self.rows, self.kwargs = checkpoint, autoencoder, rows, kwargs
        self.steps: list[dict[int, RowStep]] = []
        self.resets: list[int] = []
        self.warmed = 0

    def step(self, work: dict[int, RowStep]) -> dict[int, np.ndarray]:
        self.steps.append(work)
        return {row: np.full((4, 720, 1280, 3), row, np.uint8) for row in work}

    def reset_row(self, row: int) -> None:
        self.resets.append(row)

    def warmup(self, steps: int) -> None:
        self.warmed = steps


@pytest.fixture
def fake_backend(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(waypoint_model, "_backend", lambda: FakeBatchedEngine)


def _weights(root: Path) -> Path:
    (root / "taehv1_5").mkdir(parents=True)
    for path in ("config.yaml", "model.safetensors", "taehv1_5/taehv1_5.pth"):
        (root / path).write_bytes(b"x")
    return root


def _model(root: Path, rows: int = 4) -> WaypointModel:
    model = WaypointModel()
    model.load(HERE / "config.yml", _weights(root), rows=rows)
    return model


def test_the_model_half_imports_nothing_from_the_runtime() -> None:
    for name in ("waypoint_model.py", "waypoint_backend.py"):
        tree = ast.parse((HERE / name).read_text())
        names = [a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names]
        names += [n.module or "" for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)]
        assert not [n for n in names if n.startswith("reactor_runtime")], name


def test_the_engine_reads_every_file_from_the_weights_folder(fake_backend: None, tmp_path: Path) -> None:
    model = _model(tmp_path, rows=3)
    assert (model.engine.checkpoint, model.engine.autoencoder) == (tmp_path, tmp_path / "taehv1_5")
    assert model.engine.rows == model.rows == 3
    assert model.engine.warmed == 24


def test_the_rows_that_ask_step_together_in_one_engine_step(fake_backend: None, tmp_path: Path) -> None:
    model = _model(tmp_path)
    model.generate({0: _input(1, SEED), 2: _input(1, SEED)})
    out = model.generate({0: _input(1, buttons=frozenset({87})), 2: _input(1)})
    assert len(model.engine.steps) == 2
    assert sorted(model.engine.steps[1]) == [0, 2]
    assert model.engine.steps[1][0].buttons == frozenset({87}) and model.engine.steps[1][0].seed is None
    assert out[0].frames[0, 0, 0, 0] == 0 and out[2].frames[0, 0, 0, 0] == 2
    assert (out[0].index, out[2].index) == (1, 1)


def test_a_new_seed_starts_a_world_once_per_row(fake_backend: None, tmp_path: Path) -> None:
    model = _model(tmp_path)
    first = model.generate({1: _input(1, SEED)})
    second = model.generate({1: _input(1)})
    assert model.engine.steps[0][1].seed is SEED and model.engine.steps[1][1].seed is None
    assert (first[1].index, second[1].index) == (0, 1)
    assert first[1].seed_id == second[1].seed_id == 1


def test_a_row_without_a_seed_fails_alone_and_the_others_step(fake_backend: None, tmp_path: Path) -> None:
    model = _model(tmp_path)
    out = model.generate({0: _input(1), 1: _input(1, SEED)})
    assert isinstance(out[0], NotSeeded)
    assert isinstance(out[1], WaypointResult)
    assert list(model.engine.steps[0]) == [1]


def test_a_step_where_every_row_fails_runs_no_engine_step(fake_backend: None, tmp_path: Path) -> None:
    model = _model(tmp_path)
    out = model.generate({0: _input(1)})
    assert isinstance(out[0], NotSeeded) and model.engine.steps == []


def test_reset_empties_one_row(fake_backend: None, tmp_path: Path) -> None:
    model = _model(tmp_path)
    model.generate({0: _input(1, SEED), 1: _input(1, SEED)})
    model.reset(0)
    assert model.engine.resets == [0]
    assert isinstance(model.generate({0: _input(1), 1: _input(1)})[0], NotSeeded)


# -- the model server -----------------------------------------------------------


def _server(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, max_batch: int = 4) -> WaypointServer:
    monkeypatch.setattr(waypoint_model, "_backend", lambda: FakeBatchedEngine)
    monkeypatch.setattr(waypoint_server, "get_weights_path", lambda: _weights(tmp_path))
    server = WaypointServer()
    server.max_batch = max_batch
    server.load(HERE / "config.yml")
    return server


def _request(slot: int, payload: WaypointInput) -> ServerRequest[WaypointInput]:
    return ServerRequest(slot=slot, generation=1, payload=payload)


def test_the_model_server_holds_one_row_per_request_a_step_takes(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    assert _server(monkeypatch, tmp_path, max_batch=3).model.rows == 3


def test_one_step_serves_every_waiting_session_in_order(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    server = _server(monkeypatch, tmp_path)
    for slot in (0, 1, 3):
        server.session_opened(slot, 1)
    out = server.step([_request(3, _input(1, SEED)), _request(0, _input(1, SEED)), _request(1, _input(1))])
    assert len(server.model.engine.steps) == 1
    assert isinstance(out[0], WaypointResult) and out[0].frames[0, 0, 0, 0] == 3
    assert isinstance(out[1], WaypointResult) and out[1].frames[0, 0, 0, 0] == 0
    assert isinstance(out[2], NotSeeded)


def test_opening_and_closing_a_slot_empties_its_row(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    server = _server(monkeypatch, tmp_path)
    server.session_opened(2, 1)
    server.step([_request(2, _input(1, SEED))])
    server.session_closed(2, 1)
    assert server.model.engine.resets == [2, 2]
    server.session_opened(2, 2)
    assert isinstance(server.step([_request(2, _input(1))])[0], NotSeeded)


def test_a_slot_beyond_the_batch_is_refused(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    server = _server(monkeypatch, tmp_path, max_batch=2)
    with pytest.raises(ValueError, match="max_batch"):
        server.session_opened(2, 1)
    server.session_closed(2, 1)  # a refused slot's close is a no-op


def test_an_engine_failure_latches_and_reports_unhealthy(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    server = _server(monkeypatch, tmp_path)
    server.session_opened(0, 1)

    def fail(work: dict[int, RowStep]) -> dict[int, np.ndarray]:
        raise RuntimeError("CUDA error")

    server.model.engine.step = fail
    assert server.health().status is HealthStatus.HEALTHY
    with pytest.raises(RuntimeError, match="CUDA"):
        server.step([_request(0, _input(1, SEED))])
    assert server.health().status is HealthStatus.UNHEALTHY
    with pytest.raises(RuntimeError, match="restarting"):
        server.step([_request(0, _input(1, SEED))])


def test_the_manifest_batches_one_row_per_session() -> None:
    manifest = yaml.safe_load((HERE / "reactor.yaml").read_text())
    assert manifest["runtime"]["model_server"]["import"] == "waypoint_server:WaypointServer"
    assert manifest["runtime"]["model_server"]["max_batch"] >= 2
    # The CLI sets the session count to max_batch, so every slot has a row.
    assert "count" not in manifest["model"]["resources"]["sessions"]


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


def test_prepare_weights_builds_the_folder_the_model_reads(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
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


def test_a_file_that_does_not_match_its_pin_is_refused(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    _fake_hub(monkeypatch, tmp_path)
    monkeypatch.setattr(prepare_weights, "FILES", [(r, n, f, "0" * 64) for r, n, f, _ in prepare_weights.FILES])
    with pytest.raises(ValueError, match="SHA-256"):
        prepare_weights.prepare(tmp_path / "weights")
    assert not (tmp_path / "weights" / "config.yaml").exists()


def test_an_image_without_world_engine_asks_for_a_rebuild(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delitem(sys.modules, "waypoint_backend", raising=False)
    monkeypatch.setitem(sys.modules, "world_engine", None)
    with pytest.raises(MissingEngine, match="rebuild"):
        waypoint_model._backend()


def test_a_missing_checkpoint_names_the_file_and_the_command(
    monkeypatch: pytest.MonkeyPatch, fake_backend: None, tmp_path: Path
) -> None:
    monkeypatch.setitem(sys.modules, "huggingface_hub", None)
    with pytest.raises(MissingWeights) as missing:
        WaypointModel().load(None, tmp_path, rows=4)
    assert "config.yaml" in str(missing.value)
    assert PREPARE in str(missing.value)
    assert list(tmp_path.iterdir()) == []
