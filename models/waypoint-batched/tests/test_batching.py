"""Check the batched engine against world_engine's own, where world_engine is installed.

The KV cache check runs on the CPU. The engine checks need a GPU and the
weights folder, named by ``WAYPOINT_WEIGHTS``:

    WAYPOINT_WEIGHTS=./weights PYTHONPATH=. python -m pytest tests/test_batching.py -q

They take a few minutes, most of it compiling the engines.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
if not torch.cuda.is_available():
    # gemlite, the engine's int8 kernels, needs a GPU at import; the CPU check
    # quantizes nothing, so the engine sees it as absent.
    sys.modules.setdefault("gemlite", None)  # type: ignore[arg-type]
pytest.importorskip("world_engine")

from tensordict import TensorDict  # noqa: E402
from torch.nn.attention.flex_attention import _DEFAULT_SPARSE_BLOCK_SIZE as BLOCK  # noqa: E402
from world_engine import CtrlInput, WorldEngine  # noqa: E402
from world_engine.model.kv_cache import LayerKVCache  # noqa: E402

from waypoint_backend import BatchedEngine, RowLayerKVCache, _recompile  # noqa: E402
from waypoint_model import RowStep  # noqa: E402

# -- the per-row KV cache, on the CPU -------------------------------------------

TPF, FRAMES_IN_RING, HEADS, DIM = BLOCK, 8, 2, 8
ROWS, FRAMES = 3, 30


def _pos(frame: int) -> TensorDict:
    return TensorDict({"f_pos": torch.full((1, TPF), frame)}, batch_size=[1, TPF])


def _layer(dilation: int) -> LayerKVCache:
    return LayerKVCache(1, HEADS, FRAMES_IN_RING * TPF, DIM, torch.float32, TPF, dilation)


@pytest.mark.parametrize("seed", range(5))
@pytest.mark.parametrize("dilation", [1, 2])
def test_each_row_matches_its_own_upstream_cache(dilation: int, seed: int) -> None:
    """Every row matches an upstream cache fed only that row's frames since its last reset."""
    rng = torch.Generator().manual_seed(seed)
    batched = RowLayerKVCache(_layer(dilation), ROWS)
    reference = [_layer(dilation) for _ in range(ROWS)]
    ring = slice(0, batched.L)
    for frame in range(FRAMES):
        for row in range(ROWS):
            if frame > 0 and torch.rand((), generator=rng) < 0.15:
                batched.reset_row(row)
                reference[row] = _layer(dilation)
        active = torch.rand(ROWS, generator=rng) < 0.7
        kv = torch.randn(2, ROWS, HEADS, TPF, DIM, generator=rng)
        for frozen in (True, False):
            k, v, mask = batched.upsert(kv, _pos(frame), frozen, active)
            assert mask is not None
            dense = mask.to_dense()
            for row in torch.nonzero(active).flatten().tolist():
                uk, uv, umask = reference[row].upsert(kv[:, row : row + 1], _pos(frame), frozen)
                where = f"row {row}, frame {frame}, frozen={frozen}"
                assert torch.equal(k[row], uk[0]), f"keys differ: {where}"
                assert torch.equal(v[row], uv[0]), f"values differ: {where}"
                assert torch.equal(dense[row, 0], umask.to_dense()[0, 0]), f"masks differ: {where}"
        for row in range(ROWS):
            assert torch.equal(batched.kv[:, row, :, ring], reference[row].kv[:, 0, :, ring]), f"ring, row {row}"
            assert torch.equal(batched.written[row], reference[row].written), f"written, row {row}"


# -- the engine, on a GPU --------------------------------------------------------

WEIGHTS = os.environ.get("WAYPOINT_WEIGHTS")
gpu = pytest.mark.skipif(not (torch.cuda.is_available() and WEIGHTS), reason="needs a GPU and WAYPOINT_WEIGHTS")
STEPS = 12  # within the local window, before the dense attention starts


def _seed(phase: float) -> np.ndarray:
    y, x = np.mgrid[0:720, 0:1280].astype(np.float32)
    rgb = [
        127 + 120 * np.sin(x / 90 + phase),
        127 + 120 * np.sin(y / 70 + 2 * phase),
        127 + 120 * np.sin((x + y) / 130 + 3 * phase),
    ]
    return np.stack(rgb, -1).astype(np.uint8)


def _controls(k: int) -> RowStep:
    return RowStep(buttons=frozenset({87} if k % 3 else {65}), mouse=(0.05 * (k % 4), -0.03 * (k % 3)))


def _diff(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.abs(a.astype(np.int16) - b.astype(np.int16)).mean())


class Scripted(BatchedEngine):
    """The batched engine with chosen rows' noise given for the next step."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.next_noise: dict[int, torch.Tensor] = {}

    def _noise(self) -> torch.Tensor:
        x = super()._noise()
        for row, noise in self.next_noise.items():
            x[row] = noise
        return x


def _engine(rows: int) -> Scripted:
    weights = Path(WEIGHTS or "")
    return Scripted(weights, weights / "taehv1_5", rows=rows)


@gpu
def test_one_row_renders_what_the_upstream_engine_renders(monkeypatch: pytest.MonkeyPatch) -> None:
    weights = Path(WEIGHTS or "")
    single = WorldEngine(str(weights), device="cuda", model_config_overrides={"ae_uri": str(weights / "taehv1_5")})
    _recompile(single)
    gen = torch.Generator(device="cuda").manual_seed(1)
    noises = [torch.randn(single.frm_shape, device="cuda", dtype=single.dtype, generator=gen) for _ in range(STEPS)]
    queue = list(noises)
    real_randn = torch.randn
    frame_shape = single.frm_shape

    def scripted_randn(*args, **kwargs):
        # The engine's frame noise only: the compiler draws random tensors of its own.
        if queue and args and args[0] == frame_shape:
            return queue.pop(0)
        return real_randn(*args, **kwargs)

    monkeypatch.setattr(torch, "randn", scripted_randn)
    single.reset()
    single.append_frame(torch.from_numpy(np.repeat(_seed(0.0)[None], 4, axis=0)))
    reference = []
    for k in range(STEPS):
        step = _controls(k)
        ctrl = CtrlInput(button=set(step.buttons), mouse=step.mouse)
        reference.append(single.gen_frame(ctrl=ctrl).cpu().numpy())
    monkeypatch.undo()
    del single
    torch.cuda.empty_cache()

    batched = _engine(rows=1)
    batched.step({0: RowStep(seed=_seed(0.0))})
    rendered = []
    for k in range(STEPS + 1):
        batched.next_noise = {0: noises[k][0]} if k < STEPS else {}
        rendered.append(batched.step({0: _controls(k)})[0])
    # A step returns the frames of the row's previous step: first the seed as
    # the autoencoder renders it, then each generated frame one step late. The
    # batched graph rounds a few bfloat16 values differently from the engine's,
    # and the model compounds that from step to step: about 0.3 levels of 255
    # on the first frame and 3.5 on the twelfth. A world that sees the wrong
    # history or the wrong positions differs by tens of levels.
    diffs = [_diff(rendered[k + 1], reference[k]) for k in range(STEPS)]
    assert diffs[0] < 1.0 and max(diffs) < 6.0, diffs
    del batched
    torch.cuda.empty_cache()


@gpu
def test_worlds_in_one_batch_stay_apart() -> None:
    engine = _engine(rows=4)
    gen = torch.Generator(device="cuda").manual_seed(3)
    seed_a, seed_b = _seed(0.0), _seed(2.0)
    late_seed_frames = []
    for tick in range(30):
        if tick == 0:
            work = {0: RowStep(seed=seed_a), 1: RowStep(seed=seed_a), 2: RowStep(seed=seed_b)}
        else:
            work = {0: _controls(tick), 1: _controls(tick), 2: RowStep(buttons=frozenset({83}), mouse=(-0.1, 0.1))}
            work[3] = RowStep(seed=seed_a) if tick == 3 else _controls(tick)
        noise = torch.randn(engine._shape[1:], device="cuda", dtype=engine.engine.dtype, generator=gen)
        engine.next_noise = {0: noise, 1: noise}
        out = engine.step(work)
        # Twins: the same world, noise and controls in two rows of one batch.
        assert np.array_equal(out[0], out[1]), f"twin rows differ at tick {tick}"
        if 3 <= tick <= 8:
            late_seed_frames.append(np.array_equal(out[3], np.repeat(seed_a[None], 4, axis=0)))
    assert _diff(out[0], out[2]) > 10, "another world in the same batch renders the same frames"
    # Seeded at tick 3, row 3 shows its seed until tick 8, the next frame its
    # world's long-range memory keeps.
    assert engine.seed_period == 8 and late_seed_frames == [True] * 6
    assert engine.engine.kv_cache.layers[0].dense or engine.engine.kv_cache.layers[-1].dense


@gpu
@torch.inference_mode()
def test_dense_local_attention_matches_the_masked_attention() -> None:
    engine = _engine(rows=4)
    engine.step({row: RowStep(seed=_seed(float(row))) for row in range(4)})
    for tick in range(24):
        engine.step({row: _controls(tick + row) for row in range(4)})
    e = engine.engine
    saved = [(layer.kv.clone(), layer.written.clone()) for layer in e.kv_cache.layers]

    def denoise(dense: bool) -> torch.Tensor:
        for layer, (kv, written) in zip(e.kv_cache.layers, saved):
            layer.kv.copy_(kv)
            layer.written.copy_(written)
        e.kv_cache.set_dense(dense)
        e.kv_cache.active.fill_(True)
        noise = torch.randn(
            engine._shape, device="cuda", dtype=e.dtype, generator=torch.Generator("cuda").manual_seed(2)
        )
        return e._denoise_pass(noise, engine._ctx, e.kv_cache).clone().float()

    flex, flex_again, dense = denoise(False), denoise(False), denoise(True)
    assert torch.equal(flex, flex_again)
    assert float((dense - flex).norm() / flex.norm()) < 0.02
