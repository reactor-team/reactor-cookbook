"""Waypoint 1.5 on the GPU, several worlds per forward pass: the engine the model half calls.

``world_engine`` steps one world. :class:`BatchedEngine` keeps its weights,
its denoise and cache passes, and its autoencoder, and steps ``rows`` worlds in
one forward pass. Nothing here edits ``world_engine``'s modules: subclasses
take the place of the engine's own objects.

- :class:`RowKVCache` holds one row per world. Each row records which ring
  slots hold its own history, so a world that starts or resets sees only its
  own frames, and a step persists only the rows that asked for a frame.
- :class:`BatchedWorldModel` takes a batch. Every row is at the same frame of
  one shared clock, so the frame positions stay one tensor for the batch. They
  are rotary, so where on that clock a world started does not change what it
  sees.
- :class:`RowAttention` lets the local layers attend over their whole window
  with cuDNN, without a mask, once every world in the step has filled it.
  Until then they use the engine's masked flex attention. At this shape the
  dense kernel is about 2.4 times faster, and the frames agree to within
  kernel rounding.
- Each row has its own streaming autoencoder state, sharing the weights.

A step returns each row's frames from its previous step. They are decoded on a
side CUDA stream while the step's passes run, which keeps the autoencoder and
the copy to the host off the step's critical path.
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import einops as eo
import numpy as np
import torch
from tensordict import TensorDict
from torch import nn
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.nn.attention.flex_attention import _DEFAULT_SPARSE_BLOCK_SIZE, BlockMask, flex_attention
from world_engine import WorldEngine
from world_engine.model import world_model as upstream_model
from world_engine.model.kv_cache import LayerKVCache, StaticKVCache
from world_engine.model.nn import rms_norm
from world_engine.patch_model import MergedQKVAttn

from waypoint_model import RowStep

# Compile options for the denoise and cache passes. The engine's own options
# add max-autotune, whose flex-attention benchmarks fail on a batch larger than
# one; these keep the fusion and the CUDA graphs without the search.
PASS_OPTIONS = {"triton.cudagraphs": True}

# cuDNN first: at this shape it is the fastest dense kernel on a B200, and the
# others are slower than the masked flex attention they replace.
DENSE_BACKENDS = [
    SDPBackend.CUDNN_ATTENTION,
    SDPBackend.FLASH_ATTENTION,
    SDPBackend.EFFICIENT_ATTENTION,
    SDPBackend.MATH,
]


def _row_block_mask(tokens: int, capacity: int, written: torch.Tensor) -> BlockMask:
    """Return the attention mask of every row: each attends only to the slots it wrote.

    ``world_engine``'s ``make_block_mask`` with a batch dimension: *written* is
    ``[rows, capacity]``.
    """
    block = _DEFAULT_SPARSE_BLOCK_SIZE
    rows = written.size(0)
    q_blocks, kv_blocks = tokens // block, capacity // block
    block_any = written.view(rows, kv_blocks, block).any(-1)
    full = block_any[:, None, :].expand(rows, q_blocks, kv_blocks)
    full_num = full.sum(dim=-1, dtype=torch.int32)[:, None].contiguous()
    full_indices = full.argsort(dim=-1, descending=True, stable=True).to(torch.int32)[:, None]
    partial_num = torch.zeros((rows, 1, q_blocks), dtype=torch.int32, device=written.device)
    partial_indices = torch.zeros((rows, 1, q_blocks, kv_blocks), dtype=torch.int32, device=written.device)
    return BlockMask.from_kv_blocks(
        partial_num,
        partial_indices,
        full_num,
        full_indices.contiguous(),
        BLOCK_SIZE=block,
        mask_mod=None,
        seq_lengths=(tokens, capacity),
        compute_q_blocks=False,
    )


class RowLayerKVCache(nn.Module):
    """One layer's ring-buffer KV cache with one row per world, laid out as ``LayerKVCache``.

    Each row behaves as its own ``LayerKVCache`` would if it saw only that
    row's frames since its last reset: ``tests/test_batching.py`` checks it
    against one upstream cache per row.
    """

    def __init__(self, src: LayerKVCache, rows: int) -> None:
        super().__init__()
        self.tpf, self.L, self.capacity = src.tpf, src.L, src.capacity
        self.pinned_dilation, self.num_buckets = src.pinned_dilation, src.num_buckets
        _, _, heads, capacity, head_dim = src.kv.shape
        self.kv = nn.Buffer(torch.zeros(2, rows, heads, capacity, head_dim, dtype=src.kv.dtype), persistent=False)
        written = torch.zeros(rows, capacity, dtype=torch.bool)
        written[:, self.L :] = True
        self.written = nn.Buffer(written, persistent=False)
        self._mask_written = nn.Buffer(torch.empty_like(written), persistent=False)
        self.frame_offsets = nn.Buffer(src.frame_offsets.clone(), persistent=False)
        self.current_idx = nn.Buffer(src.current_idx.clone(), persistent=False)
        # Set while every row that steps holds a full ring (see RowKVCache.set_dense).
        self.dense = False

    def reset_row(self, row: int) -> None:
        self.kv[:, row].zero_()
        self.written[row].zero_()
        self.written[row, self.L :] = True

    def upsert(
        self, kv: torch.Tensor, pos_ids: TensorDict, is_frozen: bool, active: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, BlockMask | None]:
        """Take one frame for every row; persist it only for the *active* rows; return what the frame attends to."""
        tokens = self.tpf
        frame_idx = pos_ids["f_pos"][0, 0]
        bucket = (frame_idx + (self.pinned_dilation - 1)) // self.pinned_dilation
        ring_idx = self.frame_offsets + (bucket % self.num_buckets) * tokens
        keep = active[None, :, None, None, None]

        if self.dense:
            # The ring slot this frame replaces is the one the mask would hide,
            # so the frame takes that slot now and the ring alone is attended
            # to, whole and without a mask. Rows that do not step keep theirs.
            self.kv.index_copy_(3, ring_idx, torch.where(keep, kv, self.kv.index_select(3, ring_idx)))
            if not is_frozen:
                self.written[:, ring_idx] = self.written[:, ring_idx] | active[:, None]
            k, v = self.kv[:, :, :, : self.L].unbind(0)
            return k, v, None

        self.kv.index_copy_(3, self.current_idx, kv)
        write_step = frame_idx.remainder(self.pinned_dilation) == 0
        mask = self._mask_written
        mask.copy_(self.written)
        mask[:, ring_idx] = mask[:, ring_idx] & ~write_step
        block_mask = _row_block_mask(tokens, self.capacity, mask)

        if not is_frozen:
            dst = torch.where(write_step, ring_idx, self.current_idx)
            self.kv.index_copy_(3, dst, torch.where(keep, kv, self.kv.index_select(3, dst)))
            self.written[:, dst] = self.written[:, dst] | active[:, None]

        k, v = self.kv.unbind(0)
        return k, v, block_mask


class RowKVCache(nn.Module):
    """The engine's ``StaticKVCache`` with one row per world, and the rows a step persists."""

    def __init__(self, src: StaticKVCache, rows: int) -> None:
        super().__init__()
        self.layers = nn.ModuleList(RowLayerKVCache(layer, rows) for layer in src.layers)
        self.active = nn.Buffer(torch.zeros(rows, dtype=torch.bool), persistent=False)
        self._is_frozen = True

    def set_frozen(self, is_frozen: bool) -> None:
        self._is_frozen = is_frozen

    def set_dense(self, dense: bool) -> None:
        """Attend over the whole ring of every layer that keeps every frame, without a mask.

        Exact only while every row that steps has written its whole ring of
        those layers; :class:`BatchedEngine` tracks that.
        """
        for layer in self.layers:
            if layer.pinned_dilation == 1:
                layer.dense = dense

    def reset_row(self, row: int) -> None:
        for layer in self.layers:
            layer.reset_row(row)

    def upsert(
        self, k: torch.Tensor, v: torch.Tensor, pos_ids: TensorDict, layer: int
    ) -> tuple[torch.Tensor, torch.Tensor, BlockMask | None]:
        kv = torch.stack([k, v], dim=0)
        return self.layers[layer].upsert(kv, pos_ids, self._is_frozen, self.active)


class RowAttention(MergedQKVAttn):
    """The engine's attention layer, attending densely over a full ring the cache returns without a mask."""

    def forward(self, x, pos_ids, rope_angles, v1, kv_cache):  # type: ignore[override]
        q, k, v = self.qkv_proj(x).split((self.q_out, self.kv_out, self.kv_out), dim=-1)
        batch, tokens = x.shape[:2]
        q = q.reshape(batch, tokens, self.n_heads, self.d_head).transpose(1, 2)
        k = k.reshape(batch, tokens, self.n_kv_heads, self.d_head).transpose(1, 2)
        v = v.reshape(batch, tokens, self.n_kv_heads, self.d_head).transpose(1, 2)
        if self.value_residual:
            v1 = v if v1 is None else v1
            v = torch.lerp(v, v1.view_as(v), self.v_lamb)
        q, k = rms_norm(q), rms_norm(k)
        q, k = self.rope(q, rope_angles), self.rope(k, rope_angles)
        k, v, block_mask = kv_cache.upsert(k, v, pos_ids, self.layer_idx)
        if block_mask is None:
            with sdpa_kernel(DENSE_BACKENDS, set_priority=True):
                y = torch.nn.functional.scaled_dot_product_attention(q, k, v, enable_gqa=self.enable_gqa)
        else:
            y = flex_attention(q, k, v, block_mask=block_mask, enable_gqa=self.enable_gqa)
        if self.gated_attn:
            gates = torch.sigmoid(self.gate_proj(x[..., : self.n_heads]))
            y = y * gates.permute(0, 2, 1).unsqueeze(-1)
        y = y.transpose(1, 2).reshape(batch, tokens, -1)
        return self.out_proj(y), v1


class BatchedWorldModel(upstream_model.WorldModel):
    """The engine's transformer, taking every row at the frame of the shared clock."""

    def forward(  # type: ignore[override]
        self,
        x: torch.Tensor,
        sigma: torch.Tensor,
        frame_timestamp: torch.Tensor,
        frame_idx: torch.Tensor | None = None,
        prompt_emb: torch.Tensor | None = None,
        prompt_pad_mask: torch.Tensor | None = None,
        mouse: torch.Tensor | None = None,
        button: torch.Tensor | None = None,
        scroll: torch.Tensor | None = None,
        kv_cache: Any = None,
        ctrl_cond: bool | None = None,
        prompt_cond: bool | None = None,
    ) -> torch.Tensor:
        batch, n, channels, height, width = x.shape
        ph, pw = self.patch
        hp, wp = height // ph, width // pw
        self._t_pos_1f.copy_(frame_timestamp[0, 0].expand_as(self._t_pos_1f))
        frames = frame_timestamp if frame_idx is None else frame_idx
        pos_ids = TensorDict(
            {
                "f_pos": frames[0, 0].expand_as(self._t_pos_1f)[None],
                "t_pos": self._t_pos_1f[None],
                "y_pos": self._y_pos_1f[None],
                "x_pos": self._x_pos_1f[None],
            },
            batch_size=[1, self._t_pos_1f.numel()],
        )
        cond = self.denoise_step_emb(sigma)
        ctx = {
            "ctrl_emb": self.ctrl_emb(mouse, button, scroll),
            "prompt_emb": prompt_emb,
            "prompt_pad_mask": prompt_pad_mask,
        }
        d_model = self.unpatchify.in_features
        x = self.patchify(x.reshape(batch * n, channels, height, width))
        x = eo.rearrange(x.view(batch, n, d_model, hp, wp), "b n d hp wp -> b (n hp wp) d")
        x = self.transformer(x, pos_ids, cond, ctx, kv_cache)
        x = torch.nn.functional.silu(self.out_norm(x, cond))
        return eo.rearrange(
            self.unpatchify(x), "b (n hp wp) (c ph pw) -> b n c (hp ph) (wp pw)", n=n, hp=hp, wp=wp, ph=ph, pw=pw
        )


def _recompile(engine: WorldEngine) -> None:
    """Compile *engine*'s denoise and cache passes with :data:`PASS_OPTIONS`."""
    for name in ("_denoise_pass", "_cache_pass"):
        raw = getattr(WorldEngine, name).__wrapped__
        setattr(engine, name, torch.compile(raw.__get__(engine), fullgraph=True, dynamic=False, options=PASS_OPTIONS))


class BatchedEngine:
    """``rows`` Waypoint worlds on one GPU, every step one forward pass over all of them.

    Args:
        checkpoint: The folder that holds the checkpoint's ``config.yaml`` and
            ``model.safetensors``.
        autoencoder: The folder that holds the autoencoder the checkpoint names.
        rows: How many worlds a step holds.
        quant: The engine's quantization, or ``None`` for bfloat16.
        device: The GPU.
    """

    def __init__(
        self, checkpoint: Path, autoencoder: Path, rows: int, *, quant: str | None = None, device: str = "cuda"
    ) -> None:
        engine = WorldEngine(
            str(checkpoint), quant=quant, device=device, model_config_overrides={"ae_uri": str(autoencoder)}
        )
        if engine.prompt_encoder is not None:
            raise RuntimeError("the batched engine serves checkpoints without prompt conditioning")
        _recompile(engine)
        engine.model.__class__ = BatchedWorldModel
        for module in engine.model.modules():
            if isinstance(module, MergedQKVAttn):
                module.__class__ = RowAttention
        engine.kv_cache = RowKVCache(engine.kv_cache, rows).to(device=engine.device)
        self.engine = engine
        self.rows = rows
        self._vaes = [copy.copy(engine.vae) for _ in range(rows)]
        for vae in self._vaes:
            vae.reset()

        cfg, dtype = engine.model_cfg, engine.dtype
        _, _, channels, height, width = engine.frm_shape
        self._shape = (rows, 1, channels, height, width)
        with torch.device(engine.device):
            self._ctx = {
                "button": torch.zeros((rows, 1, cfg.n_buttons), dtype=dtype),
                "mouse": torch.zeros((rows, 1, 2), dtype=dtype),
                "scroll": torch.zeros((rows, 1, 1), dtype=dtype),
                "frame_timestamp": torch.zeros((rows, 1), dtype=torch.long),
                "frame_idx": torch.zeros((rows, 1), dtype=torch.long),
            }
        self._host = {key: torch.zeros_like(t, device="cpu").pin_memory() for key, t in self._ctx.items()}
        self._active = torch.zeros(rows, dtype=torch.bool).pin_memory()
        self._inputs_sent = torch.cuda.Event()
        self._staging: torch.Tensor | None = None
        self._side = torch.cuda.Stream(device=engine.device)

        # The shared clock. It goes back to 0 whenever no row holds a world.
        self.frame_ts = 0
        # The global layers keep one frame in seed_period of the shared clock.
        # A world starts on such a frame, as the engine's own worlds start on
        # frame 0, or its seed never reaches their memory.
        self.seed_period = max(layer.pinned_dilation for layer in engine.kv_cache.layers)
        # The local layers' window, in frames: a row's ring is full after this many.
        self.local_window = min(layer.num_buckets for layer in engine.kv_cache.layers if layer.pinned_dilation == 1)
        self._worlds: set[int] = set()  # rows that hold a world or wait for their seed's frame
        self._pending: dict[int, np.ndarray] = {}  # seeds waiting for a frame the global layers keep
        self._frames_written = [0] * rows
        # Each row's latent from its last step, and the event after which it is
        # complete, to be decoded on the row's next step.
        self._latents: dict[int, tuple[torch.Tensor, torch.cuda.Event]] = {}

    def reset_row(self, row: int) -> None:
        """Forget *row*'s world: its cache rows, its autoencoder state, and its frames not yet returned."""
        self.engine.kv_cache.reset_row(row)
        self._vaes[row].reset()
        self._pending.pop(row, None)
        self._latents.pop(row, None)
        self._frames_written[row] = 0
        self._worlds.discard(row)
        if not self._worlds:
            # The rotary positions are computed in float32, so a clock that
            # never stops loses precision; with no world to keep, it restarts.
            self.frame_ts = 0

    @torch.inference_mode()
    def step(self, work: dict[int, RowStep]) -> dict[int, np.ndarray]:
        """Step every row once; return the frames of each row in *work*, uint8 ``(4, H, W, 3)``.

        A row with a seed starts a new world from it on the next frame of the
        shared clock that is a multiple of ``seed_period``. Until then, and on
        that frame, its frames are the seed itself, and its controls are
        ignored. A row with controls generates its next frame and returns the
        frames its previous step generated. A row not in *work* is computed
        with the batch and left as it was.
        """
        engine, host = self.engine, self._host
        # The previous step's inputs leave the pinned buffers before they are reused.
        self._inputs_sent.synchronize()
        for key in ("button", "mouse", "scroll"):
            host[key].zero_()
        self._active.zero_()
        out: dict[int, np.ndarray] = {}
        seeds: dict[int, torch.Tensor] = {}
        aligned = self.frame_ts % self.seed_period == 0
        for row, item in work.items():
            if item.seed is not None:
                self.reset_row(row)
                self._pending[row] = item.seed
                self._worlds.add(row)
            if row in self._pending:
                seed = np.repeat(self._pending[row][None], 4, axis=0)
                out[row] = seed
                if aligned:
                    del self._pending[row]
                    seeds[row] = self._vaes[row].encode(torch.from_numpy(seed))
                    self._active[row] = True
                continue
            self._active[row] = True
            for button in item.buttons:
                host["button"][row, 0, button] = 1.0
            host["mouse"][row, 0, 0], host["mouse"][row, 0, 1] = item.mouse
            host["scroll"][row, 0, 0] = item.scroll_wheel
        host["frame_idx"].fill_(self.frame_ts)
        host["frame_timestamp"].fill_(self.frame_ts * engine.ts_mult)
        for key, tensor in self._ctx.items():
            tensor.copy_(host[key], non_blocking=True)
        engine.kv_cache.active.copy_(self._active, non_blocking=True)
        self._inputs_sent.record()
        stepping = [row for row in work if self._active[row]]
        engine.kv_cache.set_dense(all(self._frames_written[row] >= self.local_window for row in stepping))
        for row in stepping:
            self._frames_written[row] += 1

        x0 = engine._denoise_pass(self._noise(), self._ctx, engine.kv_cache).clone()
        for row, latent in seeds.items():
            x0[row, 0] = latent[0]
        engine._cache_pass(x0, self._ctx, engine.kv_cache)
        self.frame_ts += 1

        done = torch.cuda.Event()
        done.record()
        previous = {row: self._latents.pop(row) for row in stepping if row in self._latents}
        for row in stepping:
            self._latents[row] = (x0[row : row + 1, 0], done)
        if previous:
            with torch.cuda.stream(self._side):
                for latent, ready in previous.values():
                    self._side.wait_event(ready)
                    latent.record_stream(self._side)
                frames = torch.stack([self._vaes[row].decode(latent) for row, (latent, _) in previous.items()])
                out.update(zip(previous, self._to_host(frames), strict=True))
        return out

    def _noise(self) -> torch.Tensor:
        """The noise every row's frame is denoised from."""
        return torch.randn(self._shape, device=self.engine.device, dtype=self.engine.dtype)

    def _to_host(self, frames: torch.Tensor) -> list[np.ndarray]:
        """Copy *frames* out on the side stream through one reused pinned buffer, one array per world."""
        if self._staging is None or self._staging.shape[1:] != frames.shape[1:]:
            self._staging = torch.empty((self.rows, *frames.shape[1:]), dtype=frames.dtype).pin_memory()
        staging = self._staging[: frames.size(0)]
        staging.copy_(frames, non_blocking=True)
        self._side.synchronize()
        return [np.array(world) for world in staging.numpy()]

    def warmup(self, steps: int) -> None:
        """Run *steps* steps of every row so the compiled passes are built, then forget them."""
        idle = {row: RowStep() for row in range(self.rows)}
        for _ in range(steps):
            self.step(idle)
        for row in range(self.rows):
            self.reset_row(row)
