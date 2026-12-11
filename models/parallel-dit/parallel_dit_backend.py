"""The Parallel DiT network and the three ways it splits one step across GPUs.

Plain PyTorch. A small diffusion transformer (DiT) denoises a block of video
latent tokens with classifier-free guidance. Every rank builds the same weights
from a fixed seed, so the example needs no weight files, and every strategy
draws frames close to those of one GPU.

- CFG parallelism: the conditional and unconditional passes run on different
  ranks, and an all-gather joins the two predictions.
- Sequence parallelism: each rank holds a part of the tokens. Two all-to-alls
  around attention give each rank all the tokens for a part of the heads.
- Tensor parallelism: each rank holds a part of every weight matrix. An
  all-reduce after attention and after the MLP adds the partial outputs.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import nn

from parallel_dit_config import DiTSettings

WEIGHT_SEED = 7


# -- the collectives ------------------------------------------------------------


def seq_to_heads(t: torch.Tensor, group: dist.ProcessGroup) -> torch.Tensor:
    """[B, H, S/P, D] for this rank's tokens -> [B, H/P, S, D] for this rank's heads."""
    p = dist.get_world_size(group)
    send = [c.contiguous() for c in t.chunk(p, dim=1)]
    recv = [torch.empty_like(send[0]) for _ in range(p)]
    dist.all_to_all(recv, send, group=group)
    return torch.cat(recv, dim=2)


def heads_to_seq(t: torch.Tensor, group: dist.ProcessGroup) -> torch.Tensor:
    """[B, H/P, S, D] for this rank's heads -> [B, H, S/P, D] for this rank's tokens."""
    p = dist.get_world_size(group)
    send = [c.contiguous() for c in t.chunk(p, dim=2)]
    recv = [torch.empty_like(send[0]) for _ in range(p)]
    dist.all_to_all(recv, send, group=group)
    return torch.cat(recv, dim=1)


@dataclass
class Plan:
    """Which part of the step this rank computes, and the groups it talks to."""

    strategy: str
    cfg_index: int  # 0: conditional pass, 1: unconditional; with cfg_ways 1, both
    split_index: int  # this rank's part of the tokens or the weights
    split_ways: int
    cfg_group: dist.ProcessGroup | None  # the ranks that hold the other CFG pass
    split_group: dist.ProcessGroup | None  # the ranks that share the tokens or weights

    @property
    def sequence(self) -> bool:
        return self.strategy in ("sequence", "cfg+sequence")

    @property
    def tensor(self) -> bool:
        return self.strategy == "tensor"


def make_plan(settings: DiTSettings, rank: int) -> Plan:
    """Make the process groups for the strategy. Every rank calls this, in the same order."""
    cfg_ways, ways = settings.cfg_ways, settings.split_ways
    cfg_group = split_group = None
    if settings.world_size > 1:
        # Ranks r * ways .. r * ways + ways - 1 run CFG pass r and split its work.
        rows = [list(range(r * ways, (r + 1) * ways)) for r in range(cfg_ways)]
        cols = [list(range(c, settings.world_size, ways)) for c in range(ways)]
        row_groups = [dist.new_group(r) for r in rows]
        col_groups = [dist.new_group(c) for c in cols]
        if ways > 1:
            split_group = row_groups[rank // ways]
        if cfg_ways > 1:
            cfg_group = col_groups[rank % ways]
    return Plan(settings.strategy, rank // ways if cfg_ways > 1 else 0, rank % ways, ways, cfg_group, split_group)


# -- the network ----------------------------------------------------------------


class Block(nn.Module):
    """A DiT block: adaptive layer norm, self-attention, and an MLP."""

    def __init__(self, hidden: int, heads: int) -> None:
        super().__init__()
        self.heads = heads
        self.mod = nn.Linear(hidden, 2 * hidden)
        self.qkv = nn.Linear(hidden, 3 * hidden)
        self.proj = nn.Linear(hidden, hidden)
        self.fc1 = nn.Linear(hidden, 4 * hidden)
        self.fc2 = nn.Linear(4 * hidden, hidden)
        self.proj_bias = True  # tensor parallelism adds the bias once, after the all-reduce
        self.fc2_bias = True

    def shard(self, index: int, ways: int) -> None:
        """Keep only this rank's heads and hidden features: tensor parallelism."""
        hidden = self.proj.in_features
        per = hidden // ways
        keep = torch.cat([torch.arange(i * hidden + index * per, i * hidden + (index + 1) * per) for i in range(3)])
        with torch.no_grad():
            self.qkv = _linear(self.qkv.weight[keep], self.qkv.bias[keep])
            self.proj = _linear(self.proj.weight[:, index * per : (index + 1) * per], self.proj.bias)
            mlp = self.fc1.out_features // ways
            self.fc1 = _linear(self.fc1.weight[index * mlp : (index + 1) * mlp], self.fc1.bias[index * mlp : (index + 1) * mlp])
            self.fc2 = _linear(self.fc2.weight[:, index * mlp : (index + 1) * mlp], self.fc2.bias)
        self.heads //= ways

    def forward(self, x: torch.Tensor, c: torch.Tensor, plan: Plan) -> torch.Tensor:
        shift, scale = self.mod(F.silu(c)).chunk(2, dim=-1)
        h = F.layer_norm(x, x.shape[-1:]) * (1 + scale[:, None]) + shift[:, None]
        b, s, _ = h.shape
        q, k, v = self.qkv(h).view(b, s, 3, self.heads, -1).permute(2, 0, 3, 1, 4)
        if plan.sequence and plan.split_ways > 1:
            q, k, v = (seq_to_heads(t, plan.split_group) for t in (q, k, v))
            o = heads_to_seq(F.scaled_dot_product_attention(q, k, v), plan.split_group)
        else:
            o = F.scaled_dot_product_attention(q, k, v)
        x = x + self._reduce(self.proj, o.transpose(1, 2).reshape(b, s, -1), plan)
        h = F.layer_norm(x, x.shape[-1:])
        return x + self._reduce(self.fc2, F.gelu(self.fc1(h)), plan)

    @staticmethod
    def _reduce(layer: nn.Linear, h: torch.Tensor, plan: Plan) -> torch.Tensor:
        if not plan.tensor:
            return layer(h)
        partial = F.linear(h, layer.weight)
        dist.all_reduce(partial, group=plan.split_group)
        return partial + layer.bias


def _linear(weight: torch.Tensor, bias: torch.Tensor) -> nn.Linear:
    layer = nn.Linear(weight.shape[1], weight.shape[0])
    layer.weight = nn.Parameter(weight.clone(), requires_grad=False)
    layer.bias = nn.Parameter(bias.clone(), requires_grad=False)
    return layer


class DiT(nn.Module):
    """A diffusion transformer over frames x grid x grid latent tokens."""

    def __init__(self, s: DiTSettings) -> None:
        super().__init__()
        self.s = s
        self.embed = nn.Linear(s.channels, s.hidden)
        self.pos = nn.Parameter(torch.randn(s.tokens, s.hidden) * 0.02)
        self.time = nn.Linear(64, s.hidden)
        self.blocks = nn.ModuleList(Block(s.hidden, s.heads) for _ in range(s.layers))
        self.out = nn.Linear(s.hidden, s.channels)
        self.decode = nn.Linear(s.channels, s.patch * s.patch * 3)

    def velocity(self, z: torch.Tensor, t: float, cond: torch.Tensor, plan: Plan, part: slice) -> torch.Tensor:
        """The network's prediction for latent tokens z (this rank's part) at time t."""
        temb = _timestep(t, z.device, z.dtype)
        c = cond + self.time(temb)[None]
        x = self.embed(z) + self.pos[part][None]
        for block in self.blocks:
            x = block(x, c, plan)
        return self.out(F.layer_norm(x, x.shape[-1:]))


def build(s: DiTSettings, plan: Plan, device: str, dtype: torch.dtype) -> DiT:
    """Build the same weights on every rank, then keep this rank's slices."""
    gen_state = torch.random.get_rng_state()
    torch.manual_seed(WEIGHT_SEED)
    net = DiT(s)
    for m in net.modules():
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, std=1.0 / math.sqrt(m.in_features))
            nn.init.zeros_(m.bias)
    torch.random.set_rng_state(gen_state)
    if plan.tensor:
        for block in net.blocks:
            block.shard(plan.split_index, plan.split_ways)
    net.requires_grad_(False)
    return net.to(device=device, dtype=dtype).eval()


def _timestep(t: float, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    freqs = torch.exp(-math.log(10000.0) * torch.arange(32, device=device) / 32)
    angles = t * 1000.0 * freqs
    return torch.cat([angles.sin(), angles.cos()]).to(dtype)


def prompt_embedding(prompt_id: int, hidden: int, device: str, dtype: torch.dtype) -> torch.Tensor:
    """A fixed vector for each prompt id; id 0 is the empty prompt of the unconditional pass."""
    gen = torch.Generator().manual_seed(1_000_003 + prompt_id)
    return (torch.randn(hidden, generator=gen) * (0.0 if prompt_id == 0 else 1.0)).to(device, dtype)


@torch.inference_mode()
def generate_frames(
    net: DiT, plan: Plan, prompt_id: int, guidance: float, seed: int, device: str, dtype: torch.dtype
) -> np.ndarray | None:
    """Denoise one step's latents and decode them: uint8 (frames, H, W, 3) on rank 0 of each group, else None."""
    s = net.s
    gen = torch.Generator(device="cpu").manual_seed(seed)
    z = torch.randn(1, s.tokens, s.channels, generator=gen).to(device, dtype)
    part = slice(None)
    if plan.sequence and plan.split_ways > 1:
        per = s.tokens // plan.split_ways
        part = slice(plan.split_index * per, (plan.split_index + 1) * per)
        z = z[:, part].contiguous()
    cond = prompt_embedding(prompt_id, s.hidden, device, dtype)
    null = prompt_embedding(0, s.hidden, device, dtype)
    both = torch.stack([cond, null])  # row 0: conditional, row 1: unconditional
    dt = 1.0 / s.denoise_steps
    for i in range(s.denoise_steps):
        t = 1.0 - i * dt
        if plan.cfg_group is not None:
            mine = net.velocity(z, t, both[plan.cfg_index : plan.cfg_index + 1], plan, part)
            pair = [torch.empty_like(mine) for _ in range(2)]
            dist.all_gather(pair, mine, group=plan.cfg_group)
            v_cond, v_uncond = pair
        else:
            v = net.velocity(z.expand(2, -1, -1), t, both, plan, part)
            v_cond, v_uncond = v[0:1], v[1:2]
        z = z - dt * (v_uncond + guidance * (v_cond - v_uncond))
    if plan.cfg_index != 0:
        return None  # the ranks of the unconditional branch hold the same latents
    if plan.sequence and plan.split_ways > 1:
        parts = [torch.empty_like(z) for _ in range(plan.split_ways)]
        dist.all_gather(parts, z, group=plan.split_group)
        if plan.split_index != 0:
            return None
        z = torch.cat(parts, dim=1)
    elif plan.split_index != 0:
        return None
    rgb = torch.sigmoid(net.decode(z[0]).float())
    frames = rgb.view(s.frames, s.grid, s.grid, s.patch, s.patch, 3)
    frames = frames.permute(0, 1, 3, 2, 4, 5).reshape(s.frames, s.grid * s.patch, s.grid * s.patch, 3)
    return (frames * 255).round().to(torch.uint8).cpu().numpy()
