"""KataGo compact nested bottleneck transformer adapted to the Golden torus.

Trunk design follows KataGo's b5c192h3nbttfrs-fson-silu-rsnh at
https://github.com/lightvector/KataGo/tree/7c2d949c89872bcb040e8ee1189cd3193ee4a3bb.
This is a fresh architecture with GoCube's observation, conditioning and target
contract; it is NOT a loader for KataGo's planar weights or output heads.

KataGo license notice (upstream LICENSE):
Copyright 2025 David J Wu ("lightvector") and/or other authors of the content in this repository.
(See 'CONTRIBUTORS' file for a list of authors as well as other indirect contributors).

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and
associated documentation files (the "Software"), to deal in the Software without restriction,
including without limitation the rights to use, copy, modify, merge, publish, distribute,
sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or
substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT
NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND
NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM,
DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
"""
from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F

from .board_spec import BoardSpec
from .torus9_m137_5ch import KATAGO_NBT_ARCHITECTURE_ID, MultiValueGraphNet


_NBT_TRUNK = 192
_NBT_INNER = 96
_NBT_BLOCKS = 5
_NBT_DEPTH = 2
_NBT_HEADS = 3
_NBT_HEAD_DIM = 32
_NBT_FFN = 256
_NBT_EPS = 1e-6


def periodic_rope_tables(size: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Axial 2D RoPE on Z_size x Z_size with eight integer harmonics per axis.

    For coordinate p and harmonic k, R(p)=Rot(2*pi*k*p/size).
    R(p)^T R(q)=R(q-p) and R(p+size)=R(p); hence Q.K depends on torus
    displacement, never on the choice of coordinate origin, including seam
    crossings. Unlike rounding a planar geometric frequency schedule to the
    board period, fixed k=1..8 never collapses to k=0 on supported boards.
    The same channel pairs encode the same Fourier characters at every size.
    Conjugate frequencies and the even-size Nyquist frequency are valid real
    2D rotations; they require neither padding nor an ambiguous shortest path.
    """
    pair_count = _NBT_HEAD_DIM // 4
    coordinates = torch.arange(size, dtype=torch.long)
    harmonics = torch.arange(1, pair_count + 1, dtype=torch.long)
    residues = (coordinates.unsqueeze(-1) * harmonics).remainder(size)
    angles = residues.to(torch.float64) * (2.0 * math.pi / size)
    # Exact zeros at the origin and the Nyquist point (even boards).
    cos = angles.cos()
    sin = angles.sin().masked_fill(residues * 2 == size, 0.0)
    ids = torch.arange(size * size, dtype=torch.long)
    tables = []
    for axis in (cos, sin):
        tables.append(torch.cat((axis[ids // size], axis[ids % size]), dim=-1)
                      .repeat_interleave(2, dim=-1).to(torch.float32))
    return tables[0], tables[1]


def _rotate_pairs(x: torch.Tensor) -> torch.Tensor:
    even, odd = x.reshape(*x.shape[:-1], -1, 2).unbind(-1)
    return torch.stack((-odd, even), dim=-1).flatten(-2)


def _apply_periodic_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x is B,H,P,D; tables contain P,D. Only Q,K are rotated.
    rotated = x * cos + _rotate_pairs(x) * sin
    return rotated.to(dtype=x.dtype)


def _init_silu_projection(weight: torch.Tensor, scale: float) -> None:
    """KataGo's SiLU fan-in truncated-normal variance correction."""
    fan_in = math.prod(weight.shape[1:])
    std = scale * math.sqrt(2.0 / fan_in) / 0.87962566103423978
    nn.init.trunc_normal_(weight, std=std, a=-2.0 * std, b=2.0 * std)


class _FixedScaleSiluProjection(nn.Module):
    """Equivalent to fson's mask-free NormActConv with a 1x1 kernel.

    The surrounding trunk uses fixed-scale affine normalization, not BN/RMS.
    The inner attention and FFN use RMSNorm and rsnh uses a spatial RMSNorm
    instead of the final single BN. Gamma has upstream zero-centered
    parameterization, so the initial multiplicative factor is exactly one.
    """

    def __init__(self, width_in: int, width_out: int, scale: float):
        super().__init__()
        self.scale = scale
        self.gamma = nn.Parameter(torch.zeros(width_in))
        self.beta = nn.Parameter(torch.zeros(width_in))
        self.projection = nn.Linear(width_in, width_out, bias=False)
        _init_silu_projection(self.projection.weight, 1.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.projection(F.silu(x * ((1.0 + self.gamma) * self.scale) + self.beta))


class _NBTTransformerUnit(nn.Module):
    """RMSNorm pre-attention and pre-SwiGLU, each with its own residual."""

    def __init__(self):
        super().__init__()
        self.attention_norm = nn.RMSNorm(_NBT_INNER, eps=_NBT_EPS)
        self.q_proj = nn.Linear(_NBT_INNER, _NBT_INNER, bias=False)
        self.k_proj = nn.Linear(_NBT_INNER, _NBT_INNER, bias=False)
        self.v_proj = nn.Linear(_NBT_INNER, _NBT_INNER, bias=False)
        self.out_proj = nn.Linear(_NBT_INNER, _NBT_INNER, bias=False)
        self.ffn_norm = nn.RMSNorm(_NBT_INNER, eps=_NBT_EPS)
        self.ffn_linear1 = nn.Linear(_NBT_INNER, _NBT_FFN, bias=False)
        self.ffn_linear_gate = nn.Linear(_NBT_INNER, _NBT_FFN, bias=False)
        self.ffn_linear2 = nn.Linear(_NBT_FFN, _NBT_INNER, bias=False)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        b, p, _ = x.shape
        y = self.attention_norm(x)
        # Coalesced projections retain independent, biasless upstream weights.
        qkv = F.linear(y, torch.cat((self.q_proj.weight, self.k_proj.weight, self.v_proj.weight), dim=0))
        q, k, v = [t.reshape(b, p, _NBT_HEADS, _NBT_HEAD_DIM).transpose(1, 2)
                   for t in qkv.split(_NBT_INNER, dim=-1)]
        q = _apply_periodic_rope(q, cos, sin)
        k = _apply_periodic_rope(k, cos, sin)
        y = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0, is_causal=False)
        x = x + self.out_proj(y.transpose(1, 2).reshape(b, p, _NBT_INNER))
        y = self.ffn_norm(x)
        gate_weights = torch.cat((self.ffn_linear1.weight, self.ffn_linear_gate.weight), dim=0)
        first, gate = F.linear(y, gate_weights).split(_NBT_FFN, dim=-1)
        return x + self.ffn_linear2(F.silu(first) * gate)


class _NestedBottleneck(nn.Module):
    def __init__(self, index: int):
        super().__init__()
        self.entry = _FixedScaleSiluProjection(_NBT_TRUNK, _NBT_INNER, 1.0 / math.sqrt(index + 1))
        self.inner = nn.ModuleList(_NBTTransformerUnit() for _ in range(_NBT_DEPTH))
        self.exit = _FixedScaleSiluProjection(_NBT_INNER, _NBT_TRUNK, 1.0 / math.sqrt(1 + _NBT_DEPTH))

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        y = self.entry(x)
        for unit in self.inner:
            y = unit(y, cos, sin)
        return x + self.exit(y)


class _SpatialRMSNorm(nn.Module):
    """Upstream -rsnh head boundary: normalize each sample over tokens AND channels."""

    def __init__(self, width: int):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(width))
        self.bias = nn.Parameter(torch.zeros(width))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mean_sq = x.square().mean(dim=(1, 2), keepdim=True)
        return (x * torch.rsqrt(mean_sq + _NBT_EPS)) * self.weight + self.bias


class KataGoNBT5Torus(MultiValueGraphNet):
    """NBT5 192/96, 3 attention heads of 32, shared geometry-independent V5 heads.

    A BoardSpec supplies one square board and one komi per forward context.
    Size/komi features and coordinate tables are recomputed for each view and
    never stored in a checkpoint. All trainable state works at every size.
    """

    search_mode = "area-tail-all-komi-v1"

    def __init__(self, *, hidden: int, blocks: int, board: BoardSpec, inference_only: bool = False):
        if (hidden, blocks) != (_NBT_TRUNK, _NBT_BLOCKS):
            raise ValueError("KataGoNBT5Torus requires hidden=192 and blocks=5")
        super().__init__(hidden=hidden, blocks=1, board=board, inference_only=inference_only)
        self.architecture_id = KATAGO_NBT_ARCHITECTURE_ID
        self.blocks_count = _NBT_BLOCKS
        self.blocks = nn.ModuleList(_NestedBottleneck(index) for index in range(_NBT_BLOCKS))
        self.input_projection = nn.Conv2d(5, _NBT_TRUNK, kernel_size=3, padding=1,
                                         padding_mode="circular", bias=False)
        _init_silu_projection(self.input_projection.weight, 0.8)
        # Preserve GoCube's V5 initializer and global conditioning projections.
        self.output_norm = _SpatialRMSNorm(_NBT_TRUNK)
        cos, sin = periodic_rope_tables(board.width)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

    @property
    def architecture_config(self):
        cfg = super().architecture_config
        cfg["katago_nbt"] = {
            "upstream": "b5c192h3nbttfrs-fson-silu-rsnh",
            "upstream_commit": "7c2d949c89872bcb040e8ee1189cd3193ee4a3bb",
            "outer_blocks": _NBT_BLOCKS,
            "bottleneck_channels": _NBT_INNER,
            "transformer_units_per_block": _NBT_DEPTH,
            "attention_heads": _NBT_HEADS,
            "attention_head_dim": _NBT_HEAD_DIM,
            "ffn": {"kind": "SwiGLU", "channels": _NBT_FFN},
            "rope": "axial-fixed-periodic-harmonics-1-to-8",
            "input": "circular-3x3+V5-global-conditioning",
            "outer_norm": "fson-fixed-scale-affine",
            "inner_norm": "RMSNorm",
            "final_norm": "sample-spatial-RMSNorm",
            "activation": "SiLU",
            "output": "GoCube-V5-head-contract",
        }
        return cfg

    @torch.no_grad()
    def brier_rows(self, observation, direct_logits, area_logits, target):
        """Per-position diagnostics from the same forward pass as the supervised losses."""
        area = self.area_search_logits(observation, area_logits)
        direct_error = (direct_logits.softmax(1) - target).square().sum(1)
        area_error = (area.softmax(1) - target).square().sum(1)
        return {"brier_wdl": direct_error, "brier_area": area_error,
                "brier": direct_error if self.use_direct_wdl else area_error}

    def project_input(self, observation: torch.Tensor) -> torch.Tensor:
        if observation.ndim == 2:
            observation = observation.unsqueeze(0)
        if observation.ndim != 3 or tuple(observation.shape[1:]) != self.board.observation_shape:
            raise ValueError(f"Expected batched observations of shape {self.board.observation_shape}")
        b = observation.shape[0]
        x = self.input_projection(observation.reshape(b, 5, self.board.height, self.board.width))
        nodes = x.flatten(2).transpose(1, 2).contiguous()
        signed_bonus = observation[:, 2, :1] * (-self.board.komi / math.sqrt(self.board.point_count))
        return nodes + self.size_input(self.size_features) + self.komi_input(signed_bonus).unsqueeze(1)

    def encode(self, observation: torch.Tensor) -> torch.Tensor:
        nodes = self.project_input(observation)
        for block in self.blocks:
            nodes = block(nodes, self.rope_cos, self.rope_sin)
        return F.silu(self.output_norm(nodes))
