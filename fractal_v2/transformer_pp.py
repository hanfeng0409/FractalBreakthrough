from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F

from fractal_v2.fractal_lm.model_k16_l4_types import ModelK16L4Config

__all__ = (
    "RMSNorm",
    "TransformerPPBlock",
    "TransformerPPModel",
    "build_model",
    "transformer_parameter_count",
)


class RMSNorm(nn.Module):
    def __init__(self, d_model: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d_model))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dtype = x.dtype
        x_float = x.float()
        normed = x_float * torch.rsqrt(x_float.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (normed * self.weight.float()).to(dtype)


def _rope_frequencies(seq_len: int, head_dim: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    inv_freq = 1.0 / (10000.0 ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim))
    positions = torch.arange(seq_len, device=device, dtype=torch.float32)
    angles = torch.outer(positions, inv_freq)
    return angles.cos(), angles.sin()


def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x: [batch, heads, seq, head_dim]
    x_float = x.float()
    even = x_float[..., 0::2]
    odd = x_float[..., 1::2]
    cos = cos.unsqueeze(0).unsqueeze(0)
    sin = sin.unsqueeze(0).unsqueeze(0)
    rotated = torch.empty_like(x_float)
    rotated[..., 0::2] = even * cos - odd * sin
    rotated[..., 1::2] = even * sin + odd * cos
    return rotated.to(dtype=x.dtype)


class TransformerPPSelfAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int, head_dim: int) -> None:
        super().__init__()
        if d_model != n_heads * head_dim:
            raise ValueError("d_model must equal n_heads * head_dim")
        self.n_heads = n_heads
        self.head_dim = head_dim
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.out = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, seq_len, d_model = x.shape
        qkv = self.qkv(x).view(batch, seq_len, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        cos, sin = _rope_frequencies(seq_len, self.head_dim, x.device)
        q = _apply_rope(q, cos, sin)
        k = _apply_rope(k, cos, sin)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        y = y.transpose(1, 2).contiguous().view(batch, seq_len, d_model)
        return self.out(y)


class SwiGLU(nn.Module):
    def __init__(self, d_model: int, intermediate_size: int) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(d_model, intermediate_size, bias=False)
        self.up_proj = nn.Linear(d_model, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class TransformerPPBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, head_dim: int, intermediate_size: int) -> None:
        super().__init__()
        self.attn_norm = RMSNorm(d_model)
        self.attn = TransformerPPSelfAttention(d_model, n_heads, head_dim)
        self.ffn_norm = RMSNorm(d_model)
        self.ffn = SwiGLU(d_model, intermediate_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.attn_norm(x))
        return x + self.ffn(self.ffn_norm(x))


class TransformerPPModel(nn.Module):
    def __init__(self, config: ModelK16L4Config) -> None:
        super().__init__()
        self.config = config
        self.use_nested_compile_regions = False
        head_dim = 64
        if config.d_model % head_dim != 0:
            raise ValueError("transformer_pp requires d_model divisible by 64")
        n_heads = config.d_model // head_dim
        intermediate_size = int(8 * config.d_model / 3)
        self.emb = nn.Embedding(config.vocab_size, config.d_model)
        nn.init.normal_(self.emb.weight, mean=0.0, std=0.02)
        self.blocks = nn.ModuleList(
            TransformerPPBlock(config.d_model, n_heads, head_dim, intermediate_size)
            for _ in range(config.layers)
        )
        self.norm = RMSNorm(config.d_model)
        self._init_weights()

    def _init_weights(self) -> None:
        residual_std = 0.02 / math.sqrt(2 * self.config.layers)
        for block in self.blocks:
            nn.init.normal_(block.attn.qkv.weight, mean=0.0, std=0.02)
            nn.init.normal_(block.attn.out.weight, mean=0.0, std=residual_std)
            nn.init.normal_(block.ffn.gate_proj.weight, mean=0.0, std=0.02)
            nn.init.normal_(block.ffn.up_proj.weight, mean=0.0, std=0.02)
            nn.init.normal_(block.ffn.down_proj.weight, mean=0.0, std=residual_std)

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        x = self.emb(token_ids)
        for block in self.blocks:
            if self.use_nested_compile_regions:
                x = torch.compiler.nested_compile_region(block)(x)
            else:
                x = block(x)
        return F.linear(self.norm(x), self.emb.weight)


def transformer_parameter_count(vocab_size: int, d_model: int, layers: int) -> int:
    head_dim = 64
    if d_model % head_dim != 0:
        raise ValueError("transformer_pp requires d_model divisible by 64")
    intermediate_size = int(8 * d_model / 3)
    embeddings = vocab_size * d_model
    attention = 4 * d_model * d_model
    swiglu = 3 * d_model * intermediate_size
    norms = 2 * d_model
    final_norm = d_model
    return embeddings + layers * (attention + swiglu + norms) + final_norm


def build_model(config: ModelK16L4Config) -> nn.Module:
    if config.architecture == "ifs_orbit":
        from fractal_v2.fractal_lm.model_k16_l4 import IFSParamOrbitNet

        return IFSParamOrbitNet(config)
    if config.architecture == "transformer_pp":
        return TransformerPPModel(config)
    if config.architecture == "mamba_official":
        from fractal_v2.fractal_lm.model_mamba import MambaOfficialNet

        return MambaOfficialNet(config)
    if config.architecture == "ifs_orbit_hybrid":
        from fractal_v2.fractal_lm.model_hybrid import HybridChunkFractalNet

        return HybridChunkFractalNet(config)
    if config.architecture == "ifs_orbit_static_lib":
        from fractal_v2.fractal_lm.model_static_lib import StaticLibNet

        return StaticLibNet(config)
    raise ValueError(f"unsupported architecture {config.architecture}")
