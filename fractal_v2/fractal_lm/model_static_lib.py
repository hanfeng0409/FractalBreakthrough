"""F2: stateless IFS readout from a single globally shared operator library.

Design (confirmed 2026-08-27, see f2_static_operator_library_flowchart.png):
- No cross-position state at all: no state update, no write aggregation,
  no memory tokens, no chunk loop. Full-context causal attention (T1 style)
  does ALL sequence mixing.
- One global learnable library of M=n_ops head-wise pure matrices
  [M, H, d_head, d_head] shared by every block (H = d_model // 64, matching
  the MHA head count). Updated by ordinary gradient descent; scaled-
  orthogonal init with spectral norm ~0.9 per head matrix.
- Each position predicts its whole program in one shot: level_addr produces
  an L x H x M score matrix; softmax over M per (level, head).
- Readout iterates L=levels steps f <- sum_m alpha_{l,h,m} W_m^(h) f
  starting from f_0 = z (no entry projection) and reads only f_L
  (no depth weighting), followed by the out projection.
"""
from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F

from fractal_v2.fractal_lm.model_hybrid import HybridRMSNorm, HybridSwiGLU
from fractal_v2.fractal_lm.model_k16_l4_types import ModelK16L4Config
from fractal_v2.transformer_pp import TransformerPPBlock, _apply_rope, _rope_frequencies

__all__ = ("StaticLibMixer", "StaticLibBlock", "StaticLibNet")

LIBRARY_HEAD_DIM = 64
LIBRARY_INIT_GAIN = 0.9


class StaticLibMixer(nn.Module):
    def __init__(
        self,
        d_model: int,
        levels: int,
        n_ops: int,
        *,
        operator_library: nn.Parameter,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.levels = levels
        self.n_ops = n_ops
        if d_model % LIBRARY_HEAD_DIM != 0:
            raise ValueError("d_model must be divisible by 64")
        self.heads = d_model // LIBRARY_HEAD_DIM
        self.head_dim = LIBRARY_HEAD_DIM
        self.operator_library = operator_library

        self.wq = nn.Linear(d_model, d_model, bias=False)
        self.wk = nn.Linear(d_model, d_model, bias=False)
        self.wv = nn.Linear(d_model, d_model, bias=False)
        self.wo = nn.Linear(d_model, d_model, bias=False)
        self.level_addr = nn.Linear(
            d_model, levels * self.heads * n_ops, bias=False
        )
        self.out = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, seq_len, _ = x.shape
        q = self.wq(x).view(batch_size, seq_len, self.heads, self.head_dim).transpose(1, 2)
        k = self.wk(x).view(batch_size, seq_len, self.heads, self.head_dim).transpose(1, 2)
        v = self.wv(x).view(batch_size, seq_len, self.heads, self.head_dim).transpose(1, 2)
        cos, sin = _rope_frequencies(seq_len, self.head_dim, x.device)
        q = _apply_rope(q, cos, sin)
        k = _apply_rope(k, cos, sin)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        z = x + self.wo(y.transpose(1, 2).contiguous().view(batch_size, seq_len, self.d_model))

        f = z.view(batch_size, seq_len, self.heads, self.head_dim)
        alpha = (
            self.level_addr(z)
            .view(batch_size, seq_len, self.levels, self.heads, self.n_ops)
            .softmax(dim=-1)
        )
        for level in range(self.levels):
            applied = torch.einsum("mhij,bthj->btmhi", self.operator_library, f)
            f = torch.einsum("btmhi,bthm->bthi", applied, alpha[:, :, level])
        return self.out(f.reshape(batch_size, seq_len, self.d_model))


class StaticLibBlock(nn.Module):
    def __init__(self, config: ModelK16L4Config, operator_library: nn.Parameter) -> None:
        super().__init__()
        norm_cls = HybridRMSNorm if config.norm_type == "rmsnorm" else nn.LayerNorm
        self.ln1 = norm_cls(config.d_model)
        self.mixer = StaticLibMixer(
            config.d_model, config.levels, config.n_ops, operator_library=operator_library
        )
        self.ln2 = norm_cls(config.d_model)
        if config.ffn_type == "swiglu":
            self.ffn = HybridSwiGLU(config.d_model)
        else:
            self.ffn = nn.Sequential(
                nn.Linear(config.d_model, 4 * config.d_model),
                nn.GELU(),
                nn.Linear(4 * config.d_model, config.d_model),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.mixer(self.ln1(x))
        return x + self.ffn(self.ln2(x))


class StaticLibNet(nn.Module):
    def __init__(self, config: ModelK16L4Config) -> None:
        super().__init__()
        self.config = config
        self.use_nested_compile_regions = False
        self.emb = nn.Embedding(config.vocab_size, config.d_model)
        if config.tie_word_embeddings:
            nn.init.normal_(self.emb.weight, mean=0.0, std=0.02)
        if config.d_model % LIBRARY_HEAD_DIM != 0:
            raise ValueError("d_model must be divisible by 64")
        heads = config.d_model // LIBRARY_HEAD_DIM
        library = torch.empty(config.n_ops, heads, LIBRARY_HEAD_DIM, LIBRARY_HEAD_DIM)
        for op in range(config.n_ops):
            for head in range(heads):
                nn.init.orthogonal_(library[op, head], gain=LIBRARY_INIT_GAIN)
        self.operator_library = nn.Parameter(library)
        intermediate_size = int(8 * config.d_model / 3)

        def is_transformer(index: int) -> bool:
            if config.block_pattern:
                return config.block_pattern[index % len(config.block_pattern)] == "t"
            return config.transformer_every > 0 and (index + 1) % config.transformer_every == 0

        self.blocks = nn.ModuleList(
            TransformerPPBlock(config.d_model, heads, LIBRARY_HEAD_DIM, intermediate_size)
            if is_transformer(index)
            else StaticLibBlock(config, self.operator_library)
            for index in range(config.layers)
        )
        final_norm_cls = HybridRMSNorm if config.norm_type == "rmsnorm" else nn.LayerNorm
        self.lnf = final_norm_cls(config.d_model)
        self.head = nn.Linear(config.d_model, config.vocab_size, bias=False)
        if config.tie_word_embeddings:
            self.head.weight = self.emb.weight
        self._init_weights()

    def _init_weights(self) -> None:
        residual_std = 0.02 / math.sqrt(2 * self.config.layers)
        for block in self.blocks:
            if isinstance(block, TransformerPPBlock):
                nn.init.normal_(block.attn.qkv.weight, mean=0.0, std=0.02)
                nn.init.normal_(block.attn.out.weight, mean=0.0, std=residual_std)
                nn.init.normal_(block.ffn.gate_proj.weight, mean=0.0, std=0.02)
                nn.init.normal_(block.ffn.up_proj.weight, mean=0.0, std=0.02)
                nn.init.normal_(block.ffn.down_proj.weight, mean=0.0, std=residual_std)
                continue
            nn.init.normal_(block.mixer.wq.weight, mean=0.0, std=0.02)
            nn.init.normal_(block.mixer.wk.weight, mean=0.0, std=0.02)
            nn.init.normal_(block.mixer.wv.weight, mean=0.0, std=0.02)
            nn.init.normal_(block.mixer.wo.weight, mean=0.0, std=residual_std)
            nn.init.normal_(block.mixer.level_addr.weight, mean=0.0, std=0.02)
            nn.init.normal_(block.mixer.out.weight, mean=0.0, std=residual_std)
            if isinstance(block.ffn, HybridSwiGLU):
                nn.init.normal_(block.ffn.w_gate.weight, mean=0.0, std=0.02)
                nn.init.normal_(block.ffn.w_up.weight, mean=0.0, std=0.02)
                nn.init.normal_(block.ffn.w_down.weight, mean=0.0, std=residual_std)
        if not self.config.tie_word_embeddings:
            nn.init.normal_(self.head.weight, mean=0.0, std=0.02)

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        x = self.emb(token_ids)
        for block in self.blocks:
            if self.use_nested_compile_regions:
                x = torch.compiler.nested_compile_region(block)(x)
            else:
                x = block(x)
        return self.head(self.lnf(x))
