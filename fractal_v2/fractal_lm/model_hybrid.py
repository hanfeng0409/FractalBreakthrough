from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F
from typing_extensions import assert_never

from fractal_v2.fractal_lm.headwise_scan import (
    HeadwiseF1State,
    HeadwiseF1Updates,
    scan_f1_prefixes_headwise,
)
from fractal_v2.fractal_lm.model_k16_l4_types import ModelK16L4Config
from fractal_v2.transformer_pp import _apply_rope, _rope_frequencies

__all__ = (
    "HybridChunkMixer",
    "HybridChunkBlock",
    "HybridChunkFractalNet",
)


class HybridChunkMixer(nn.Module):
    def __init__(
        self,
        d_model: int,
        n_ops: int,
        levels: int,
        *,
        scan_chunk_size: int,
        operator_group_size: int | None,
        scan_heads: int,
        state_feedback: bool = True,
        chunk_state_update: str = "token_composed",
        direction_codebook: nn.Parameter | None = None,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_ops = n_ops
        self.levels = levels
        self.scan_chunk_size = scan_chunk_size
        self.operator_group_size = operator_group_size
        self.scan_heads = scan_heads
        if d_model % scan_heads != 0:
            raise ValueError("scan_heads must divide d_model")
        self.head_dimension = d_model // scan_heads
        self.state_feedback = state_feedback
        self.chunk_state_update = chunk_state_update
        self.direction_codebook = direction_codebook
        if self.direction_codebook is not None and chunk_state_update == "token_composed":
            raise ValueError("token_composed hybrid codebook is not supported")

        self.init_u = nn.Parameter(torch.randn(n_ops, d_model) * 0.1)
        self.init_logit_g = nn.Parameter(torch.zeros(n_ops))
        self.keys = nn.Parameter(torch.randn(n_ops, d_model) * 0.1)
        if chunk_state_update == "token_composed":
            self.addr_q = nn.Linear(d_model, d_model)
            self.dir_v = nn.Linear(d_model, d_model)
            self.gam_w = nn.Linear(d_model, n_ops)
            self.tau_w = nn.Linear(d_model, d_model)
        self.entry = nn.Linear(d_model, d_model)
        self.level_addr = nn.Linear(d_model, levels * n_ops)
        self.depth = nn.Linear(d_model, levels + 1)
        self.out = nn.Linear(d_model, d_model)

        self.memory_proj = nn.Linear(d_model, d_model, bias=False)
        open_memory = torch.randn(2 * n_ops, d_model) * 0.02
        if state_feedback:
            self.register_buffer("open_memory", open_memory)
        else:
            self.open_memory = nn.Parameter(open_memory)
        self.wq = nn.Linear(d_model, d_model, bias=False)
        self.wk = nn.Linear(d_model, d_model, bias=False)
        self.wv = nn.Linear(d_model, d_model, bias=False)
        self.wo = nn.Linear(d_model, d_model, bias=False)
        if chunk_state_update == "single":
            self.w_write = nn.Parameter(torch.randn(d_model) * 0.02)
            self.wk2 = nn.Linear(d_model, d_model, bias=False)
            self.wv2 = nn.Linear(d_model, d_model, bias=False)
            self.addr_q2 = nn.Linear(d_model, d_model)
            if self.direction_codebook is None:
                self.dir_v2 = nn.Linear(d_model, d_model)
            else:
                self.w_sel2 = nn.Linear(d_model, self.direction_codebook.shape[0])
            self.gam_w2 = nn.Linear(d_model, n_ops)
            self.tau_w2 = nn.Linear(d_model, d_model)
        elif chunk_state_update != "token_composed":
            raise ValueError(f"unsupported chunk_state_update {chunk_state_update}")

    def _memory_tokens(self, state: HeadwiseF1State, batch_size: int) -> torch.Tensor:
        if not self.state_feedback:
            return self.open_memory.unsqueeze(0).expand(batch_size, -1, -1)
        u = state.u.reshape(batch_size, self.n_ops, self.d_model)
        tau = state.tau.reshape(batch_size, self.n_ops, self.d_model)
        return torch.cat((self.memory_proj(u), self.memory_proj(tau)), dim=1)

    def _attention_chunk(self, x_chunk: torch.Tensor, memory: torch.Tensor) -> torch.Tensor:
        batch_size, chunk_length, _ = x_chunk.shape
        source = torch.cat((memory, x_chunk), dim=1)
        source_length = source.shape[1]
        q = self.wq(x_chunk).view(batch_size, chunk_length, self.scan_heads, self.head_dimension).transpose(1, 2)
        k = self.wk(source).view(batch_size, source_length, self.scan_heads, self.head_dimension).transpose(1, 2)
        v = self.wv(source).view(batch_size, source_length, self.scan_heads, self.head_dimension).transpose(1, 2)
        cos, sin = _rope_frequencies(chunk_length, self.head_dimension, x_chunk.device)
        q = _apply_rope(q, cos, sin)
        memory_length = memory.shape[1]
        k_mem = k[:, :, :memory_length]
        k_chunk = _apply_rope(k[:, :, memory_length:], cos, sin)
        k = torch.cat((k_mem, k_chunk), dim=2)
        mem_mask = torch.ones(chunk_length, memory_length, device=x_chunk.device, dtype=torch.bool)
        causal_mask = torch.ones(chunk_length, chunk_length, device=x_chunk.device, dtype=torch.bool).tril()
        mask = torch.cat((mem_mask, causal_mask), dim=1).view(1, 1, chunk_length, source_length)
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        y = y.transpose(1, 2).contiguous().view(batch_size, chunk_length, self.d_model)
        return x_chunk + self.wo(y)

    def _readout_parameters(self, z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        batch_size, chunk_length, _ = z.shape
        feature = self.entry(z)
        depth_weights = self.depth(z).softmax(dim=-1)
        level_addresses = (
            self.level_addr(z)
            .view(batch_size, chunk_length, self.levels, self.n_ops)
            .softmax(dim=-1)
        )
        return feature, depth_weights, level_addresses

    def _update_parameters(self, z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        keys_norm = F.normalize(self.keys, dim=-1)
        address = torch.softmax(self.addr_q(z) @ keys_norm.T / math.sqrt(self.d_model), dim=-1)
        direction = F.normalize(self.dir_v(z), dim=-1)
        gamma_weight = self.gam_w(z)
        tau_value = self.tau_w(z)
        return address, direction, gamma_weight, tau_value

    def _read_chunk(
        self,
        state: HeadwiseF1State,
        feature: torch.Tensor,
        depth_weights: torch.Tensor,
        level_addresses: torch.Tensor,
    ) -> torch.Tensor:
        batch_size, chunk_length, _ = feature.shape
        feature = feature.view(batch_size, chunk_length, self.scan_heads, self.head_dimension)
        u = state.u.unsqueeze(1)
        tau = state.tau.unsqueeze(1)
        gamma = state.logit_g.sigmoid().view(batch_size, 1, self.n_ops, 1, 1)
        read = depth_weights[..., :1].unsqueeze(-1) * feature
        for level in range(self.levels):
            feature_projection = (feature.unsqueeze(2) * u).sum(-1, keepdim=True)
            reflected_feature = feature.unsqueeze(2) - 2.0 * feature_projection * u
            transformed = gamma * reflected_feature + tau
            feature = (
                level_addresses[:, :, level].unsqueeze(-1).unsqueeze(-1) * transformed
            ).sum(dim=2)
            read = read + depth_weights[..., level + 1 : level + 2].unsqueeze(-1) * feature
        return read.reshape(batch_size, chunk_length, self.d_model)

    def _single_state_update(self, state: HeadwiseF1State, z: torch.Tensor) -> HeadwiseF1State:
        batch_size, chunk_length, _ = z.shape
        keys_norm = F.normalize(self.keys, dim=-1)
        q = self.w_write.view(1, 1, self.d_model).expand(batch_size, 1, -1)
        k = self.wk2(z)
        v = self.wv2(z)
        weights = torch.softmax(q @ k.transpose(1, 2) / math.sqrt(self.d_model), dim=-1)
        z_agg = weights @ v
        address_c = torch.softmax(self.addr_q2(z_agg) @ keys_norm.T / math.sqrt(self.d_model), dim=-1).squeeze(1)
        if self.direction_codebook is None:
            direction_c = F.normalize(self.dir_v2(z_agg), dim=-1).view(batch_size, self.scan_heads, self.head_dimension)
        else:
            selection = torch.softmax(self.w_sel2(z_agg), dim=-1)
            normalized_codebook = F.normalize(self.direction_codebook, dim=-1)
            direction_c = (selection @ normalized_codebook).squeeze(1).view(
                batch_size, self.scan_heads, self.head_dimension
            )
        gamma_c = self.gam_w2(z_agg).squeeze(1)
        tau_c = self.tau_w2(z_agg).view(batch_size, self.scan_heads, self.head_dimension)
        address = address_c.unsqueeze(-1).unsqueeze(-1)
        projection = (state.u * direction_c.unsqueeze(1)).sum(-1, keepdim=True)
        u = F.normalize(state.u - 2.0 * address * projection * direction_c.unsqueeze(1), dim=-1)
        logit_g = state.logit_g + address_c * gamma_c
        tau_address = address_c.unsqueeze(-1).unsqueeze(-1)
        tau = (1.0 - tau_address) * state.tau + tau_address * tau_c.unsqueeze(1)
        return HeadwiseF1State(u, logit_g, tau)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, sequence_length, _ = x.shape
        if sequence_length % self.scan_chunk_size != 0:
            raise ValueError("sequence length must be divisible by scan_chunk_size")
        chunks = x.view(batch_size, sequence_length // self.scan_chunk_size, self.scan_chunk_size, self.d_model)
        state = HeadwiseF1State(
            self.init_u.view(self.n_ops, self.scan_heads, self.head_dimension)
            .unsqueeze(0)
            .expand(batch_size, -1, -1, -1)
            .contiguous(),
            self.init_logit_g.unsqueeze(0).expand(batch_size, -1).contiguous(),
            torch.zeros(batch_size, self.n_ops, self.scan_heads, self.head_dimension, device=x.device, dtype=x.dtype),
        )
        outputs: list[torch.Tensor] = []
        for chunk_index in range(chunks.shape[1]):
            entry_state = state
            x_chunk = chunks[:, chunk_index]
            z = self._attention_chunk(x_chunk, self._memory_tokens(entry_state, batch_size))
            feature, depth_weights, level_addresses = self._readout_parameters(z)
            outputs.append(self._read_chunk(entry_state, feature, depth_weights, level_addresses))
            match self.chunk_state_update:
                case "token_composed":
                    address, direction, gamma_weight, tau_value = self._update_parameters(z)
                    prefixes = scan_f1_prefixes_headwise(
                        entry_state,
                        HeadwiseF1Updates(
                            address,
                            direction.view(batch_size, self.scan_chunk_size, self.scan_heads, self.head_dimension),
                            gamma_weight,
                            tau_value.view(batch_size, self.scan_chunk_size, self.scan_heads, self.head_dimension),
                        ),
                        chunk_size=self.scan_chunk_size,
                        operator_group_size=self.operator_group_size,
                        algorithm="checkpointed_prefix_product",
                    )
                    state = prefixes.final_state
                case "single":
                    state = self._single_state_update(entry_state, z)
                case unreachable:
                    assert_never(unreachable)
        result = self.out(torch.cat(outputs, dim=1))
        if self.chunk_state_update == "single":
            # The last chunk update is intentionally discarded by the recurrent
            # semantics, and for chunk_size == sequence_length every single-update
            # parameter would otherwise be unused under DDP(find_unused=False).
            result = result + (state.u.sum() + state.logit_g.sum() + state.tau.sum()) * 0.0
        return result


class HybridRMSNorm(nn.Module):
    def __init__(self, d_model: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d_model))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dtype = x.dtype
        x_float = x.float()
        normed = x_float * torch.rsqrt(
            x_float.pow(2).mean(dim=-1, keepdim=True) + self.eps
        )
        return (normed * self.weight.float()).to(dtype)


class HybridSwiGLU(nn.Module):
    def __init__(self, d_model: int) -> None:
        super().__init__()
        intermediate_size = int(8 * d_model / 3)
        self.w_gate = nn.Linear(d_model, intermediate_size, bias=False)
        self.w_up = nn.Linear(d_model, intermediate_size, bias=False)
        self.w_down = nn.Linear(intermediate_size, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))


class HybridChunkBlock(nn.Module):
    def __init__(
        self,
        config: ModelK16L4Config,
        direction_codebook: nn.Parameter | None = None,
    ) -> None:
        super().__init__()
        norm_cls = HybridRMSNorm if config.norm_type == "rmsnorm" else nn.LayerNorm
        self.ln1 = norm_cls(config.d_model)
        self.mixer = HybridChunkMixer(
            config.d_model,
            config.n_ops,
            config.levels,
            scan_chunk_size=config.scan_chunk_size,
            operator_group_size=config.operator_group_size,
            scan_heads=config.scan_heads,
            state_feedback=config.state_feedback,
            chunk_state_update=config.chunk_state_update,
            direction_codebook=direction_codebook,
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


class HybridChunkFractalNet(nn.Module):
    def __init__(self, config: ModelK16L4Config) -> None:
        super().__init__()
        self.config = config
        self.use_nested_compile_regions = False
        self.emb = nn.Embedding(config.vocab_size, config.d_model)
        if config.tie_word_embeddings:
            nn.init.normal_(self.emb.weight, mean=0.0, std=0.02)
        if config.direction_codebook_size > 0:
            self.direction_codebook = nn.Parameter(
                torch.randn(config.direction_codebook_size, config.d_model) * 0.02
            )
        else:
            self.direction_codebook = None
        self.blocks = nn.ModuleList(
            HybridChunkBlock(config, self.direction_codebook)
            for _ in range(config.layers)
        )
        final_norm_cls = HybridRMSNorm if config.norm_type == "rmsnorm" else nn.LayerNorm
        self.lnf = final_norm_cls(config.d_model)
        self.head = nn.Linear(config.d_model, config.vocab_size)
        if config.tie_word_embeddings:
            self.head.weight = self.emb.weight

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        x = self.emb(token_ids)
        for block in self.blocks:
            if self.use_nested_compile_regions:
                x = torch.compiler.nested_compile_region(block)(x)
            else:
                x = block(x)
        return self.head(self.lnf(x))
