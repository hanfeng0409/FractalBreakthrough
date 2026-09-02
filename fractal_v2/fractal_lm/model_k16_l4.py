import math

import torch
from torch import nn
from torch.nn import functional
from typing_extensions import assert_never

from fractal_v2.fractal_lm.headwise_scan import (
    HeadwiseF1State,
    HeadwiseF1Updates,
    scan_f1_prefixes_headwise,
)
from fractal_v2.fractal_lm.model_k16_l4_types import (
    DEFAULT_CONFIG,
    DEFAULT_LEVELS,
    DEFAULT_N_OPS,
    Architecture,
    ChunkStateUpdate,
    FFNType,
    ModelK16L4Config,
    NormType,
    ScanAlgorithm,
    ScanMode,
    parameter_count,
)
from fractal_v2.fractal_lm.scan import (
    DEFAULT_CHUNK_SIZE,
    F1State,
    F1Updates,
    scan_f1_prefixes,
)
from fractal_v2.memory_trace import memory_trace

__all__ = (
    "DEFAULT_CONFIG",
    "IFSParamOrbitBlock",
    "IFSParamOrbitMixer",
    "IFSParamOrbitNet",
    "Architecture",
    "ChunkStateUpdate",
    "FFNType",
    "ModelK16L4Config",
    "NormType",
    "ScanAlgorithm",
    "ScanMode",
    "parameter_count",
)


class IFSParamOrbitMixer(nn.Module):
    def __init__(
        self,
        d_model: int,
        n_ops: int = DEFAULT_N_OPS,
        levels: int = DEFAULT_LEVELS,
        *,
        scan_chunk_size: int = DEFAULT_CHUNK_SIZE,
        operator_group_size: int | None = None,
        scan_mode: ScanMode = "dense",
        scan_heads: int = 1,
        scan_algorithm: ScanAlgorithm = "prefix_product",
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_ops = n_ops
        self.levels = levels
        self.scan_chunk_size = scan_chunk_size
        self.operator_group_size = operator_group_size
        self.scan_mode = scan_mode
        self.scan_heads = scan_heads
        self.scan_algorithm = scan_algorithm
        self.init_u = nn.Parameter(torch.randn(n_ops, d_model) * 0.1)
        self.init_logit_g = nn.Parameter(torch.zeros(n_ops))
        self.keys = nn.Parameter(torch.randn(n_ops, d_model) * 0.1)
        self.addr_q = nn.Linear(d_model, d_model)
        self.dir_v = nn.Linear(d_model, d_model)
        self.gam_w = nn.Linear(d_model, n_ops)
        self.tau_w = nn.Linear(d_model, d_model)
        self.entry = nn.Linear(d_model, d_model)
        self.level_addr = nn.Linear(d_model, levels * n_ops)
        self.depth = nn.Linear(d_model, levels + 1)
        self.out = nn.Linear(d_model, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, sequence_length, _ = x.shape
        keys_norm = functional.normalize(self.keys, dim=-1)
        address = torch.softmax(
            self.addr_q(x) @ keys_norm.T / math.sqrt(self.d_model),
            dim=-1,
        )
        direction = functional.normalize(self.dir_v(x), dim=-1)
        gamma_weight = self.gam_w(x)
        tau_value = self.tau_w(x)
        feature = self.entry(x)
        depth_weights = self.depth(x).softmax(dim=-1)
        level_addresses = (
            self.level_addr(x)
            .view(batch_size, sequence_length, self.levels, self.n_ops)
            .softmax(dim=-1)
        )
        match self.scan_mode:
            case "dense":
                prefixes = scan_f1_prefixes(
                    F1State(
                        self.init_u.unsqueeze(0)
                        .expand(batch_size, -1, -1)
                        .contiguous(),
                        self.init_logit_g.unsqueeze(0)
                        .expand(batch_size, -1)
                        .contiguous(),
                        torch.zeros(
                            batch_size,
                            self.n_ops,
                            self.d_model,
                            device=x.device,
                            dtype=x.dtype,
                        ),
                    ),
                    F1Updates(address, direction, gamma_weight, tau_value),
                    chunk_size=self.scan_chunk_size,
                    operator_group_size=self.operator_group_size,
                    algorithm=self.scan_algorithm,
                )
                gamma = prefixes.logit_g.sigmoid()
                read = depth_weights[..., :1] * feature
                for level in range(self.levels):
                    feature_projection = (feature.unsqueeze(2) * prefixes.u).sum(
                        -1, keepdim=True
                    )
                    reflected_feature = (
                        feature.unsqueeze(2) - 2.0 * feature_projection * prefixes.u
                    )
                    transformed = gamma.unsqueeze(-1) * reflected_feature + prefixes.tau
                    feature = (
                        level_addresses[:, :, level].unsqueeze(-1) * transformed
                    ).sum(dim=2)
                    read = read + depth_weights[..., level + 1 : level + 2] * feature
                return self.out(read)
            case "block_diagonal_d_model":
                head_dimension = self.d_model // self.scan_heads
                prefixes = scan_f1_prefixes_headwise(
                    HeadwiseF1State(
                        self.init_u.view(self.n_ops, self.scan_heads, head_dimension)
                        .unsqueeze(0)
                        .expand(batch_size, -1, -1, -1)
                        .contiguous(),
                        self.init_logit_g.unsqueeze(0)
                        .expand(batch_size, -1)
                        .contiguous(),
                        torch.zeros(
                            batch_size,
                            self.n_ops,
                            self.scan_heads,
                            head_dimension,
                            device=x.device,
                            dtype=x.dtype,
                        ),
                    ),
                    HeadwiseF1Updates(
                        address,
                        direction.view(
                            batch_size,
                            sequence_length,
                            self.scan_heads,
                            head_dimension,
                        ),
                        gamma_weight,
                        tau_value.view(
                            batch_size,
                            sequence_length,
                            self.scan_heads,
                            head_dimension,
                        ),
                    ),
                    chunk_size=self.scan_chunk_size,
                    operator_group_size=self.operator_group_size,
                    algorithm=self.scan_algorithm,
                )
                feature = feature.view(
                    batch_size, sequence_length, self.scan_heads, head_dimension
                )
                gamma = prefixes.logit_g.sigmoid().unsqueeze(-1).unsqueeze(-1)
                read = depth_weights[..., :1].unsqueeze(-1) * feature
                for level in range(self.levels):
                    feature_projection = (feature.unsqueeze(2) * prefixes.u).sum(
                        -1, keepdim=True
                    )
                    reflected_feature = (
                        feature.unsqueeze(2) - 2.0 * feature_projection * prefixes.u
                    )
                    transformed = gamma * reflected_feature + prefixes.tau
                    feature = (
                        level_addresses[:, :, level].unsqueeze(-1).unsqueeze(-1)
                        * transformed
                    ).sum(dim=2)
                    read = (
                        read
                        + depth_weights[..., level + 1 : level + 2].unsqueeze(-1)
                        * feature
                    )
                return self.out(read.reshape(batch_size, sequence_length, self.d_model))
            case unreachable:
                assert_never(unreachable)


class IFSParamOrbitBlock(nn.Module):
    def __init__(
        self,
        d_model: int,
        n_ops: int,
        levels: int,
        *,
        scan_chunk_size: int = DEFAULT_CHUNK_SIZE,
        operator_group_size: int | None = None,
        scan_mode: ScanMode = "dense",
        scan_heads: int = 1,
        scan_algorithm: ScanAlgorithm = "prefix_product",
    ) -> None:
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.mixer = IFSParamOrbitMixer(
            d_model,
            n_ops,
            levels,
            scan_chunk_size=scan_chunk_size,
            operator_group_size=operator_group_size,
            scan_mode=scan_mode,
            scan_heads=scan_heads,
            scan_algorithm=scan_algorithm,
        )
        self.ln2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, 4 * d_model),
            nn.GELU(),
            nn.Linear(4 * d_model, d_model),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.mixer(self.ln1(x))
        return x + self.ffn(self.ln2(x))


class IFSParamOrbitNet(nn.Module):
    def __init__(self, config: ModelK16L4Config = DEFAULT_CONFIG) -> None:
        super().__init__()
        self.config = config
        self.use_nested_compile_regions = False
        self.emb = nn.Embedding(config.vocab_size, config.d_model)
        if config.tie_word_embeddings:
            with torch.no_grad():
                self.emb.weight.mul_(0.1)
        self.blocks = nn.ModuleList(
            IFSParamOrbitBlock(
                config.d_model,
                config.n_ops,
                config.levels,
                scan_chunk_size=config.scan_chunk_size,
                operator_group_size=config.operator_group_size,
                scan_mode=config.scan_mode,
                scan_heads=config.scan_heads,
                scan_algorithm=config.scan_algorithm,
            )
            for _ in range(config.layers)
        )
        self.lnf = nn.LayerNorm(config.d_model)
        self.head = nn.Linear(config.d_model, config.vocab_size)
        if config.tie_word_embeddings:
            self.head.weight = self.emb.weight

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        x = self.emb(token_ids)
        memory_trace("model.embedding.after", token_ids.device)
        for block_index, block in enumerate(self.blocks):
            memory_trace(f"model.block.{block_index}.before", x.device)
            if self.use_nested_compile_regions:
                x = torch.compiler.nested_compile_region(block)(x)
            else:
                x = block(x)
            memory_trace(f"model.block.{block_index}.after", x.device)
        logits = self.head(self.lnf(x))
        if self.config.tie_word_embeddings:
            logits = logits * (self.config.d_model ** -0.5)
        return logits
