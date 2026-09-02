"""Official Mamba (state-spaces/mamba) architecture adapter.

Wraps the reference MambaLMHeadModel so that it trains through the
fractal_v2 trainer with the exact same data, optimizer recipe, and
validation path as the in-house architectures. Requires the optional
mamba_ssm package (with causal-conv1d and selective-scan CUDA kernels).
"""
from __future__ import annotations

import torch
from torch import nn

from fractal_v2.fractal_lm.model_k16_l4_types import ModelK16L4Config

__all__ = ("MambaOfficialNet",)


class MambaOfficialNet(nn.Module):
    def __init__(self, config: ModelK16L4Config) -> None:
        super().__init__()
        try:
            from mamba_ssm.models.config_mamba import MambaConfig
            from mamba_ssm.models.mixer_seq_simple import MambaLMHeadModel
        except ImportError as error:
            raise RuntimeError(
                "architecture mamba_official requires the mamba_ssm package"
            ) from error
        mamba_config = MambaConfig(
            d_model=config.d_model,
            n_layer=config.layers,
            vocab_size=config.vocab_size,
            rms_norm=True,
            residual_in_fp32=True,
            fused_add_norm=False,
            tie_embeddings=True,
        )
        self.model = MambaLMHeadModel(mamba_config)
        self.use_nested_compile_regions = False

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        return self.model(token_ids).logits
