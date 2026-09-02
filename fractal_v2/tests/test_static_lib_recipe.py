from __future__ import annotations

import math

import torch
from torch import nn

from fractal_v2.fractal_lm.model_hybrid import HybridRMSNorm
from fractal_v2.fractal_lm.model_k16_l4_types import ModelK16L4Config, parameter_count
from fractal_v2.fractal_lm.model_static_lib import StaticLibBlock, StaticLibNet
from fractal_v2.transformer_pp import TransformerPPBlock


def _config() -> ModelK16L4Config:
    return ModelK16L4Config(
        vocab_size=128,
        context_length=8,
        d_model=64,
        layers=4,
        n_ops=4,
        levels=2,
        tie_word_embeddings=True,
        architecture="ifs_orbit_static_lib",
        norm_type="rmsnorm",
        ffn_type="swiglu",
        block_pattern="sttt",
    )


def test_static_lib_improved_recipe_has_no_linear_bias_and_exact_count() -> None:
    config = _config()
    model = StaticLibNet(config)
    linear_modules = [module for module in model.modules() if isinstance(module, nn.Linear)]
    assert linear_modules
    assert all(module.bias is None for module in linear_modules)
    expected = parameter_count(
        vocab_size=config.vocab_size,
        d_model=config.d_model,
        layers=config.layers,
        n_ops=config.n_ops,
        levels=config.levels,
        tie_word_embeddings=config.tie_word_embeddings,
        architecture=config.architecture,
        norm_type=config.norm_type,
        ffn_type=config.ffn_type,
        block_pattern=config.block_pattern,
    )
    assert sum(parameter.numel() for parameter in model.parameters()) == expected


def test_static_lib_residual_outputs_use_depth_scaled_initialization() -> None:
    torch.manual_seed(7)
    config = _config()
    model = StaticLibNet(config)
    expected_std = 0.02 / math.sqrt(2 * config.layers)
    static_block = next(block for block in model.blocks if isinstance(block, StaticLibBlock))
    transformer_block = next(
        block for block in model.blocks if isinstance(block, TransformerPPBlock)
    )
    assert math.isclose(
        static_block.mixer.out.weight.std().item(), expected_std, rel_tol=0.15
    )
    assert math.isclose(
        transformer_block.attn.out.weight.std().item(), expected_std, rel_tol=0.15
    )
    assert math.isclose(
        transformer_block.ffn.down_proj.weight.std().item(), expected_std, rel_tol=0.15
    )


def test_hybrid_rmsnorm_uses_fp32_statistics_and_preserves_dtype() -> None:
    norm = HybridRMSNorm(4)
    x = torch.tensor(
        [[1000.0, 1008.0, 992.0, 1016.0]],
        dtype=torch.bfloat16,
    )
    actual = norm(x)
    reference = (
        x.float()
        * torch.rsqrt(x.float().pow(2).mean(dim=-1, keepdim=True) + norm.eps)
    ).to(torch.bfloat16)
    assert actual.dtype == torch.bfloat16
    torch.testing.assert_close(actual, reference, rtol=0, atol=0)
