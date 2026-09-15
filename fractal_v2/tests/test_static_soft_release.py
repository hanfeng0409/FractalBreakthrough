from __future__ import annotations

import json
from pathlib import Path

from torch import nn

from fractal_v2.fractal_lm.model_k16_l4_types import ModelK16L4Config, parameter_count
from fractal_v2.fractal_lm.model_static_lib import StaticLibBlock, StaticLibNet
from fractal_v2.transformer_pp import RMSNorm, SwiGLU, TransformerPPBlock


def _config(*, block_pattern: str = "") -> ModelK16L4Config:
    return ModelK16L4Config(
        vocab_size=128,
        context_length=8,
        d_model=64,
        layers=4,
        n_ops=8,
        levels=4,
        tie_word_embeddings=True,
        architecture="ifs_orbit_static_lib",
        block_pattern=block_pattern,
    )


def test_static_soft_all_static_recipe() -> None:
    model = StaticLibNet(_config())
    assert all(isinstance(block, StaticLibBlock) for block in model.blocks)
    assert all(isinstance(block.ln1, nn.LayerNorm) for block in model.blocks)
    assert all(isinstance(block.ffn, nn.Sequential) for block in model.blocks)
    assert all(block.mixer.operator_library is model.operator_library for block in model.blocks)


def test_static_soft_mix1t3_recipe() -> None:
    model = StaticLibNet(_config(block_pattern="sttt"))
    assert [type(block) for block in model.blocks] == [
        StaticLibBlock,
        TransformerPPBlock,
        TransformerPPBlock,
        TransformerPPBlock,
    ]
    static = model.blocks[0]
    assert isinstance(static.ln1, nn.LayerNorm)
    assert isinstance(static.ffn, nn.Sequential)
    for transformer in model.blocks[1:]:
        assert isinstance(transformer.attn_norm, RMSNorm)
        assert isinstance(transformer.ffn, SwiGLU)


def test_production_parameter_counts() -> None:
    common = dict(
        vocab_size=50432,
        d_model=768,
        layers=12,
        n_ops=8,
        levels=4,
        tie_word_embeddings=True,
        architecture="ifs_orbit_static_lib",
        norm_type="layernorm",
        ffn_type="gelu",
    )
    assert parameter_count(**common, block_pattern="") == 134_760_960
    assert parameter_count(**common, block_pattern="sttt") == 126_749_952


def test_release_configs_differ_only_by_block_pattern() -> None:
    config_dir = Path(__file__).parents[1] / "configs" / "experiments"
    all_static = json.loads(
        (config_dir / "static_soft_all_n12_d768_ctx2048_m8_l4_purebf16_2p516b_h100x4.json").read_text()
    )
    mixed = json.loads(
        (config_dir / "static_soft_mix1t3_n12_d768_ctx2048_m8_l4_purebf16_2p516b_h100x4.json").read_text()
    )
    assert "block_pattern" not in all_static["model"]
    assert mixed["model"].pop("block_pattern") == "sttt"
    assert mixed == all_static
