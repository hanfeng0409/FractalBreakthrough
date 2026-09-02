from dataclasses import replace
from pathlib import Path

import torch

from fractal_v2.fractal_lm.model_k16_l4 import IFSParamOrbitNet
from fractal_v2.training_config import load_training_config
from fractal_v2.training_runtime import _training_model_for_optimization


_SMOKE_CONFIG = Path("fractal_v2/configs/smoke_synthetic.json")


def test_full_compile_keeps_existing_compile_model_semantics(
    monkeypatch,
) -> None:
    config = load_training_config(_SMOKE_CONFIG)
    optimization = replace(config.optimization, compile_model=True)
    model = IFSParamOrbitNet(config.model)
    calls: list[torch.nn.Module] = []

    def fake_compile(module: torch.nn.Module) -> torch.nn.Module:
        calls.append(module)
        return module

    monkeypatch.setattr(torch, "compile", fake_compile)

    training_model = _training_model_for_optimization(model, optimization)

    assert training_model is model
    assert calls == [model]
    assert model.use_nested_compile_regions is False


def test_nested_block_regional_compile_enables_nested_regions(monkeypatch) -> None:
    config = load_training_config(_SMOKE_CONFIG)
    optimization = replace(config.optimization, regional_compile="nested_block")
    model = IFSParamOrbitNet(config.model)
    calls: list[torch.nn.Module] = []

    def fake_compile(module: torch.nn.Module) -> torch.nn.Module:
        calls.append(module)
        return module

    monkeypatch.setattr(torch, "compile", fake_compile)

    training_model = _training_model_for_optimization(model, optimization)

    assert training_model is model
    assert calls == [model]
    assert model.use_nested_compile_regions is True


def test_eager_mode_skips_compile(monkeypatch) -> None:
    config = load_training_config(_SMOKE_CONFIG)
    model = IFSParamOrbitNet(config.model)
    calls: list[torch.nn.Module] = []

    def fake_compile(module: torch.nn.Module) -> torch.nn.Module:
        calls.append(module)
        return module

    monkeypatch.setattr(torch, "compile", fake_compile)

    training_model = _training_model_for_optimization(model, config.optimization)

    assert training_model is model
    assert calls == []
    assert model.use_nested_compile_regions is False


def test_nested_region_flag_preserves_forward_shape() -> None:
    config = load_training_config(_SMOKE_CONFIG)
    model = IFSParamOrbitNet(config.model)
    model.use_nested_compile_regions = True
    token_ids = torch.zeros((2, config.model.context_length), dtype=torch.long)

    logits = model(token_ids)

    assert logits.shape == (2, config.model.context_length, config.model.vocab_size)
