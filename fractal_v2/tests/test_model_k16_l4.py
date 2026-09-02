import torch

from fractal_v2.fractal_lm.model_k16_l4 import (
    IFSParamOrbitNet,
    ModelK16L4Config,
    parameter_count,
)


def test_parameter_count_matches_k16_l4_170m_configuration() -> None:
    # Given: the 12-layer 768-wide local K16/L4 configuration
    # When: its parameter count is calculated without constructing the model
    actual_count = parameter_count(vocab_size=50_432, d_model=768, layers=12)

    # Then: embedding and output head are counted separately
    assert actual_count == 170_736_572


def test_parameter_count_matches_k16_l4_433m_configuration() -> None:
    # Given: the 24-layer 1024-wide local K16/L4 configuration
    # When: its parameter count is calculated without constructing the model
    actual_count = parameter_count(vocab_size=50_432, d_model=1024, layers=24)

    # Then: embedding and output head are counted separately
    assert actual_count == 433_714_808


def test_model_returns_logits_for_a_tiny_causal_sequence() -> None:
    # Given: a CPU-sized K16/L4 model and token indices
    config = ModelK16L4Config(vocab_size=64, d_model=32, layers=2)
    model = IFSParamOrbitNet(config)
    token_ids = torch.tensor(((1, 2, 3, 4), (5, 6, 7, 8)))

    # When: the causal LM processes the sequence
    logits = model(token_ids)

    # Then: every input token has a vocabulary-sized logit vector
    assert logits.shape == (2, 4, 64)
    assert sum(
        parameter.numel() for parameter in model.parameters()
    ) == parameter_count(
        vocab_size=64,
        d_model=32,
        layers=2,
    )
