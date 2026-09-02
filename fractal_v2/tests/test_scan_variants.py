from __future__ import annotations

import pytest
import torch

from fractal_v2.fractal_lm.model_k16_l4 import (
    IFSParamOrbitNet,
    ModelK16L4Config,
    ScanAlgorithm,
)
from fractal_v2.fractal_lm.scan import (
    F1State,
    F1Updates,
    scan_f1_prefixes,
)


def _scan_inputs(*, requires_grad: bool) -> tuple[F1State, F1Updates]:
    generator = torch.Generator().manual_seed(11)
    batch_size, sequence_length, operator_count, dimension = 1, 5, 4, 6
    state = F1State(
        torch.randn(
            batch_size,
            operator_count,
            dimension,
            generator=generator,
            dtype=torch.float64,
            requires_grad=requires_grad,
        ),
        torch.randn(
            batch_size,
            operator_count,
            generator=generator,
            dtype=torch.float64,
            requires_grad=requires_grad,
        ),
        torch.randn(
            batch_size,
            operator_count,
            dimension,
            generator=generator,
            dtype=torch.float64,
            requires_grad=requires_grad,
        ),
    )
    updates = F1Updates(
        torch.softmax(
            torch.randn(
                batch_size,
                sequence_length,
                operator_count,
                generator=generator,
                dtype=torch.float64,
                requires_grad=requires_grad,
            ),
            dim=-1,
        ),
        torch.nn.functional.normalize(
            torch.randn(
                batch_size,
                sequence_length,
                dimension,
                generator=generator,
                dtype=torch.float64,
                requires_grad=requires_grad,
            ),
            dim=-1,
        ),
        torch.randn(
            batch_size,
            sequence_length,
            operator_count,
            generator=generator,
            dtype=torch.float64,
            requires_grad=requires_grad,
        ),
        torch.randn(
            batch_size,
            sequence_length,
            dimension,
            generator=generator,
            dtype=torch.float64,
            requires_grad=requires_grad,
        ),
    )
    return state, updates


def test_operator_grouping_matches_ungrouped_forward_and_gradients() -> None:
    # Given: identical differentiable scan inputs for the two implementations
    dense_state, dense_updates = _scan_inputs(requires_grad=True)
    grouped_state, grouped_updates = _scan_inputs(requires_grad=True)

    # When: the same scan is evaluated with and without operator grouping
    dense = scan_f1_prefixes(dense_state, dense_updates, operator_group_size=None)
    grouped = scan_f1_prefixes(
        grouped_state,
        grouped_updates,
        operator_group_size=2,
    )
    dense_loss = (
        dense.u.square().sum() + dense.logit_g.square().sum() + dense.tau.square().sum()
    )
    grouped_loss = (
        grouped.u.square().sum()
        + grouped.logit_g.square().sum()
        + grouped.tau.square().sum()
    )
    dense_inputs = (
        dense_state.u,
        dense_state.logit_g,
        dense_state.tau,
        dense_updates.address,
        dense_updates.direction,
        dense_updates.gamma_weight,
        dense_updates.tau_value,
    )
    grouped_inputs = (
        grouped_state.u,
        grouped_state.logit_g,
        grouped_state.tau,
        grouped_updates.address,
        grouped_updates.direction,
        grouped_updates.gamma_weight,
        grouped_updates.tau_value,
    )
    dense_gradients = torch.autograd.grad(
        dense_loss,
        dense_inputs,
    )
    grouped_gradients = torch.autograd.grad(
        grouped_loss,
        grouped_inputs,
    )

    # Then: grouping preserves outputs and gradients
    torch.testing.assert_close(grouped.u, dense.u)
    torch.testing.assert_close(grouped.logit_g, dense.logit_g)
    torch.testing.assert_close(grouped.tau, dense.tau)
    for grouped_gradient, dense_gradient in zip(
        grouped_gradients, dense_gradients, strict=True
    ):
        torch.testing.assert_close(grouped_gradient, dense_gradient)


def test_operator_grouping_rejects_non_divisor() -> None:
    # Given: four independent operators
    state, updates = _scan_inputs(requires_grad=False)

    # When/Then: a group size that cannot cover all operators is rejected
    with pytest.raises(ValueError, match="operator_group_size"):
        scan_f1_prefixes(state, updates, operator_group_size=3)


@pytest.mark.parametrize(
    "algorithm",
    ("vector_recurrence", "checkpointed_prefix_product"),
)
def test_alternative_scans_match_prefix_product_forward_and_gradients(
    algorithm: ScanAlgorithm,
) -> None:
    dense_state, dense_updates = _scan_inputs(requires_grad=True)
    vector_state, vector_updates = _scan_inputs(requires_grad=True)
    dense = scan_f1_prefixes(
        dense_state,
        dense_updates,
        chunk_size=2,
        operator_group_size=2,
        algorithm="prefix_product",
    )
    vector = scan_f1_prefixes(
        vector_state,
        vector_updates,
        chunk_size=2,
        operator_group_size=2,
        algorithm=algorithm,
    )
    dense_loss = (
        dense.u.square().sum() + dense.logit_g.square().sum() + dense.tau.square().sum()
    )
    vector_loss = (
        vector.u.square().sum()
        + vector.logit_g.square().sum()
        + vector.tau.square().sum()
    )
    dense_inputs = (
        dense_state.u,
        dense_state.logit_g,
        dense_state.tau,
        dense_updates.address,
        dense_updates.direction,
        dense_updates.gamma_weight,
        dense_updates.tau_value,
    )
    vector_inputs = (
        vector_state.u,
        vector_state.logit_g,
        vector_state.tau,
        vector_updates.address,
        vector_updates.direction,
        vector_updates.gamma_weight,
        vector_updates.tau_value,
    )
    dense_gradients = torch.autograd.grad(dense_loss, dense_inputs)
    vector_gradients = torch.autograd.grad(vector_loss, vector_inputs)

    torch.testing.assert_close(vector.u, dense.u, rtol=1e-8, atol=1e-8)
    torch.testing.assert_close(vector.logit_g, dense.logit_g, rtol=1e-8, atol=1e-8)
    torch.testing.assert_close(vector.tau, dense.tau, rtol=1e-8, atol=1e-8)
    for vector_gradient, dense_gradient in zip(
        vector_gradients, dense_gradients, strict=True
    ):
        torch.testing.assert_close(
            vector_gradient, dense_gradient, rtol=1e-8, atol=1e-8
        )


def test_headwise_model_preserves_external_width_and_vocab_shape() -> None:
    # Given: an 8-head block-diagonal scan with external d_model=8
    config = ModelK16L4Config(
        vocab_size=32,
        context_length=4,
        d_model=8,
        layers=1,
        n_ops=4,
        levels=2,
        scan_mode="block_diagonal_d_model",
        scan_heads=2,
    )
    model = IFSParamOrbitNet(config)
    token_ids = torch.tensor(((1, 2, 3, 4),))

    # When: the headwise model processes a causal sequence
    logits = model(token_ids)

    # Then: the external model contract remains [batch, sequence, vocab]
    assert logits.shape == (1, 4, 32)


def test_headwise_model_rejects_non_divisible_width() -> None:
    # Given/When/Then: head width must divide the external model width
    with pytest.raises(ValueError, match="scan_heads"):
        ModelK16L4Config(
            vocab_size=32,
            context_length=4,
            d_model=7,
            layers=1,
            n_ops=4,
            levels=2,
            scan_mode="block_diagonal_d_model",
            scan_heads=2,
        )


@pytest.mark.parametrize(
    "algorithm",
    ("vector_recurrence", "checkpointed_prefix_product"),
)
def test_headwise_alternative_scan_matches_prefix_product_model(
    algorithm: ScanAlgorithm,
) -> None:
    dense_config = ModelK16L4Config(
        vocab_size=32,
        context_length=4,
        d_model=8,
        layers=1,
        n_ops=4,
        levels=2,
        scan_chunk_size=2,
        scan_mode="block_diagonal_d_model",
        scan_heads=2,
        scan_algorithm="prefix_product",
    )
    vector_config = ModelK16L4Config(
        vocab_size=32,
        context_length=4,
        d_model=8,
        layers=1,
        n_ops=4,
        levels=2,
        scan_chunk_size=2,
        scan_mode="block_diagonal_d_model",
        scan_heads=2,
        scan_algorithm=algorithm,
    )
    dense_model = IFSParamOrbitNet(dense_config)
    vector_model = IFSParamOrbitNet(vector_config)
    vector_model.load_state_dict(dense_model.state_dict())
    token_ids = torch.tensor(((1, 2, 3, 4),))
    dense_logits = dense_model(token_ids)
    vector_logits = vector_model(token_ids)
    dense_gradients = torch.autograd.grad(
        dense_logits.square().sum(), tuple(dense_model.parameters())
    )
    vector_gradients = torch.autograd.grad(
        vector_logits.square().sum(), tuple(vector_model.parameters())
    )

    torch.testing.assert_close(vector_logits, dense_logits, rtol=1e-5, atol=1e-6)
    for vector_gradient, dense_gradient in zip(
        vector_gradients, dense_gradients, strict=True
    ):
        torch.testing.assert_close(
            vector_gradient, dense_gradient, rtol=1e-5, atol=1e-6
        )
