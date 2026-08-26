from __future__ import annotations

import torch
import torch.nn.functional as F

from fractal_v2.fractal_lm.scan_impl import (
    F1State,
    F1Updates,
    naive_f1_chunk_reference,
    scan_f1_prefixes,
)


def run_f1_chunk_self_check(device: str = "cpu") -> float:
    """Compare the chunked scan to the scalar recurrence on extreme random inputs."""
    generator = torch.Generator(device=device).manual_seed(7)
    batch_size, sequence_length, operator_count, dimension = 2, 200, 4, 64
    state = F1State(
        torch.randn(
            batch_size,
            operator_count,
            dimension,
            device=device,
            generator=generator,
            dtype=torch.float64,
        ),
        torch.randn(
            batch_size,
            operator_count,
            device=device,
            generator=generator,
            dtype=torch.float64,
        ),
        torch.randn(
            batch_size,
            operator_count,
            dimension,
            device=device,
            generator=generator,
            dtype=torch.float64,
        ),
    )
    address_logits = torch.randn(
        batch_size,
        sequence_length,
        operator_count,
        device=device,
        generator=generator,
        dtype=torch.float64,
    )
    address_logits[:, ::17, 0] = 40.0
    address_logits[:, ::17, 1:] = -40.0
    gamma_weight = torch.randn(
        batch_size,
        sequence_length,
        operator_count,
        device=device,
        generator=generator,
        dtype=torch.float64,
    )
    gamma_weight[:, ::19] = 40.0
    gamma_weight[:, 1::19] = -40.0
    updates = F1Updates(
        address_logits.softmax(dim=-1),
        F.normalize(
            torch.randn(
                batch_size,
                sequence_length,
                dimension,
                device=device,
                generator=generator,
                dtype=torch.float64,
            ),
            dim=-1,
        ),
        gamma_weight,
        torch.randn(
            batch_size,
            sequence_length,
            dimension,
            device=device,
            generator=generator,
            dtype=torch.float64,
        ),
    )
    reference = naive_f1_chunk_reference(state, updates)
    chunked = scan_f1_prefixes(state, updates)
    return float(
        torch.stack(
            (
                (reference.u - chunked.u).abs().amax(),
                (reference.logit_g - chunked.logit_g).abs().amax(),
                (reference.tau - chunked.tau).abs().amax(),
            )
        ).amax()
    )
