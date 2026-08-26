from __future__ import annotations

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from fractal_v2.fractal_lm.scan_impl import (
    DEFAULT_CHUNK_SIZE,
    F1Prefixes,
    F1State,
    F1Updates,
    _resolve_operator_group_size,
    _validate_chunk_size,
)
from fractal_v2.memory_trace import memory_trace


def scan_f1_prefixes_vector_recurrence(
    state: F1State,
    updates: F1Updates,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    collect_prefixes: bool = True,
    operator_group_size: int | None = None,
) -> F1Prefixes:
    """Apply reflector updates directly to vectors in sequence order."""
    _validate_chunk_size(chunk_size)
    _resolve_operator_group_size(updates.address.shape[-1], operator_group_size)
    u_state = state.u
    logit_g_state = state.logit_g
    tau_state = state.tau
    u_values: list[torch.Tensor] = []
    logit_g_values: list[torch.Tensor] = []
    tau_values: list[torch.Tensor] = []
    sequence_length = updates.address.shape[1]

    for start in range(0, sequence_length, chunk_size):
        end = min(start + chunk_size, sequence_length)
        memory_trace(f"scan.vector.chunk.{start}.before", state.u.device)
        for position in range(start, end):
            address = updates.address[:, position]
            direction = updates.direction[:, position]
            projection = (u_state * direction.unsqueeze(1)).sum(dim=-1, keepdim=True)
            u_state = u_state - 2.0 * address.unsqueeze(
                -1
            ) * projection * direction.unsqueeze(1)
            logit_g_state = logit_g_state + address * updates.gamma_weight[:, position]
            tau_state = (1.0 - address.unsqueeze(-1)) * tau_state + address.unsqueeze(
                -1
            ) * updates.tau_value[:, position].unsqueeze(1)
            if collect_prefixes:
                u_values.append(u_state)
                logit_g_values.append(logit_g_state)
                tau_values.append(tau_state)
        u_state = F.normalize(u_state, dim=-1, eps=1e-6)
        memory_trace(f"scan.vector.chunk.{start}.after", state.u.device)

    if collect_prefixes:
        prefix_u = torch.stack(u_values, dim=1)
        prefix_logit_g = torch.stack(logit_g_values, dim=1)
        prefix_tau = torch.stack(tau_values, dim=1)
    else:
        prefix_u = u_state.unsqueeze(1)
        prefix_logit_g = logit_g_state.unsqueeze(1)
        prefix_tau = tau_state.unsqueeze(1)
    return F1Prefixes(
        prefix_u,
        prefix_logit_g,
        prefix_tau,
        F1State(u_state, logit_g_state, tau_state),
    )


def _prefix_product_chunk(
    u_state: torch.Tensor,
    logit_g_state: torch.Tensor,
    tau_state: torch.Tensor,
    address: torch.Tensor,
    direction: torch.Tensor,
    gamma_weight: torch.Tensor,
    tau_value: torch.Tensor,
    operator_group_size: int | None,
) -> tuple[torch.Tensor, ...]:
    batch_size, chunk_length, operator_count = address.shape
    resolved_group_size = _resolve_operator_group_size(
        operator_count, operator_group_size
    )
    dimension = u_state.shape[-1]
    identity = torch.eye(dimension, device=u_state.device, dtype=u_state.dtype)
    outer = torch.einsum("btd,bte->btde", direction, direction)
    u_prefix_parts: list[torch.Tensor] = []
    for operator_start in range(0, operator_count, resolved_group_size):
        operator_end = operator_start + resolved_group_size
        group_address = address[..., operator_start:operator_end]
        reflectors = identity.view(
            1, 1, 1, dimension, dimension
        ) - 2.0 * group_address.unsqueeze(-1).unsqueeze(-1) * outer.unsqueeze(2)
        prefix_products = _right_prefix_products_local(
            reflectors.permute(0, 2, 1, 3, 4).reshape(
                batch_size * (operator_end - operator_start),
                chunk_length,
                dimension,
                dimension,
            )
        ).reshape(
            batch_size,
            operator_end - operator_start,
            chunk_length,
            dimension,
            dimension,
        )
        u_prefix_parts.append(
            torch.einsum(
                "bkd,bktde->bkte",
                u_state[:, operator_start:operator_end],
                prefix_products,
            ).permute(0, 2, 1, 3)
        )
    u_prefix = torch.cat(u_prefix_parts, dim=2)
    logit_g_prefix = logit_g_state.unsqueeze(1) + (address * gamma_weight).cumsum(dim=1)
    decay = 1.0 - address
    positions = torch.arange(chunk_length, device=address.device)
    post_source = positions[None, :] > positions[:, None]
    causal = positions[None, :] >= positions[:, None]
    transition = torch.where(
        post_source[None, :, :, None],
        decay[:, None, :, :],
        torch.ones_like(decay[:, None, :, :]),
    ).cumprod(dim=2)
    write_weights = transition * causal[None, :, :, None]
    tau_prefix = decay.cumprod(dim=1).unsqueeze(-1) * tau_state.unsqueeze(1)
    tau_prefix = tau_prefix + torch.einsum(
        "bstk,bskd->btkd",
        write_weights,
        address.unsqueeze(-1) * tau_value.unsqueeze(2),
    )
    return (
        u_prefix,
        logit_g_prefix,
        tau_prefix,
        F.normalize(u_prefix[:, -1], dim=-1, eps=1e-6),
        logit_g_prefix[:, -1],
        tau_prefix[:, -1],
    )


def _right_prefix_products_local(reflectors: torch.Tensor) -> torch.Tensor:
    products = reflectors
    offset = 1
    while offset < products.shape[1]:
        products = torch.cat(
            (
                products[:, :offset],
                torch.matmul(products[:, :-offset], products[:, offset:]),
            ),
            dim=1,
        )
        offset *= 2
    return products


def scan_f1_prefixes_checkpointed(
    state: F1State,
    updates: F1Updates,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    collect_prefixes: bool = True,
    operator_group_size: int | None = None,
) -> F1Prefixes:
    """Checkpoint each parallel prefix chunk and recompute it during backward."""
    _validate_chunk_size(chunk_size)
    _resolve_operator_group_size(updates.address.shape[-1], operator_group_size)
    u_state = state.u
    logit_g_state = state.logit_g
    tau_state = state.tau
    u_chunks: list[torch.Tensor] = []
    logit_g_chunks: list[torch.Tensor] = []
    tau_chunks: list[torch.Tensor] = []
    sequence_length = updates.address.shape[1]

    for start in range(0, sequence_length, chunk_size):
        end = min(start + chunk_size, sequence_length)
        address = updates.address[:, start:end]
        direction = updates.direction[:, start:end]
        gamma_weight = updates.gamma_weight[:, start:end]
        tau_value = updates.tau_value[:, start:end]
        memory_trace(f"scan.checkpoint.chunk.{start}.before", state.u.device)

        def run_chunk(
            chunk_u: torch.Tensor,
            chunk_logit_g: torch.Tensor,
            chunk_tau: torch.Tensor,
            chunk_address: torch.Tensor,
            chunk_direction: torch.Tensor,
            chunk_gamma_weight: torch.Tensor,
            chunk_tau_value: torch.Tensor,
        ) -> tuple[torch.Tensor, ...]:
            return _prefix_product_chunk(
                chunk_u,
                chunk_logit_g,
                chunk_tau,
                chunk_address,
                chunk_direction,
                chunk_gamma_weight,
                chunk_tau_value,
                operator_group_size,
            )

        (
            u_prefix,
            logit_g_prefix,
            tau_prefix,
            u_state,
            logit_g_state,
            tau_state,
        ) = checkpoint(
            run_chunk,
            u_state,
            logit_g_state,
            tau_state,
            address,
            direction,
            gamma_weight,
            tau_value,
            use_reentrant=False,
        )
        if collect_prefixes:
            u_chunks.append(u_prefix)
            logit_g_chunks.append(logit_g_prefix)
            tau_chunks.append(tau_prefix)
        memory_trace(f"scan.checkpoint.chunk.{start}.after", state.u.device)

    if collect_prefixes:
        prefix_u = torch.cat(u_chunks, dim=1)
        prefix_logit_g = torch.cat(logit_g_chunks, dim=1)
        prefix_tau = torch.cat(tau_chunks, dim=1)
    else:
        prefix_u = u_state.unsqueeze(1)
        prefix_logit_g = logit_g_state.unsqueeze(1)
        prefix_tau = tau_state.unsqueeze(1)
    return F1Prefixes(
        prefix_u,
        prefix_logit_g,
        prefix_tau,
        F1State(u_state, logit_g_state, tau_state),
    )
