from __future__ import annotations

from dataclasses import dataclass
from typing import Final

import torch
import torch.nn.functional as F

from fractal_v2.fractal_lm.model_k16_l4_types import ScanAlgorithm
from fractal_v2.memory_trace import memory_trace

DEFAULT_CHUNK_SIZE: Final = 64


@dataclass(frozen=True, slots=True)
class F1State:
    u: torch.Tensor
    logit_g: torch.Tensor
    tau: torch.Tensor


@dataclass(frozen=True, slots=True)
class F1Updates:
    address: torch.Tensor
    direction: torch.Tensor
    gamma_weight: torch.Tensor
    tau_value: torch.Tensor


@dataclass(frozen=True, slots=True)
class F1Prefixes:
    u: torch.Tensor
    logit_g: torch.Tensor
    tau: torch.Tensor
    final_state: F1State


@dataclass(frozen=True, slots=True)
class ScanConfigurationError(ValueError):
    field_name: str
    value: int
    detail: str

    def __str__(self) -> str:
        return f"invalid {self.field_name}={self.value}: {self.detail}"


def _right_prefix_products(reflectors: torch.Tensor) -> torch.Tensor:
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


def scan_f1_prefixes(
    state: F1State,
    updates: F1Updates,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    collect_prefixes: bool = True,
    operator_group_size: int | None = None,
    algorithm: ScanAlgorithm = "prefix_product",
) -> F1Prefixes:
    """Scan f1 updates in chunks, optionally tiling independent operators."""
    if algorithm == "vector_recurrence":
        return scan_f1_prefixes_vector_recurrence(
            state,
            updates,
            chunk_size=chunk_size,
            collect_prefixes=collect_prefixes,
            operator_group_size=operator_group_size,
        )
    if algorithm == "checkpointed_prefix_product":
        return scan_f1_prefixes_checkpointed(
            state,
            updates,
            chunk_size=chunk_size,
            collect_prefixes=collect_prefixes,
            operator_group_size=operator_group_size,
        )
    if algorithm != "prefix_product":
        raise ValueError(f"unsupported scan algorithm: {algorithm}")
    batch_size, sequence_length, operator_count = updates.address.shape
    _validate_chunk_size(chunk_size)
    resolved_group_size = _resolve_operator_group_size(
        operator_count, operator_group_size
    )
    dimension = state.u.shape[-1]
    u_state = state.u
    logit_g_state = state.logit_g
    tau_state = state.tau
    u_chunks: list[torch.Tensor] = []
    logit_g_chunks: list[torch.Tensor] = []
    tau_chunks: list[torch.Tensor] = []
    identity = torch.eye(dimension, device=state.u.device, dtype=state.u.dtype)

    for start in range(0, sequence_length, chunk_size):
        end = min(start + chunk_size, sequence_length)
        memory_trace(f"scan.chunk.{start}.before", state.u.device)
        address = updates.address[:, start:end]
        direction = updates.direction[:, start:end]
        gamma_weight = updates.gamma_weight[:, start:end]
        tau_value = updates.tau_value[:, start:end]
        chunk_length = end - start

        outer = torch.einsum("btd,bte->btde", direction, direction)
        memory_trace(f"scan.chunk.{start}.after_outer", state.u.device)
        u_prefix_parts: list[torch.Tensor] = []
        for operator_start in range(0, operator_count, resolved_group_size):
            operator_end = operator_start + resolved_group_size
            group_address = address[..., operator_start:operator_end]
            reflectors = identity.view(
                1, 1, 1, dimension, dimension
            ) - 2.0 * group_address.unsqueeze(-1).unsqueeze(-1) * outer.unsqueeze(2)
            prefix_products = _right_prefix_products(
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
            memory_trace(
                f"scan.chunk.{start}.group.{operator_start}.after_prefix",
                state.u.device,
            )
        u_prefix = torch.cat(u_prefix_parts, dim=2)
        memory_trace(f"scan.chunk.{start}.after_u_prefix", state.u.device)
        logit_g_prefix = logit_g_state.unsqueeze(1) + (address * gamma_weight).cumsum(
            dim=1
        )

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
        memory_trace(f"scan.chunk.{start}.after_tau_prefix", state.u.device)

        u_state = F.normalize(u_prefix[:, -1], dim=-1, eps=1e-6)
        logit_g_state = logit_g_prefix[:, -1]
        tau_state = tau_prefix[:, -1]
        if collect_prefixes:
            u_chunks.append(u_prefix)
            logit_g_chunks.append(logit_g_prefix)
            tau_chunks.append(tau_prefix)
        memory_trace(f"scan.chunk.{start}.after", state.u.device)

    if collect_prefixes:
        prefix_u = torch.cat(u_chunks, dim=1)
        prefix_logit_g = torch.cat(logit_g_chunks, dim=1)
        prefix_tau = torch.cat(tau_chunks, dim=1)
    else:
        prefix_u = u_state.unsqueeze(1)
        prefix_logit_g = logit_g_state.unsqueeze(1)
        prefix_tau = tau_state.unsqueeze(1)
    return F1Prefixes(
        prefix_u, prefix_logit_g, prefix_tau, F1State(u_state, logit_g_state, tau_state)
    )


def scan_f1_prefixes_vector_recurrence(
    state: F1State,
    updates: F1Updates,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    collect_prefixes: bool = True,
    operator_group_size: int | None = None,
) -> F1Prefixes:
    from fractal_v2.fractal_lm.scan_recurrence import (
        scan_f1_prefixes_vector_recurrence as implementation,
    )

    return implementation(
        state,
        updates,
        chunk_size=chunk_size,
        collect_prefixes=collect_prefixes,
        operator_group_size=operator_group_size,
    )


def scan_f1_prefixes_checkpointed(
    state: F1State,
    updates: F1Updates,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    collect_prefixes: bool = True,
    operator_group_size: int | None = None,
) -> F1Prefixes:
    from fractal_v2.fractal_lm.scan_recurrence import (
        scan_f1_prefixes_checkpointed as implementation,
    )

    return implementation(
        state,
        updates,
        chunk_size=chunk_size,
        collect_prefixes=collect_prefixes,
        operator_group_size=operator_group_size,
    )


naive_f1_chunk_reference = scan_f1_prefixes_vector_recurrence


def _validate_chunk_size(chunk_size: int) -> None:
    if chunk_size <= 0:
        raise ScanConfigurationError("chunk_size", chunk_size, "must be positive")


def _resolve_operator_group_size(
    operator_count: int, operator_group_size: int | None
) -> int:
    if operator_group_size is None:
        return operator_count
    if operator_group_size <= 0:
        raise ScanConfigurationError(
            "operator_group_size", operator_group_size, "must be positive"
        )
    if operator_count % operator_group_size != 0:
        raise ScanConfigurationError(
            "operator_group_size",
            operator_group_size,
            f"must divide operator count {operator_count}",
        )
    return operator_group_size
