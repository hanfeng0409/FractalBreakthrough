from __future__ import annotations

import os

import torch
from torch import nn

_TRACE_ENVIRONMENT_VARIABLE = "FRACTAL_V2_MEMORY_TRACE"


def memory_trace(label: str, device: torch.device) -> None:
    """Emit CUDA allocation counters when diagnostic tracing is enabled."""
    if os.environ.get(_TRACE_ENVIRONMENT_VARIABLE) != "1" or device.type != "cuda":
        return
    print(
        "MEMTRACE "
        f"label={label} "
        f"allocated_bytes={torch.cuda.memory_allocated(device)} "
        f"reserved_bytes={torch.cuda.memory_reserved(device)} "
        f"max_allocated_bytes={torch.cuda.max_memory_allocated(device)}",
        flush=True,
    )


def parameter_dtype_trace(model: nn.Module) -> None:
    """Emit the distinct parameter dtypes when diagnostic tracing is enabled."""
    if os.environ.get(_TRACE_ENVIRONMENT_VARIABLE) != "1":
        return
    dtypes = sorted({str(parameter.dtype) for parameter in model.parameters()})
    print(f"PARAM_DTYPES dtypes={','.join(dtypes)}", flush=True)
