# Static-soft Pure-BF16 models

This branch packages the exact code and production configurations for two
L12/d768, context-2048 Static-soft models trained for 2,516,582,400 input
tokens with seed 17.

## Models

| Config | Layer pattern | Parameters |
|---|---|---:|
| `configs/experiments/static_soft_all_n12_d768_ctx2048_m8_l4_purebf16_2p516b_h100x4.json` | 12 Static-soft blocks | 134,760,960 |
| `configs/experiments/static_soft_mix1t3_n12_d768_ctx2048_m8_l4_purebf16_2p516b_h100x4.json` | `sttt` repeated 3 times | 126,749,952 |

The configurations differ only by `model.block_pattern = "sttt"`.

## Static-soft block

`fractal_lm/model_static_lib.py` implements a stateless operator-library
readout. Causal attention performs sequence mixing. Each token routes softly
over a globally shared library of eight head-wise 64x64 matrices at each of
four recursive levels. There is no cross-position IFS state or sequence scan.

The released production recipe uses LayerNorm and a 4d GELU feed-forward
network in Static-soft blocks. In the mixed model, the nine Transformer++
blocks retain their RMSNorm and SwiGLU implementation. The Static-soft layers
are at zero-based indices 0, 4, and 8 (human-readable layers 1, 5, and 9).

The exact model source used by both completed training runs has SHA256:

```text
75d3759dbe90d7fc0d199cec0eebab586033e4e171ddcfe4bb55dc40cf44ac81
```

## Precision and training contract

- BF16 parameters, gradients, and non-scalar Adam moments;
- FP32 scalar optimizer states;
- H100 physical GPUs 4-7, world size 4;
- batch size 8 per GPU, accumulation 8;
- 524,288 tokens per optimizer update, 4,800 updates;
- peak LR 3e-3, 251,658,240-token warmup, cosine floor 1e-5;
- fixed 2,097,152-label validation prefix every 100 updates.

Launch from the repository root after staging the pinned dataset paths:

```bash
export CUDA_VISIBLE_DEVICES=4,5,6,7
export NCCL_CUMEM_HOST_ENABLE=0
export PYTHONPATH=.
python -m torch.distributed.run --standalone --nproc_per_node=4 \
  -m fractal_v2.train_causal_lm \
  --config fractal_v2/configs/experiments/<CONFIG>.json \
  --data-dir /path/to/data \
  --run-dir /path/to/run \
  --allow-long-training
```

The code is an All-Static-Library IFS-inspired architecture, not Strict
Dynamic IFS and not an exact acceleration of the original dynamic scan.
