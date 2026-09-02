# Fractal Breakthrough

Research code for causal language models that mix Transformer++ blocks with a legacy static operator-library (“fractal”) block. The repository contains the current training/runtime implementation, model definitions, DDP and full-resume checkpoint support, tests, and the exact experiment configurations used for the latest L24/d1024 comparison.

## Latest controlled result

All models below use the GPT-NeoX tokenizer, context length 2,048, seed 17, 524,288 input tokens/update, and exactly 7,493,648,384 training tokens. The final evaluation is document-aligned and covers all **166,397 validation sequences / 340,781,056 causal labels** with BF16 compute and no omitted examples.

| Rank | Model | Blocks | Parameters | Training state | Full validation loss | Perplexity |
|---:|---|---|---:|---|---:|---:|
| 1 | **1:3 / M8 mixed** | 6 Static-Lib + 18 T++ | 363,654,400 | FP32 parameters + Adam, BF16 compute | **2.413011888** | **11.167545942** |
| 2 | 1:3 / M32 mixed | 6 Static-Lib + 18 T++ | 374,673,664 | FP32 parameters + Adam, BF16 compute | 2.413166811 | 11.169276190 |
| 3 | Pure Transformer++ | 24 T++ | 353,633,280 | FP32 parameters + Adam, BF16 compute | 2.433561494 | 11.399408797 |
| 4 | 1:3 / M8 mixed | 6 Static-Lib + 18 T++ | 363,654,400 | BF16 parameters + Adam moments | 2.472901394 | 11.856798234 |
| 5 | Pure Transformer++ | 24 T++ | 353,633,280 | BF16 parameters + Adam moments | 2.496164169 | 12.135853480 |

### Interpretation

- FP32-master M8 and M32 are effectively tied (0.000155-nat difference), while M8 uses **11,019,264 fewer parameters (2.94%)**.
- At fixed FP32-master precision, M8 improves on pure Transformer++ by **0.020550 nats**.
- At fixed pure-BF16 precision, M8 improves on pure Transformer++ by **0.023263 nats**. The architecture benefit therefore survives pure-BF16 training.
- The larger quality penalty comes from BF16 parameter/optimizer state: M8 pure BF16 is **0.059890 nats** worse than M8 FP32-master.
- On 8×RTX 4090, M8 pure BF16 trained at 238.5k tok/s versus 206.8k tok/s for FP32-master M8 (about **15.3% higher throughput**), with lower memory use.

The large checkpoints are not committed to Git. Frozen SHA256 values for the latest pure-BF16 M8 run are:

| Artifact | SHA256 |
|---|---|
| Model checkpoint | `8c25f126e977475f464e7b42a9b0fed03629fd86b45dab4e83f1de36d08fa832` |
| Full-resume checkpoint | `f3e350b3abc6567eb4b2ca938753d12a2c041abd541a85a34d18b6a03f75337d` |
| Training curve | `9b1bba624fd951e6475b2fb0201eafa9db62485f2b8bf71e6f60c9a097de0a74` |
| Complete-validation JSON | `3f16a2029e426e2aa1d1e5f174f8ebb4f5e50b7f86bafa0dab618c4ae3b33292` |

## Reproducing the latest configurations

Relevant configurations:

- FP32-master M8: [`fractal_v2/configs/experiments/static_lib_mix1t3_m8_n24_d1024_h100recipe_fp32master_7p493b_ddp8.json`](fractal_v2/configs/experiments/static_lib_mix1t3_m8_n24_d1024_h100recipe_fp32master_7p493b_ddp8.json)
- Pure-BF16 M8: [`fractal_v2/configs/experiments/static_lib_mix1t3_m8_n24_d1024_h100recipe_purebf16_7p493b_ddp8.json`](fractal_v2/configs/experiments/static_lib_mix1t3_m8_n24_d1024_h100recipe_purebf16_7p493b_ddp8.json)
- FP32-master pure T++: [`fractal_v2/configs/experiments/transformerpp_n24_d1024_h100recipe_fp32master_bf16compute_7p493b_ddp8.json`](fractal_v2/configs/experiments/transformerpp_n24_d1024_h100recipe_fp32master_bf16compute_7p493b_ddp8.json)
- Pure-BF16 pure T++: [`fractal_v2/configs/experiments/transformerpp_n24_d1024_neox_purebf16_lr1p5e3_7p493b_ddp4.json`](fractal_v2/configs/experiments/transformerpp_n24_d1024_neox_purebf16_lr1p5e3_7p493b_ddp4.json)

Precision controls are explicit:

- `optimization.use_bf16`: enable BF16 autocast compute.
- `optimization.parameter_dtype: "float32" | "bfloat16"`: choose model/gradient storage precision. Adam moment tensors follow parameter dtype; Adam scalar step counters remain FP32.

Example launch:

```bash
PYTHONPATH=. torchrun --nproc-per-node=8 \
  -m fractal_v2.train_causal_lm \
  --config fractal_v2/configs/experiments/static_lib_mix1t3_m8_n24_d1024_h100recipe_fp32master_7p493b_ddp8.json \
  --data-dir /path/to/indexed-data \
  --run-dir /path/to/run \
  --allow-long-training
```

The configurations pin the tokenizer and dataset revisions, but training data must be staged locally in Megatron indexed-dataset format.

## Code layout

- `fractal_v2/transformer_pp.py` — Transformer++ implementation.
- `fractal_v2/fractal_lm/model_static_lib.py` — static operator-library mixed model.
- `fractal_v2/fractal_lm/model_hybrid.py` — hybrid model support.
- `fractal_v2/training_runtime.py` — single-process training runtime.
- `fractal_v2/training_ddp_*` — DDP setup/runtime/artifacts.
- `fractal_v2/training_full_resume.py` — exact model/optimizer/scheduler/loader resume state.
- `fractal_v2/configs/experiments/` — smoke, diagnostic, and formal experiment configurations.
- `fractal_v2/tests/` — configuration, model, loader, checkpoint, and distributed-training tests.

## Offline smoke test

```bash
PYTHONPATH=. uv run --offline --with torch \
  python fractal_v2/tools/make_synthetic_indexed_dataset.py \
  --output-dir /tmp/fractal-v2-data

PYTHONPATH=. uv run --offline --with torch \
  python -m fractal_v2.train_causal_lm \
  --config fractal_v2/configs/smoke_synthetic.json \
  --data-dir /tmp/fractal-v2-data \
  --run-dir /tmp/fractal-v2-run
```

Longer than 10M input tokens requires `--allow-long-training` explicitly. The training loop itself never downloads tokenizer or dataset files.
