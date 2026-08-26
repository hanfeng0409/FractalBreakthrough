# Fractal v2 Causal LM

This is the first natural-language causal-LM slice for the K16/L4 model family.
It is separate from the induction benchmark code in the repository root.

## Model Scales

- `configs/k16_l4_n12_d768.json`: 12 layers, `d_model=768`, about 171M parameters.
- `configs/k16_l4_n24_d1024.json`: 24 layers, `d_model=1024`, about 434M parameters.
- Both use `K=16`, `L=4`, `vocab_size=50432`, and context length 2048.

## Pinned Sources

- Tokenizer: `EleutherAI/gpt-neox-20b`
- Tokenizer revision: `c292233c833e336628618a88a648727eb3dff0a7`
- Training data: `EleutherAI/pile-deduped-pythia-preshuffled`
- Dataset revision: `4647773ea142ab1ff5694602fa104bbf49088408`

The dataset repository contains `document.idx` and 21 ordered
`document-00000-of-00020.bin` through `document-00020-of-00020.bin` shards.
The repository does not provide a held-out validation split. A real run must
stage a separate validation `.idx/.bin` pair; never use a training tail as
validation data.

## Token Checkpoints

The production schedule is `0.5B, 1B, 2B, 4B, 8B` input tokens. Checkpoint
metadata records the exact token count after the successful optimizer step,
the tokenizer and dataset revisions, the loader cursor, and validation loss.

## Offline Smoke

The smoke path does not contact Hugging Face:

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

Longer than 10M input tokens requires `--allow-long-training` explicitly.
The training loop itself never downloads tokenizer or dataset files.

## Local DDP Smoke

The bounded CPU/Gloo smoke performs four optimizer updates across two ranks and
writes the shared artifacts only from rank zero:

```bash
PYTHONPATH=. uv run --offline --with torch \
  python fractal_v2/tools/make_synthetic_indexed_dataset.py \
  --output-dir /tmp/fractal-v2-ddp-data \
  --train-token-count 129 --validation-token-count 17

PYTHONPATH=. uv run --offline --with torch \
  torchrun --nnodes=1 --node-rank=0 --master-addr=127.0.0.1 --master-port=29519 \
  --nproc-per-node=2 -m fractal_v2.train_causal_lm \
  --config fractal_v2/configs/smoke_synthetic_ddp_4steps.json \
  --data-dir /tmp/fractal-v2-ddp-data --run-dir /tmp/fractal-v2-ddp-run
```
