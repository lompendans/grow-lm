# grow-lm

<!-- params:start (updated by update_readme.py — don't edit by hand) -->
![parameters](https://img.shields.io/badge/parameters-8.52M-blue)

**Current model:** 8,524,032 parameters (8.52M) — `stage3`: 8 layers, d_model 256, 8 heads, trained on 426M tokens.
<!-- params:end -->

A tiny open-source language model that **grows** — trained from scratch on a single consumer GPU (RTX 4070, 12 GB), starting at ~1M parameters and expanding stage by stage.

Instead of training one big model at once, grow-lm starts very small and repeatedly:

1. trains the current model,
2. **grows** it — deeper (by duplicating layers) or wider (function-preserving expansion), so the bigger model starts as smart as the smaller one,
3. keeps training.

Every stage is released, so you can download any point on the growth path, compare them, or continue growing it yourself.

> **Status:** 🌳 Stage 3 trained (8.52M params, val loss 1.59). Weights not released yet.

## Quick start

```bash
# 1. PyTorch with CUDA (pick the command for your setup at https://pytorch.org/get-started/locally/)
pip install torch --index-url https://download.pytorch.org/whl/cu130
pip install -r requirements.txt

# 2. Data: trains the tokenizer (once, kept forever) and tokenizes TinyStories
python prepare_data.py --dataset tinystories

# 3. Stage 1: ~1.8M params from scratch
python train.py --config configs/stage1.yaml --out checkpoints/stage1
python sample.py --ckpt checkpoints/stage1 --prompt "Once upon a time"
python update_readme.py --ckpt checkpoints/stage1   # update the parameter count above

# 4. Grow it (4 -> 8 layers) and keep training
python grow.py --from checkpoints/stage1 --out checkpoints/stage2-init --layers 8
python train.py --config configs/stage2.yaml --init-from checkpoints/stage2-init --out checkpoints/stage2
```

An interrupted run continues with `python train.py --config <cfg> --resume <checkpoint dir>`.
`python sample.py --ckpt <dir> --info` shows a checkpoint's size and full growth history.

### Project layout

| Path | What |
|---|---|
| `growlm/model.py` | the model (Llama-style decoder) |
| `growlm/growth.py` | `grow_depth` / `grow_width` — function-preserving growth |
| `growlm/checkpoint.py` | checkpoint format: `config.json`, `model.safetensors`, `meta.json`, `optimizer.pt` |
| `prepare_data.py` | tokenizer training + dataset tokenization |
| `train.py` / `grow.py` / `sample.py` | the three commands you run |
| `configs/` | one YAML per stage |
| `tests/` | growth correctness tests (`python tests/test_growth.py`) |

## How growing works

Both growth operations are **function-preserving**: the grown model gives exactly the same outputs as the one it came from, then training teaches the new capacity something.

- **Deeper** (`--layers`): each new layer is a copy of an existing layer with its output projections zeroed, so it starts as a no-op ([LLaMA Pro](https://arxiv.org/abs/2401.02415)-style). `--depth-mode copy` instead stacks plain copies ([SOLAR](https://arxiv.org/abs/2312.15166)-style).
- **Wider** (`--d-model`): adds attention heads (head size stays 32) and FFN units. New dimensions start at zero, and RMSNorm is rescaled so the old dimensions are normalized exactly as before.

`grow.py` checks this on every run and refuses to save if the outputs changed.

## Plan

| Stage | Params | Data | Est. time (RTX 4070) |
|---|---|---|---|
| 1 | ~1.8M | TinyStories | minutes |
| 2 | ~2.6M (deeper) | TinyStories | ~30 min |
| 3 | ~8.5M (wider) | TinyStories | ~20 min |
| 4 | ~30M | FineWeb-Edu | hours |
| 5 | ~125M | FineWeb-Edu | 1–2 days |
| 6 | ~350M+ | FineWeb-Edu | weeks |

Progress is tracked in [GROWTH_LOG.md](GROWTH_LOG.md).

## Design

- **Llama-style decoder:** RMSNorm, RoPE, SwiGLU — growable, and convertible to Hugging Face `LlamaForCausalLM`.
- **Own small tokenizer** (byte-level BPE, 8192 vocab) trained on TinyStories + FineWeb-Edu, fixed from stage 1 onward.
- **Weights in `.safetensors`.**
- **Reproducible:** configs, seeds, and per-stage logs committed to the repo.

## Datasets

- [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories) — CDLA-Sharing-1.0
- [FineWeb-Edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu) — ODC-By

## License

Code and model weights are released under the [Apache License 2.0](LICENSE). Datasets keep their own licenses (see above).
