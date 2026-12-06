# grow-lm

A tiny open-source language model that **grows** — trained from scratch on a single consumer GPU (RTX 4070, 12 GB), starting at ~1M parameters and expanding stage by stage.

Instead of training one big model at once, grow-lm starts very small and repeatedly:

1. trains the current model,
2. **grows** it — deeper (by duplicating layers) or wider (function-preserving expansion), so the bigger model starts as smart as the smaller one,
3. keeps training.

Every stage is released, so you can download any point on the growth path, compare them, or continue growing it yourself.

> **Status:** 🌱 Pre-training setup. No checkpoints released yet.

## Plan

| Stage | Params | Data | Est. time (RTX 4070) |
|---|---|---|---|
| 1 | ~1.3M | TinyStories | minutes |
| 2 | ~3M (deeper) | TinyStories | ~30 min |
| 3 | ~10M (wider) | TinyStories | 1–2 h |
| 4 | ~30M | FineWeb-Edu | hours |
| 5 | ~125M | FineWeb-Edu | 1–2 days |
| 6 | ~350M+ | FineWeb-Edu | weeks |

Progress is tracked in [GROWTH_LOG.md](GROWTH_LOG.md).

## Design

- **Llama-style decoder:** RMSNorm, RoPE, SwiGLU — growable, and convertible to Hugging Face `LlamaForCausalLM`.
- **Own small tokenizer** (BPE, ~4k–8k vocab), fixed from stage 1 onward.
- **Weights in `.safetensors`.**
- **Reproducible:** configs, seeds, and per-stage logs committed to the repo.

## Datasets

- [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories) — CDLA-Sharing-1.0
- [FineWeb-Edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu) — ODC-By

## License

Code and model weights are released under the [Apache License 2.0](LICENSE). Datasets keep their own licenses (see above).
