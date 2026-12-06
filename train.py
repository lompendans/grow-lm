"""Train a grow-lm model.

    # stage 1: from scratch (model shape comes from the config's `model:` section)
    python train.py --config configs/stage1.yaml --out checkpoints/stage1

    # after growing: start from the grown checkpoint (fresh optimizer + warmup)
    python train.py --config configs/stage2.yaml --init-from checkpoints/stage2-init --out checkpoints/stage2

    # continue an interrupted run (restores optimizer and step)
    python train.py --config configs/stage1.yaml --resume checkpoints/stage1
"""

from __future__ import annotations

import argparse
import json
import math
import time
from contextlib import nullcontext
from pathlib import Path

import torch
import yaml

from growlm.checkpoint import load_checkpoint, load_optimizer_state, save_checkpoint
from growlm.data import TokenSampler, read_data_meta
from growlm.model import GrowLM, ModelConfig

TRAIN_DEFAULTS = dict(
    data_dir="data/tinystories",
    seq_len=256,
    batch_size=64,
    grad_accum=1,
    max_steps=3000,
    lr=2e-3,
    min_lr=2e-4,
    warmup_steps=200,
    weight_decay=0.1,
    beta1=0.9,
    beta2=0.95,
    grad_clip=1.0,
    eval_interval=250,
    eval_iters=50,
    log_interval=25,
    dtype="bf16",
    compile=False,
    seed=1337,
    sample_prompt="Once upon a time",
)


def lr_at(step: int, t: dict) -> float:
    """Linear warmup, then cosine decay to min_lr."""
    if step < t["warmup_steps"]:
        return t["lr"] * (step + 1) / t["warmup_steps"]
    progress = (step - t["warmup_steps"]) / max(1, t["max_steps"] - t["warmup_steps"])
    return t["min_lr"] + 0.5 * (t["lr"] - t["min_lr"]) * (1 + math.cos(math.pi * min(progress, 1.0)))


def make_optimizer(model: GrowLM, t: dict, device: torch.device) -> torch.optim.AdamW:
    decay = [p for p in model.parameters() if p.dim() >= 2]
    no_decay = [p for p in model.parameters() if p.dim() < 2]  # norm weights
    groups = [{"params": decay, "weight_decay": t["weight_decay"]}, {"params": no_decay, "weight_decay": 0.0}]
    return torch.optim.AdamW(groups, lr=t["lr"], betas=(t["beta1"], t["beta2"]), fused=device.type == "cuda")


@torch.no_grad()
def evaluate(model, sampler: TokenSampler, iters: int, batch_size: int, ctx) -> float:
    model.eval()
    losses = []
    for _ in range(iters):
        x, y = sampler.batch(batch_size)
        with ctx:
            _, loss = model(x, y)
        losses.append(loss.item())
    model.train()
    return sum(losses) / len(losses)


def sample_text(model, tokenizer_path: str, prompt: str, device, max_new_tokens=120) -> str:
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(tokenizer_path)
    idx = torch.tensor([tok.encode(prompt).ids], device=device)
    out = model.generate(idx, max_new_tokens, temperature=0.8, top_k=50, eos_id=tok.token_to_id("<|endoftext|>"))
    model.train()
    return tok.decode(out[0].tolist())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--out", type=Path, help="checkpoint dir (default: --resume dir)")
    src = ap.add_mutually_exclusive_group()
    src.add_argument("--init-from", type=Path, help="start from this checkpoint's weights (fresh optimizer)")
    src.add_argument("--resume", type=Path, help="continue this run (weights + optimizer + step)")
    ap.add_argument("--max-steps", type=int, help="override train.max_steps")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    t = {**TRAIN_DEFAULTS, **(cfg.get("train") or {})}
    if args.max_steps:
        t["max_steps"] = args.max_steps
    out = args.out or args.resume
    if out is None:
        ap.error("--out is required unless --resume is given")

    device = torch.device(args.device)
    torch.manual_seed(t["seed"])
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    if t["dtype"] == "bf16" and device.type == "cuda":
        ctx = torch.autocast("cuda", dtype=torch.bfloat16)
    elif t["dtype"] not in ("bf16", "fp32"):
        raise SystemExit("train.dtype must be bf16 or fp32")
    else:
        ctx = nullcontext()

    data_meta = read_data_meta(t["data_dir"])

    # ---- model + run metadata ----
    start_step = 0
    if args.resume or args.init_from:
        model, meta = load_checkpoint(args.resume or args.init_from, device)
        if args.resume:
            start_step = meta.get("step", 0)
            if start_step >= t["max_steps"]:
                raise SystemExit(f"run already finished at step {start_step} (max_steps={t['max_steps']}); "
                                 "raise --max-steps to keep training")
    else:
        if "model" not in cfg:
            raise SystemExit("config has no `model:` section — use --init-from or --resume")
        model = GrowLM(ModelConfig.from_dict(cfg["model"])).to(device)
        meta = {"history": [], "total_tokens": 0}

    if model.cfg.vocab_size != data_meta["vocab_size"]:
        raise SystemExit(f"model vocab {model.cfg.vocab_size} != data vocab {data_meta['vocab_size']}")
    if t["seq_len"] > model.cfg.max_seq_len:
        raise SystemExit(f"seq_len {t['seq_len']} > model max_seq_len {model.cfg.max_seq_len}")

    n_params = model.num_params()
    if args.resume and meta.get("history") and meta["history"][-1].get("event") == "train":
        run = meta["history"][-1]
    else:
        run = {"event": "train", "config": args.config.as_posix(), "data": data_meta["dataset"],
               "params": n_params, "steps": 0, "tokens": 0, "val_loss": None}
        meta.setdefault("history", []).append(run)
        meta["step"] = 0
    meta.update(tokenizer=data_meta["tokenizer"], params=n_params)

    optimizer = make_optimizer(model, t, device)
    if args.resume and load_optimizer_state(args.resume, optimizer):
        print(f"resumed optimizer state from {args.resume}")

    train_data = TokenSampler(t["data_dir"], "train", t["seq_len"], device, seed=t["seed"] + start_step)
    val_data = TokenSampler(t["data_dir"], "val", t["seq_len"], device, seed=0)
    tokens_per_step = t["batch_size"] * t["grad_accum"] * t["seq_len"]

    fwd = torch.compile(model) if t["compile"] else model
    c = model.cfg
    print(f"model: {n_params/1e6:.2f}M params | layers={c.n_layers} d_model={c.d_model} heads={c.n_heads} "
          f"ffn={c.ffn_hidden} vocab={c.vocab_size}")
    print(f"train: steps {start_step}->{t['max_steps']} | {tokens_per_step:,} tok/step | "
          f"{tokens_per_step * (t['max_steps'] - start_step) / 1e6:.1f}M tokens | device={device}")

    out.mkdir(parents=True, exist_ok=True)
    log_file = open(out / "log.jsonl", "a", encoding="utf-8")

    def log(rec: dict):
        log_file.write(json.dumps(rec) + "\n")
        log_file.flush()

    def save(step: int, val_loss: float):
        run.update(steps=step, tokens=step * tokens_per_step, val_loss=round(val_loss, 4), params=n_params)
        meta.update(step=step, val_loss=round(val_loss, 4))
        meta["total_tokens"] = sum(h.get("tokens", 0) for h in meta["history"] if h["event"] == "train")
        save_checkpoint(out, model, meta, optimizer)

    model.train()
    t0 = time.time()
    loss_acc, loss_n = 0.0, 0
    for step in range(start_step, t["max_steps"]):
        if step % t["eval_interval"] == 0 and step > start_step:
            vl = evaluate(fwd, val_data, t["eval_iters"], t["batch_size"], ctx)
            print(f"step {step:>6} | val loss {vl:.4f} | saved -> {out}")
            log({"step": step, "val_loss": vl})
            save(step, vl)

        lr = lr_at(step, t)
        for g in optimizer.param_groups:
            g["lr"] = lr

        for _ in range(t["grad_accum"]):
            x, y = train_data.batch(t["batch_size"])
            with ctx:
                _, loss = fwd(x, y)
            (loss / t["grad_accum"]).backward()
            loss_acc += loss.item()
            loss_n += 1
        if t["grad_clip"]:
            torch.nn.utils.clip_grad_norm_(model.parameters(), t["grad_clip"])
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)

        if (step + 1) % t["log_interval"] == 0:
            if device.type == "cuda":
                torch.cuda.synchronize()
            dt = time.time() - t0
            tl = loss_acc / loss_n
            tps = tokens_per_step * t["log_interval"] / dt
            print(f"step {step + 1:>6} | loss {tl:.4f} | lr {lr:.2e} | {tps / 1e3:,.0f}k tok/s")
            log({"step": step + 1, "train_loss": tl, "lr": lr, "tok_per_s": tps})
            loss_acc, loss_n, t0 = 0.0, 0, time.time()

    vl = evaluate(fwd, val_data, t["eval_iters"], t["batch_size"], ctx)
    print(f"step {t['max_steps']:>6} | final val loss {vl:.4f}")
    log({"step": t["max_steps"], "val_loss": vl})
    save(t["max_steps"], vl)
    log_file.close()

    print(f"\nsaved -> {out}\n\nsample:\n")
    with ctx:
        print(sample_text(model, data_meta["tokenizer"], t["sample_prompt"], device))


if __name__ == "__main__":
    main()
