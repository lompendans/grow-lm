"""Grow a trained checkpoint into a bigger model.

    # deeper: 4 -> 8 layers (new layers start as identity)
    python grow.py --from checkpoints/stage1 --out checkpoints/stage2-init --layers 8

    # wider: d_model 128 -> 256 (adds heads; head_dim stays 32)
    python grow.py --from checkpoints/stage2 --out checkpoints/stage3-init --d-model 256

    # both at once (width first, then depth)
    python grow.py --from checkpoints/stage3 --out checkpoints/stage4-init --d-model 384 --layers 12

Then train the grown model with train.py --init-from <out>.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from growlm.checkpoint import load_checkpoint, save_checkpoint
from growlm.growth import grow_depth, grow_width, max_output_diff


def describe(m) -> str:
    c = m.cfg
    return f"{m.num_params() / 1e6:.2f}M params (layers={c.n_layers}, d_model={c.d_model}, heads={c.n_heads}, ffn={c.ffn_hidden})"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--from", dest="src", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--layers", type=int, help="new number of layers")
    ap.add_argument("--d-model", type=int, help="new model width (multiple of head_dim)")
    ap.add_argument("--ffn-hidden", type=int, help="new FFN hidden size (default: ~8/3 * d_model)")
    ap.add_argument("--depth-mode", choices=["identity", "copy"], default="identity",
                    help="identity = function-preserving (default); copy = plain layer duplication")
    args = ap.parse_args()
    if not (args.layers or args.d_model):
        ap.error("give --layers and/or --d-model")
    if args.out.resolve() == args.src.resolve():
        ap.error("--out must be a new directory")

    old, meta = load_checkpoint(args.src, "cpu")
    print(f"from: {describe(old)}")

    new = old
    ops = []
    if args.d_model:
        new = grow_width(new, args.d_model, args.ffn_hidden)
        ops.append(f"width {old.cfg.d_model}->{args.d_model}")
    if args.layers:
        n0 = new.cfg.n_layers
        new = grow_depth(new, args.layers, args.depth_mode)
        ops.append(f"depth {n0}->{args.layers} ({args.depth_mode})")
    print(f"to:   {describe(new)}")

    preserving = not (args.layers and args.depth_mode == "copy")
    diff = max_output_diff(old.float(), new.float(), old.cfg.vocab_size)
    print(f"max log-prob difference vs. original: {diff:.2e}"
          + ("" if preserving else "  (copy mode is not function-preserving; expected)"))
    if preserving and diff > 1e-3:
        raise SystemExit("growth changed the model's outputs more than expected — not saving")

    meta.setdefault("history", []).append({
        "event": "grow", "from": args.src.as_posix(), "ops": ops,
        "params_before": old.num_params(), "params": new.num_params(), "max_logprob_diff": diff,
    })
    meta.update(step=0, params=new.num_params())
    save_checkpoint(args.out, new, meta)  # no optimizer: shapes changed
    print(f"saved -> {args.out}\nnext: python train.py --config <stage config> --init-from {args.out} --out <dir>")


if __name__ == "__main__":
    main()
