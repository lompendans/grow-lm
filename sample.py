"""Generate text from a checkpoint.

    python sample.py --ckpt checkpoints/stage1 --prompt "Once upon a time"
    python sample.py --ckpt checkpoints/stage1 -n 3 --temperature 0.7
    python sample.py --ckpt checkpoints/stage1 --info      # show size + growth history
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from tokenizers import Tokenizer

from growlm.checkpoint import load_checkpoint


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--prompt", default="Once upon a time")
    ap.add_argument("-n", "--num-samples", type=int, default=1)
    ap.add_argument("--max-new-tokens", type=int, default=200)
    ap.add_argument("--temperature", type=float, default=0.8, help="0 = greedy")
    ap.add_argument("--top-k", type=int, default=50)
    ap.add_argument("--seed", type=int)
    ap.add_argument("--tokenizer", type=Path, help="default: the one recorded in the checkpoint")
    ap.add_argument("--info", action="store_true", help="print model info and growth history, then exit")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    model, meta = load_checkpoint(args.ckpt, args.device)
    model.eval()
    if args.info:
        print(json.dumps({"config": model.cfg.to_dict(), "params": model.num_params(), **meta}, indent=2))
        return

    tok = Tokenizer.from_file(str(args.tokenizer or meta.get("tokenizer", "tokenizer/tokenizer.json")))
    eot = tok.token_to_id("<|endoftext|>")
    if args.seed is not None:
        torch.manual_seed(args.seed)

    idx = torch.tensor([tok.encode(args.prompt).ids or [eot]], device=args.device)
    for i in range(args.num_samples):
        out = model.generate(idx, args.max_new_tokens, args.temperature, args.top_k, eos_id=eot)
        text = tok.decode([t for t in out[0].tolist() if t != eot])
        if args.num_samples > 1:
            print(f"--- sample {i + 1} ---")
        print(text.strip() + "\n")


if __name__ == "__main__":
    main()
