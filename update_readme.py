"""Update the parameter count at the top of README.md from a checkpoint.

    python update_readme.py --ckpt checkpoints/stage1
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

from growlm.checkpoint import load_checkpoint

START = "<!-- params:start (updated by update_readme.py — don't edit by hand) -->"
END = "<!-- params:end -->"


def human(n: int) -> str:
    for unit, div in (("B", 1e9), ("M", 1e6), ("K", 1e3)):
        if n >= div:
            return f"{n / div:.3g}{unit}"
    return str(n)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--readme", type=Path, default=Path("README.md"))
    args = ap.parse_args()

    model, meta = load_checkpoint(args.ckpt)
    c = model.cfg
    n = model.num_params()
    stage = args.ckpt.name
    tokens = meta.get("total_tokens", 0)

    block = "\n".join([
        START,
        f"![parameters](https://img.shields.io/badge/parameters-{human(n)}-blue)",
        "",
        f"**Current model:** {n:,} parameters ({human(n)}) — `{stage}`: "
        f"{c.n_layers} layers, d_model {c.d_model}, {c.n_heads} heads"
        + (f", trained on {human(tokens)} tokens" if tokens else "") + ".",
        END,
    ])

    text = args.readme.read_text(encoding="utf-8")
    pattern = re.compile(re.escape(START) + r".*?" + re.escape(END), re.DOTALL)
    if not pattern.search(text):
        raise SystemExit(f"markers not found in {args.readme}")
    args.readme.write_text(pattern.sub(lambda _: block, text, count=1), encoding="utf-8")
    print(f"{args.readme}: {n:,} parameters ({human(n)})")


if __name__ == "__main__":
    main()
