"""Download a dataset, (optionally) train the tokenizer, and write token files.

The tokenizer is trained ONCE and then kept for every stage — changing it later
means starting over. By default it is trained on a mix of TinyStories and
FineWeb-Edu so it still works well when the model moves to web text.

Examples:
    # stage 1-3: trains tokenizer/tokenizer.json if missing, then tokenizes TinyStories
    python prepare_data.py --dataset tinystories

    # stage 4+: web text, reuses the existing tokenizer
    python prepare_data.py --dataset fineweb-edu --max-tokens 2_000_000_000

    # tiny run for testing the pipeline
    python prepare_data.py --dataset tinystories --max-docs 20000 --out data/smoke
"""

from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
from tqdm import tqdm

EOT = "<|endoftext|>"

DATASETS = {
    "tinystories": dict(path="roneneldan/TinyStories", name=None, train="train", val="validation"),
    # FineWeb-Edu has no validation split: the first --val-docs documents are held out.
    "fineweb-edu": dict(path="HuggingFaceFW/fineweb-edu", name="sample-10BT", train="train", val=None),
}


def stream_texts(dataset: str, split: str):
    from datasets import load_dataset

    spec = DATASETS[dataset]
    ds = load_dataset(spec["path"], spec["name"], split=split, streaming=True)
    for row in ds:
        text = row["text"].strip()
        if text:
            yield text


def train_tokenizer(out_path: Path, vocab_size: int, tinystories_docs: int, fineweb_docs: int):
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

    def corpus():
        yield from itertools.islice(stream_texts("tinystories", "train"), tinystories_docs)
        if fineweb_docs:
            yield from itertools.islice(stream_texts("fineweb-edu", "train"), fineweb_docs)

    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=2,
        special_tokens=[EOT],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=True,
    )
    print(f"training BPE tokenizer: vocab={vocab_size}, "
          f"{tinystories_docs:,} TinyStories + {fineweb_docs:,} FineWeb-Edu docs")
    tok.train_from_iterator(corpus(), trainer, length=tinystories_docs + fineweb_docs)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tok.save(str(out_path))
    print(f"saved tokenizer -> {out_path} (vocab {tok.get_vocab_size()})")


def write_tokens(texts, tok, eot_id: int, out_file: Path, max_docs=None, max_tokens=None, desc=""):
    """Tokenize texts and append them to out_file as uint16, EOT after each doc."""
    n_docs = n_tokens = 0
    batch: list[str] = []
    bar = tqdm(desc=desc, unit=" tok", unit_scale=True)

    def flush(f):
        nonlocal n_tokens
        ids = []
        for enc in tok.encode_batch(batch):
            ids.extend(enc.ids)
            ids.append(eot_id)
        arr = np.asarray(ids, dtype=np.uint16)
        f.write(arr.tobytes())
        n_tokens += len(arr)
        bar.update(len(arr))
        batch.clear()

    with open(out_file, "wb") as f:
        for text in texts:
            batch.append(text)
            n_docs += 1
            if len(batch) >= 2048:
                flush(f)
                if max_tokens and n_tokens >= max_tokens:
                    break
            if max_docs and n_docs >= max_docs:
                break
        if batch:
            flush(f)
    bar.close()
    return n_docs, n_tokens


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", choices=DATASETS, default="tinystories")
    ap.add_argument("--out", type=Path, help="output dir (default: data/<dataset>)")
    ap.add_argument("--tokenizer", type=Path, default=Path("tokenizer/tokenizer.json"))
    ap.add_argument("--vocab-size", type=int, default=8192, help="only used when training a new tokenizer")
    ap.add_argument("--tok-tinystories-docs", type=int, default=200_000)
    ap.add_argument("--tok-fineweb-docs", type=int, default=50_000, help="0 = TinyStories-only tokenizer")
    ap.add_argument("--max-docs", type=int, help="limit training docs (for quick tests)")
    ap.add_argument("--max-tokens", type=int, help="stop after about this many training tokens")
    ap.add_argument("--val-docs", type=int, default=2000, help="held-out docs for datasets without a val split")
    args = ap.parse_args()

    from tokenizers import Tokenizer

    if not args.tokenizer.exists():
        train_tokenizer(args.tokenizer, args.vocab_size, args.tok_tinystories_docs, args.tok_fineweb_docs)
    else:
        print(f"using existing tokenizer {args.tokenizer}")
    tok = Tokenizer.from_file(str(args.tokenizer))
    eot_id = tok.token_to_id(EOT)
    if tok.get_vocab_size() > 65535:
        raise SystemExit("vocab too large for uint16 token files")

    out = args.out or Path("data") / args.dataset
    out.mkdir(parents=True, exist_ok=True)
    spec = DATASETS[args.dataset]

    if spec["val"]:
        val_texts = stream_texts(args.dataset, spec["val"])
        train_texts = stream_texts(args.dataset, spec["train"])
        val_limit = args.max_docs and max(args.max_docs // 50, 100)
    else:
        stream = stream_texts(args.dataset, spec["train"])
        val_texts = itertools.islice(stream, args.val_docs)
        train_texts = stream  # continues after the held-out docs
        val_limit = None

    v_docs, v_tok = write_tokens(val_texts, tok, eot_id, out / "val.bin", max_docs=val_limit, desc="val")
    t_docs, t_tok = write_tokens(train_texts, tok, eot_id, out / "train.bin",
                                 max_docs=args.max_docs, max_tokens=args.max_tokens, desc="train")

    meta = {
        "dataset": args.dataset,
        "tokenizer": args.tokenizer.as_posix(),
        "vocab_size": tok.get_vocab_size(),
        "eot_id": eot_id,
        "dtype": "uint16",
        "train_docs": t_docs, "train_tokens": t_tok,
        "val_docs": v_docs, "val_tokens": v_tok,
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
