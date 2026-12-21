"""
FineWeb-Edu (streamed) -> GPT-2 BPE tokens -> <out>/{train,val}.bin + meta.json

usage:
python -m src.data.prepare --max_tokens 205000000                  # -> dataset/fineweb_edu_200M/
python -m src.data.prepare --max_tokens 1005000000 --threads 8     # -> dataset/fineweb_edu_1B/
python -m src.data.prepare                                         # 100M total -> dataset/fineweb_edu_95M/
python -m src.data.prepare --max_tokens 2000000 --val_tokens 200000 --out dataset/tiny

The folder name comes from the number of TRAIN tokens asked for (max_tokens - val_tokens), so every
size gets its own folder and a bigger run never touches a smaller one. --out overrides the name.
Then train with:  python train.py --config <config> --data <that folder> --epochs 1

Each document is written as  <|endoftext|> + tokens  (the end-of-text token separates documents).
The first documents of the stream go to val.bin until val_tokens is reached, the rest go to train.bin.
A document is never split between the two, so val and train never share a document.
The stream order is fixed (no shuffling), so the same command always gives the same split.
Tokens are stored as uint16 (GPT-2 vocab 50257 < 65536): 2 bytes per token, 1B tokens = 2 GB.
meta.json has the exact token counts (they can be a little above the request: documents are not cut).

If train.bin already exists in the folder the script stops (so a finished multi-hour run is not
destroyed by accident); pass --overwrite to rebuild. An interrupted run has to start again.
"""

import argparse
import json
import os
import time
import warnings
import numpy as np

from src.tokenizer.gpt2_tiktoken import GPT2Tokenizer

warnings.filterwarnings("ignore")

DATA_ROOT = "dataset"    # project-root folder where every prepared dataset goes

def size_label(n: int) -> str:
    """200_000_000 -> '200M', 1_000_000_000 -> '1B', 1_800_000 -> '1.8M'."""
    return f"{n / 1e9:g}B" if n >= 1e9 else f"{n / 1e6:g}M"


def default_out(dataset: str, max_tokens: int, val_tokens: int) -> str:
    name = dataset.split("/")[-1].replace("-", "_")          # HuggingFaceFW/fineweb-edu -> fineweb_edu
    return os.path.join(DATA_ROOT, f"{name}_{size_label(max_tokens - val_tokens)}")

def tokenize_docs(texts, tok, num_threads=2) -> list:
    """list of strings -> list of uint16 arrays, each one starting with the end-of-text token."""
    out = []
    for toks in tok.encode_batch(texts, num_threads=num_threads):
        arr = np.array([tok.eot_token] + toks, dtype=np.int64)
        assert arr.max() < 2 ** 16, "token id does not fit in uint16"
        out.append(arr.astype(np.uint16))
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--max_tokens", type=int, default=100_000_000, help="val + train tokens in total")
    p.add_argument("--val_tokens", type=int, default=5_000_000)
    p.add_argument("--out", default="", help="output folder (default: data/processed/<dataset>_<train size>)")
    p.add_argument("--dataset", default="HuggingFaceFW/fineweb-edu")
    p.add_argument("--subset", default="sample-10BT")
    p.add_argument("--batch_docs", type=int, default=512)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--overwrite", action="store_true")
    a = p.parse_args()
    assert 0 < a.val_tokens < a.max_tokens

    out = a.out or default_out(a.dataset, a.max_tokens, a.val_tokens)
    train_path, val_path = os.path.join(out, "train.bin"), os.path.join(out, "val.bin")
    if os.path.exists(train_path) and not a.overwrite:
        raise SystemExit(f"{train_path} already exists. Use --overwrite to rebuild it, or another --out.")

    from datasets import load_dataset                  # imported here so the tests do not need it
    os.makedirs(out, exist_ok=True)
    print(f"output folder: {out}")
    tok = GPT2Tokenizer()
    ds = load_dataset(a.dataset, name=a.subset, split="train", streaming=True)

    counts = {"val": 0, "train": 0}
    n_docs = 0
    t0 = time.time()
    last_print = 0
    with open(val_path, "wb") as fv, open(train_path, "wb") as ft:
        files = {"val": fv, "train": ft}
        buf = []

        def flush():
            nonlocal n_docs, last_print
            for arr in tokenize_docs(buf, tok, a.threads):
                split = "val" if counts["val"] < a.val_tokens else "train"
                arr.tofile(files[split])
                counts[split] += len(arr)
                n_docs += 1
            buf.clear()
            total = counts["val"] + counts["train"]
            if total - last_print >= 5_000_000:
                last_print = total
                print(f"{total / 1e6:7.1f}M / {a.max_tokens / 1e6:.0f}M tokens  docs={n_docs:,}  "
                      f"{total / (time.time() - t0):,.0f} tok/s", flush=True)

        for doc in ds:
            buf.append(doc["text"])
            if len(buf) >= a.batch_docs:
                flush()
                if counts["val"] + counts["train"] >= a.max_tokens:
                    break
        if buf and counts["val"] + counts["train"] < a.max_tokens:
            flush()

    meta = {"tokenizer": "gpt2 (tiktoken)", "vocab_size": tok.vocab_size, "dtype": "uint16",
            "eot_token": tok.eot_token, "dataset": f"{a.dataset}/{a.subset}",
            "val_tokens": counts["val"], "train_tokens": counts["train"], "documents": n_docs}
    with open(os.path.join(out, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print(f"done in {(time.time() - t0) / 60:.1f} min: train={counts['train']:,} val={counts['val']:,} tokens -> {out}")
    print(f"train with:  python train.py --config <config> --data {out} --epochs 1")


if __name__ == "__main__":
    main()

    