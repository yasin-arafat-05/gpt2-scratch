"""
Train one GPT-2 run.

usage:
python train.py --config configs/gpt2_debug_cpu.yml --toy
python train.py --config configs/gpt2_debug_cpu.yml --toy --epochs 2
python train.py --config configs/gpt2_124m.yaml
python train.py --config configs/gpt2_124m.yaml --epochs 0.5
python train.py --config configs/gpt2_124m.yaml train.max_steps=500 train.micro_batch=2 seed=1
python train.py --config configs/gpt2_124m.yaml --max_steps 500 --micro_batch 2 --accum_steps 256

Re-running the same command resumes from runs/<name>_s<seed>/last.pt automatically.

Steps and epochs: there is no epoch loop, the unit is the optimizer STEP.
    tokens per step = micro_batch * block_size * accum_steps
    steps per epoch = (number of tokens in the training data) / tokens per step
    epochs          = max_steps / steps per epoch
Give train.max_steps directly, or give train.epochs (--epochs) and max_steps is computed:
    max_steps = ceil(epochs * tokens in training data / tokens per step)
The training data is train.bin, or with --toy a small synthetic stream (--toy_tokens long, default 12,800).
Batches are random windows of the data, so an epoch here is approximate: some tokens are seen more
than once, some not at all. The run prints its total number of epochs at the start.

arguments:
--config        YAML file (required)
overrides       any number of dotted key=value pairs (YAML values), e.g. train.amp=none model.n_layers=6
--toy           synthetic data (token i+1 = token i + 1, mod 7): checks the whole pipeline without any dataset
--toy_tokens N  length of the toy training data (default 12800)
--epochs X      same as train.epochs=X (a float, e.g. 0.5); overrides train.max_steps
--max_steps N   same as train.max_steps=N        --micro_batch N  same as train.micro_batch=N
--accum_steps N same as train.accum_steps=N      --seed N         same as train.seed=N
--device D      same as train.device=D           --out DIR        same as train.out_dir=DIR
--name NAME     same as train.name=NAME
--fresh         ignore last.pt and start from step 0 (the old files of that run folder are overwritten)

writes runs/<name>_s<seed>/:
  config.json, train_log.csv, val_log.csv, last.pt, best.pt, final.pt
"""

import argparse
import math

import numpy as np
import torch

from src.data.loader import make_get_batch_from_arrays
from src.model.gpt import GPT
from src.training.trainer import fit
from src.utils.config import load_config

SHORTCUTS = {          # command line flag -> config key
    "epochs": "train.epochs",
    "max_steps": "train.max_steps",
    "micro_batch": "train.micro_batch",
    "accum_steps": "train.accum_steps",
    "seed": "train.seed",
    "device": "train.device",
    "out": "train.out_dir",
    "name": "train.name",
}


def get_args():
    p = argparse.ArgumentParser(description="Train one GPT-2 run")
    p.add_argument("--config", required=True)
    p.add_argument("--toy", action="store_true")
    p.add_argument("--toy_tokens", type=int, default=12_800)
    p.add_argument("--fresh", action="store_true")
    p.add_argument("--epochs", type=float)
    p.add_argument("--max_steps", type=int)
    p.add_argument("--micro_batch", type=int)
    p.add_argument("--accum_steps", type=int)
    p.add_argument("--seed", type=int)
    p.add_argument("--device")
    p.add_argument("--out")
    p.add_argument("--name")
    a, rest = p.parse_known_args()          # key.sub=value may stand anywhere
    bad = [r for r in rest if "=" not in r]
    if bad:
        p.error(f"unknown arguments: {bad}")
    a.overrides = rest
    return a


def main():
    args = get_args()
    overrides = list(args.overrides)
    for flag, key in SHORTCUTS.items():
        if getattr(args, flag) is not None:
            overrides.append(f"{key}={getattr(args, flag)}")

    model_cfg, train_cfg, data = load_config(args.config, overrides)
    assert model_cfg.block_size == train_cfg.block_size, (
        f"model.block_size ({model_cfg.block_size}) != train.block_size ({train_cfg.block_size})")

    # ---- the data: real token files, or a small synthetic stream (same code path for both)
    if args.toy:
        train_data = (np.arange(args.toy_tokens) % 7).astype(np.uint16)
        val_data = (np.arange(4_000) % 7).astype(np.uint16)
        print(f"[train] TOY data: {len(train_data):,} synthetic tokens (val is the same pattern, "
              f"so the val loss says nothing about generalisation)")
    else:
        train_data = np.memmap(data["train_bin"], dtype=np.uint16, mode="r")   # uint16: vocab < 65536
        val_data = np.memmap(data["val_bin"], dtype=np.uint16, mode="r")
    n_tokens = len(train_data)
    get_batch = make_get_batch_from_arrays(train_data, val_data, train_cfg.block_size, train_cfg.micro_batch)

    # ---- steps and epochs: one formula for toy and real data
    tokens_per_step = train_cfg.micro_batch * train_cfg.block_size * train_cfg.accum_steps
    if train_cfg.epochs > 0:
        train_cfg.max_steps = math.ceil(train_cfg.epochs * n_tokens / tokens_per_step)
    print(f"train tokens={n_tokens:,}  tokens/step={tokens_per_step:,}  steps/epoch={n_tokens / tokens_per_step:.1f}  "
          f"max_steps={train_cfg.max_steps}  = {train_cfg.max_steps * tokens_per_step / n_tokens:.2f} epochs")

    torch.manual_seed(train_cfg.seed)
    model = GPT(model_cfg)
    print(f"config={args.config}  params={model.num_params() / 1e6:.1f}M  "
          f"total tokens={tokens_per_step * train_cfg.max_steps / 1e9:.3f}B")

    fit(model, train_cfg, get_batch, resume=not args.fresh, n_train_tokens=n_tokens)


if __name__ == "__main__":
    main()
    
    