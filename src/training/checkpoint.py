"""
Checkpoints for GPT-2 pretraining.

  last.pt   resumable, saved every save_interval steps and at the end:
            {step (the NEXT step to run), model, optimizer, rng, best_val, config, done}
  best.pt   weights with the lowest validation loss
  final.pt  weights after the last step

Saving writes <file>.tmp and renames it, so a power cut during saving never leaves a broken last.pt.
"""

import os
import torch
import torch.nn as nn


def save(obj, path: str) -> None:
    tmp = path + ".tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)


def load(path: str, map_location="cpu") -> dict:
    return torch.load(path, map_location=map_location, weights_only=False)


def strip_prefix(sd: dict) -> dict:
    # torch.compile adds "_orig_mod." to every key; DataParallel adds "module."
    out = {}
    for k, v in sd.items():
        for pre in ("_orig_mod.", "module."):
            if k.startswith(pre):
                k = k[len(pre):]
        out[k] = v
    return out


def load_weights(model: nn.Module, path: str, strict: bool = True) -> nn.Module:
    ck = load(path)
    sd = ck["model"] if isinstance(ck, dict) and "model" in ck else ck
    model.load_state_dict(strip_prefix(sd), strict=strict)
    return model

