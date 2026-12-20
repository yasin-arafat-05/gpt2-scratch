"""
Reads a yaml file into (GPTConfig, TrainConfig, data dict).

    model_cfg, train_cfg, data = load_config("configs/gpt2_124m.yaml")
    model_cfg, train_cfg, data = load_config("configs/gpt2_124m.yaml", ["train.max_steps=100"])

_base_: a yaml may start with `_base_: other.yaml` (path relative to that file); its keys are
inherited and the new file overrides them. A key that does not exist in the dataclass is an error.
"""

import os

import yaml

from src.model.config import GPTConfig
from src.training.config import TrainConfig


def _merge(base: dict, new: dict) -> dict:
    out = dict(base)
    for k, v in new.items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def _read(path: str) -> dict:
    with open(path) as f:
        d = yaml.safe_load(f) or {}
    base = d.pop("_base_", None)
    if base:
        d = _merge(_read(os.path.join(os.path.dirname(path), base)), d)
    return d


def _override(d: dict, items: list) -> None:
    for item in items:
        key, value = item.split("=", 1)
        *parents, last = key.split(".")
        node = d
        for p in parents:
            node = node.setdefault(p, {})
        node[last] = yaml.safe_load(value)          # "100" -> 100, "false" -> False


def load_config(path: str, overrides: list | None = None):
    d = _read(path)
    _override(d, overrides or [])
    model_cfg = GPTConfig(**d.get("model", {}))     # unknown key -> TypeError
    train_cfg = TrainConfig(**d.get("train", {}))
    return model_cfg, train_cfg, d.get("data", {})