import glob

import pytest

from src.utils.config import load_config


def cfg_path(stem):
    hits = glob.glob(f"configs/{stem}.y*ml")        # matches .yml and .yaml
    assert hits, f"configs/{stem}.yaml (or .yml) not found, create it"
    return hits[0]


def test_debug_config_loads():
    m, t, _ = load_config(cfg_path("gpt2_debug_cpu"))
    assert m.n_layers == 2
    assert m.block_size == t.block_size
    assert t.max_lr == pytest.approx(6e-4) and isinstance(t.betas, tuple)


def test_base_is_inherited_and_overridden():
    m, t, d = load_config(cfg_path("gpt2_124m"))
    assert t.weight_decay == 0.1 and m.n_embed == 768          # weight_decay comes from lm_base
    assert d["train_bin"].endswith("train.bin")


def test_cli_override():
    _, t, _ = load_config(cfg_path("gpt2_124m"), ["train.max_steps=7"])
    assert t.max_steps == 7


def test_typo_is_an_error():
    with pytest.raises(TypeError):
        load_config(cfg_path("gpt2_124m"), ["train.max_stepz=7"])


def test_effective_batch_is_half_million_tokens():
    for f in ("gpt2_124m", "gpt2_300m"):
        _, t, _ = load_config(cfg_path(f))
        assert t.micro_batch * t.block_size * t.accum_steps == 524_288