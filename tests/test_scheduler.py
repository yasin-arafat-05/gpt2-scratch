import pytest
from src.training.scheduler import lr_factor

KW = dict(max_steps=1000, warmup_steps=100, warmup_start=0.01, min_lr=0.1)


def test_warmup_start():
    assert lr_factor(0, **KW) == pytest.approx(0.01)


def test_warmup_end_is_one():
    assert lr_factor(100, **KW) == pytest.approx(1.0)


def test_end_is_min_lr():
    assert lr_factor(1000, **KW) == pytest.approx(0.1)
    assert lr_factor(5000, **KW) == pytest.approx(0.1)   # past the end stays at min


def test_halfway_value():
    assert lr_factor(550, **KW) == pytest.approx(0.55)


def test_never_increases_after_warmup():
    vals = [lr_factor(s, **KW) for s in range(100, 1001)]
    assert all(a >= b for a, b in zip(vals, vals[1:]))


def test_warmup_increases():
    vals = [lr_factor(s, **KW) for s in range(0, 101)]
    assert all(a <= b for a, b in zip(vals, vals[1:]))