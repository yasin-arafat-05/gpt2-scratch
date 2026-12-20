from src.model.config import GPTConfig
from src.model.gpt import GPT
from src.training.optimizer import build_optimizer, set_lr


def tiny():
    return GPT(GPTConfig(n_embed=64, n_head=4, n_layers=2, block_size=32,
                         vocab_size=100, dropout=0.0, bias=True))


def test_two_groups_and_decay_values():
    opt = build_optimizer(tiny(), weight_decay=0.1, verbose=False)
    assert len(opt.param_groups) == 2
    assert opt.param_groups[0]["weight_decay"] == 0.1
    assert opt.param_groups[1]["weight_decay"] == 0.0


def test_groups_split_by_ndim():
    opt = build_optimizer(tiny(), verbose=False)
    assert all(p.ndim >= 2 for p in opt.param_groups[0]["params"])
    assert all(p.ndim < 2 for p in opt.param_groups[1]["params"])


def test_no_param_missing_or_twice():
    m = tiny()
    opt = build_optimizer(m, verbose=False)
    n = sum(p.numel() for g in opt.param_groups for p in g["params"])
    assert n == m.num_params()          # a missing parameter would never train


def test_set_lr():
    opt = build_optimizer(tiny(), lr=1e-3, verbose=False)
    set_lr(opt, 5e-4)
    assert all(g["lr"] == 5e-4 for g in opt.param_groups)