import torch

from src.model.config import GPTConfig
from src.model.gpt import GPT
from src.training.config import TrainConfig
from src.training.trainer import fit

B, T, V = 4, 16, 100


def tiny_model():
    torch.manual_seed(0)
    return GPT(GPTConfig(n_embed=64, n_head=4, n_layers=2, block_size=T, vocab_size=V,
                         dropout=0.0, bias=True))


def pattern_batch(split, gen):
    seq = torch.arange(T + 1) % 7                       # fixed, learnable pattern
    x = seq[:-1].repeat(B, 1)
    y = seq[1:].repeat(B, 1)
    return x, y


def random_batch(split, gen):
    d = torch.randint(0, V, (B, T + 1), generator=gen)
    return d[:, :-1], d[:, 1:]


def cfg(tmp_path, **kw):
    base = dict(name="t", out_dir=str(tmp_path), device="cpu", amp="none",
                max_steps=20, warmup_steps=2, max_lr=3e-3, micro_batch=B, accum_steps=2,
                block_size=T, eval_interval=10, eval_iters=2, log_interval=5, save_interval=5)
    base.update(kw)
    return TrainConfig(**base)


def test_loss_goes_down(tmp_path):
    r = fit(tiny_model(), cfg(tmp_path, max_steps=150, warmup_steps=10), pattern_batch)
    assert r["status"] == "finished"
    assert r["final_loss"] < 0.5 * r["first_loss"], r


def test_exact_resume(tmp_path):
    # run A: 20 steps in one go
    m_a = tiny_model()
    fit(m_a, cfg(tmp_path, name="a"), random_batch)

    # run B: stop at step 10, then run the same command again
    m_b = tiny_model()
    r1 = fit(m_b, cfg(tmp_path, name="b", stop_at_step=10), random_batch)
    assert r1["status"] == "stopped"
    m_b2 = tiny_model()                                  # fresh model, weights come from last.pt
    r2 = fit(m_b2, cfg(tmp_path, name="b", stop_at_step=0), random_batch)
    assert r2["status"] == "finished"

    for (k, a), (_, b) in zip(m_a.state_dict().items(), m_b2.state_dict().items()):
        assert torch.allclose(a, b, atol=1e-6), k


def test_finished_run_is_not_repeated(tmp_path):
    fit(tiny_model(), cfg(tmp_path), random_batch)
    r = fit(tiny_model(), cfg(tmp_path), random_batch)
    assert r["status"] == "already_done"