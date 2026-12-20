import math
import torch
import pytest

from src.model.mlp import MLP
from src.model.gpt import GPT
from src.model.block import Block
from src.model.config import GPTConfig
from src.model.attention import CausalSelfAttention


def tiny_cfg(**kw):
    base = dict(n_embed=64, n_head=4, n_layers=2, block_size=32,
                vocab_size=100, dropout=0.0, bias=True)
    base.update(kw)
    return GPTConfig(**base)


@pytest.fixture(autouse=True)
def seed():
    torch.manual_seed(0)


# ---------- 1. Shape tests for each component ----------

def test_mlp_shape():
    x = torch.randn(2, 16, 64)
    assert MLP(tiny_cfg())(x).shape == x.shape


def test_attention_shape():
    x = torch.randn(2, 16, 64)
    assert CausalSelfAttention(tiny_cfg())(x).shape == x.shape


def test_block_shape():
    x = torch.randn(2, 16, 64)
    assert Block(tiny_cfg())(x).shape == x.shape


def test_gpt_shape_and_loss():
    m = GPT(tiny_cfg())
    idx = torch.randint(0, 100, (2, 16))
    logits, loss = m(idx, idx)
    assert logits.shape == (2, 16, 100)
    assert loss.ndim == 0                      # loss must be a scalar
    _, no_loss = m(idx)
    assert no_loss is None                     # no targets -> no loss


# ---------- 2. Causal mask: the model must not see future tokens ----------

@pytest.mark.parametrize("make", [
    lambda: CausalSelfAttention(tiny_cfg()),
    lambda: Block(tiny_cfg()),
])
def test_causal_attention_and_block(make):
    mod = make().eval()
    x = torch.randn(2, 16, 64)
    x2 = x.clone()
    x2[:, -1] = torch.randn(2, 64)             # change only the last token
    o1, o2 = mod(x), mod(x2)
    # earlier positions must be unchanged
    assert torch.allclose(o1[:, :-1], o2[:, :-1], atol=1e-6)
    # the last position must change
    assert not torch.allclose(o1[:, -1], o2[:, -1], atol=1e-6)


def test_causal_full_model():
    m = GPT(tiny_cfg()).eval()
    idx = torch.randint(0, 100, (2, 16))
    idx2 = idx.clone()
    idx2[:, -1] = (idx2[:, -1] + 1) % 100      # change only the last token
    l1, _ = m(idx)
    l2, _ = m(idx2)
    assert torch.allclose(l1[:, :-1], l2[:, :-1], atol=1e-5)


# ---------- 3. Initialization checks ----------

def test_initial_loss_near_ln_vocab():
    m = GPT(tiny_cfg())
    idx = torch.randint(0, 100, (4, 32))
    targets = torch.randint(0, 100, (4, 32))   # independent of idx
    _, loss = m(idx, targets)
    assert abs(loss.item() - math.log(100)) < 0.5


def test_init_std():
    cfg = tiny_cfg()
    m = GPT(cfg)
    blk = m.transformer.h[0]
    expected_proj = 0.02 / math.sqrt(2 * cfg.n_layers)   # scaled residual init
    assert blk.attn.c_proj.weight.std().item() == pytest.approx(expected_proj, rel=0.1)
    assert blk.mlp.c_proj.weight.std().item() == pytest.approx(expected_proj, rel=0.1)
    assert blk.attn.c_attn.weight.std().item() == pytest.approx(0.02, rel=0.1)
    assert blk.mlp.c_fc.weight.std().item() == pytest.approx(0.02, rel=0.1)


def test_bias_zero_init():
    m = GPT(tiny_cfg())
    assert torch.all(m.transformer.h[0].attn.c_attn.bias == 0)


# ---------- 4. Weight tying and parameter count ----------

def test_weight_tying():
    m = GPT(tiny_cfg())
    assert m.lm_head.weight is m.transformer.wte.weight


def test_param_count_124m():
    m = GPT(GPTConfig())                        # default config = GPT-2 small
    n = m.num_params() / 1e6
    assert 124.0 < n < 125.0, f"got {n:.2f}M (about 162M means tying is missing)"


# ---------- 5. Names must match HF gpt2 (needed for loading weights later) ----------

def test_state_dict_key_names():
    keys = set(GPT(tiny_cfg()).state_dict().keys())
    expected = {
        "transformer.wte.weight",
        "transformer.wpe.weight",
        "transformer.h.0.ln_1.weight",
        "transformer.h.0.attn.c_attn.weight",
        "transformer.h.0.attn.c_proj.weight",
        "transformer.h.0.ln_2.weight",
        "transformer.h.0.mlp.c_fc.weight",
        "transformer.h.0.mlp.c_proj.weight",
        "transformer.ln_f.weight",
        "lm_head.weight",
    }
    missing = expected - keys
    assert not missing, f"missing keys: {missing}"


# ---------- 6. Limits and behavior ----------

def test_block_size_limit():
    m = GPT(tiny_cfg(block_size=32))
    with pytest.raises(AssertionError):
        m(torch.randint(0, 100, (1, 33)))       # T > block_size must fail


def test_dropout_active_only_in_train():
    m = GPT(tiny_cfg(dropout=0.5))
    idx = torch.randint(0, 100, (2, 16))
    m.eval()
    a, _ = m(idx)
    b, _ = m(idx)
    assert torch.equal(a, b)                    # eval: deterministic
    m.train()
    c, _ = m(idx)
    d, _ = m(idx)
    assert not torch.equal(c, d)                # train: dropout makes it random


# ---------- 7. Overfit one batch (checks that training can work) ----------

def test_overfit_one_batch():
    m = GPT(tiny_cfg())
    idx = torch.randint(0, 100, (2, 16))
    targets = torch.randint(0, 100, (2, 16))
    opt = torch.optim.AdamW(m.parameters(), lr=3e-3)
    _, first = m(idx, targets)
    for _ in range(300):
        _, loss = m(idx, targets)
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert loss.item() < 0.1, f"loss {first.item():.2f} -> {loss.item():.2f}, did not drop"