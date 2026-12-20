import torch
from src.model.config import GPTConfig
from src.model.gpt import GPT


def tiny():
    cfg = GPTConfig(n_embed=64, n_head=4, n_layers=2, block_size=32,
                    vocab_size=100, dropout=0.0, bias=True)
    return GPT(cfg).eval()


def test_generate_length():
    m = tiny()
    idx = torch.randint(0, 100, (2, 5))
    out = m.generate(idx, max_new_tokens=10)
    assert out.shape == (2, 15)
    assert torch.equal(out[:, :5], idx)          # prompt unchanged


def test_generate_same_seed_same_output():
    m = tiny()
    idx = torch.randint(0, 100, (1, 5))
    torch.manual_seed(0); a = m.generate(idx, 10, top_k=10)
    torch.manual_seed(0); b = m.generate(idx, 10, top_k=10)
    assert torch.equal(a, b)


def test_top_k_1_is_greedy():
    m = tiny()
    idx = torch.randint(0, 100, (1, 5))
    torch.manual_seed(0); a = m.generate(idx, 10, top_k=1)
    torch.manual_seed(1); b = m.generate(idx, 10, top_k=1)
    assert torch.equal(a, b)                     # seed does not matter


def test_long_prompt_beyond_block_size():
    m = tiny()
    idx = torch.randint(0, 100, (1, 40))         # 40 > block_size 32
    out = m.generate(idx, max_new_tokens=5)
    assert out.shape == (1, 45)


def test_tokens_in_vocab_range():
    m = tiny()
    idx = torch.randint(0, 100, (2, 5))
    out = m.generate(idx, 20, top_k=5)
    assert out.min() >= 0 and out.max() < 100
    