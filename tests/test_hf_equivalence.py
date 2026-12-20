import pytest
import torch

transformers = pytest.importorskip("transformers")   # skip if not installed

from transformers import GPT2LMHeadModel
from src.model.gpt import GPT


@pytest.fixture(scope="module")
def models():
    hf = GPT2LMHeadModel.from_pretrained("gpt2").eval()
    mine = GPT.from_pretrained("gpt2").eval()
    return hf, mine


def test_logits_match_hf(models):
    hf, mine = models
    torch.manual_seed(0)
    idx = torch.randint(0, 50257, (2, 32))
    with torch.no_grad():
        a = hf(idx).logits
        b, _ = mine(idx)
    max_diff = (a - b).abs().max().item()
    assert max_diff < 1e-3, f"max logit diff {max_diff}"


def test_loss_matches_hf(models):
    hf, mine = models
    torch.manual_seed(0)
    idx = torch.randint(0, 50257, (2, 32))
    with torch.no_grad():
        hf_loss = hf(idx, labels=idx).loss     # HF shifts labels internally
        logits, _ = mine(idx[:, :-1], idx[:, 1:])
        _, my_loss = mine(idx[:, :-1], idx[:, 1:])
    assert my_loss.item() == pytest.approx(hf_loss.item(), rel=1e-3)
    