import numpy as np
import torch

from src.data.loader import make_get_batch, make_get_batch_from_arrays
from src.data.prepare import tokenize_docs
from src.tokenizer.gpt2_tiktoken import GPT2Tokenizer


def test_tokenize_docs_adds_eot_and_roundtrips():
    tok = GPT2Tokenizer()
    docs = tokenize_docs(["Hello world", "Second document."], tok)
    assert all(d.dtype == np.uint16 and d[0] == tok.eot_token for d in docs)
    assert tok.decode(docs[0][1:].tolist()) == "Hello world"


def test_tokenizer_basics():
    tok = GPT2Tokenizer()
    assert tok.vocab_size == 50257 and tok.eot_token == 50256
    assert tok.decode(tok.encode("The quick brown fox")) == "The quick brown fox"


def make_bins(tmp_path, n=5000):
    a = (np.arange(n) % 1000).astype(np.uint16)
    a.tofile(tmp_path / "train.bin")
    a[:2000].tofile(tmp_path / "val.bin")
    return str(tmp_path / "train.bin"), str(tmp_path / "val.bin")


def test_batch_shapes_and_shift(tmp_path):
    tr, va = make_bins(tmp_path)
    x, y = make_get_batch(tr, va, 32, 4)("train", torch.Generator().manual_seed(0))
    assert x.shape == y.shape == (4, 32) and x.dtype == torch.long
    assert torch.equal(y, (x + 1) % 1000)               # data is arange % 1000, so y = x + 1


def test_same_seed_same_batch_and_in_range(tmp_path):
    tr, va = make_bins(tmp_path)
    get_batch = make_get_batch(tr, va, 32, 4)
    a, _ = get_batch("val", torch.Generator().manual_seed(1))
    b, _ = get_batch("val", torch.Generator().manual_seed(1))
    assert torch.equal(a, b) and a.min() >= 0 and a.max() < 1000


def test_from_arrays_works_for_toy_data():
    arr = (np.arange(1000) % 7).astype(np.uint16)
    x, y = make_get_batch_from_arrays(arr, arr, 16, 3)("train", torch.Generator().manual_seed(0))
    assert torch.equal(y, (x + 1) % 7)
    