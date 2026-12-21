"""
GPT-2 BPE tokenizer (tiktoken). One small class, so the rest of the code never imports tiktoken directly.
A custom tokenizer (tokenizer/bpe.py, later) only has to offer the same things:
    encode(text) / encode_batch(texts) / decode(ids) / eot_token / vocab_size
"""

import tiktoken

class GPT2Tokenizer:
    def __init__(self):
        self._enc = tiktoken.get_encoding("gpt2")
        self.vocab_size = self._enc.n_vocab          # 50257
        self.eot_token = self._enc.eot_token         # 50256, <|endoftext|>

    def encode(self, text: str) -> list:
        return self._enc.encode_ordinary(text)       # special tokens inside the text are NOT interpreted

    def encode_batch(self, texts: list, num_threads: int = 2) -> list:
        return self._enc.encode_ordinary_batch(texts, num_threads=num_threads)

    def decode(self, ids: list) -> str:
        return self._enc.decode(ids)

