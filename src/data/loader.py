"""
Random batches from token arrays. Returns the get_batch(split, gen) that the trainer uses.

x = tokens[i : i+T], y = tokens[i+1 : i+T+1]   (y is x shifted one position to the left)
make_get_batch(...)             reads train.bin / val.bin (memory-mapped: a 2 GB file does not have to fit in RAM)
make_get_batch_from_arrays(...) same code for any array: used for the toy data and the tests
"""
import numpy as np
import torch

def make_get_batch_from_arrays(train, val, block_size: int, micro_batch: int):
    data = {"train": train, "val": val}
    for split, d in data.items():
        if len(d) <= block_size + 1:
            raise ValueError(f"{split} has only {len(d)} tokens, block_size is {block_size}")

    def get_batch(split: str, gen: torch.Generator):
        d = data[split]
        ix = torch.randint(len(d) - block_size, (micro_batch,), generator=gen).tolist()
        x = torch.stack([torch.from_numpy(d[i:i + block_size].astype(np.int64)) for i in ix])
        y = torch.stack([torch.from_numpy(d[i + 1:i + 1 + block_size].astype(np.int64)) for i in ix])
        return x, y
    return get_batch


def make_get_batch(train_bin: str, val_bin: str, block_size: int, micro_batch: int):
    train = np.memmap(train_bin, dtype=np.uint16, mode="r")
    val = np.memmap(val_bin, dtype=np.uint16, mode="r")
    return make_get_batch_from_arrays(train, val, block_size, micro_batch)
