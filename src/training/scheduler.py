r"""
Learning-rate schedule for GPT-2 pretraining: warmup + cosine decay.

A pure function of the optimizer step. There is no scheduler object with hidden state,
so a resumed run gets exactly the same LR.

    lr = base_lr * lr_factor(step, max_steps, warmup_steps, ...)

  warmup  (step < warmup_steps): the factor rises linearly from warmup_start to 1.
          Early weights are random and gradients are messy, so a big LR at the start can
          throw the model into a bad region. warmup_start = 0 would waste step 0 (LR = 0).
  cosine  (after warmup): the factor falls from 1 to min_lr along half a cosine curve.
          t = progress after warmup (0 -> 1), factor = min_lr + (1 - min_lr) * 0.5 * (1 + cos(pi * t))
          min_lr is a FRACTION of the base LR (0.1 -> the LR ends at 10% of base_lr).
  constant: the factor stays at 1 after warmup.

Typical GPT-2 124M values: base_lr 6e-4, min_lr 0.1, warmup 100-700 steps.
Call set_lr(optimizer, base_lr * lr_factor(...)) at every step.
"""

import math


def lr_factor(step: int, max_steps: int, warmup_steps: int,
              warmup_start: float = 0.01, min_lr: float = 0.1,name: str = "cosine") -> float:
    if step < warmup_steps:
        return warmup_start + (1 - warmup_start) * step / warmup_steps
    if name == "constant":
        return 1.0
    if name == "cosine":
        t = min(1.0, (step - warmup_steps) / max(1, max_steps - warmup_steps))
        return min_lr + (1 - min_lr) * 0.5 * (1 + math.cos(math.pi * t))
    raise ValueError(f"unknown schedule {name}")
