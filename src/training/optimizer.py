"""
AdamW optimizer for GPT-2 pretraining.

Where AdamW comes from:
    Momentum  -> m_t = beta1 * m_(t-1) + (1 - beta1) * g_t           (average of gradients)
    RMSprop   -> v_t = beta2 * v_(t-1) + (1 - beta2) * g_t^2         (average of squared gradients)
    Adam      -> Momentum + RMSprop together, plus bias correction (done by PyTorch):
                 m_hat = m_t / (1 - beta1^t),  v_hat = v_t / (1 - beta2^t)
                 w = w - lr * m_hat / (sqrt(v_hat) + eps)
                 
    AdamW     -> Adam + weight decay applied directly on the weight, outside m and v:
                 w = w - lr * m_hat / (sqrt(v_hat) + eps) - lr * wd * w
                    |_______ Adam step            _______|  |__  decay __|

g_t is the gradient, t is the optimizer step number, wd is the weight decay value.

betas = (beta1, beta2)
    beta1 = 0.9   remembers about the last 10 steps of gradients (momentum).
    beta2 = 0.95  remembers about the last 20 steps of squared gradients. LLMs get sudden
                  gradient spikes, so a short memory (0.95) is steadier than 0.999.
    Rule of thumb: a beta remembers about 1 / (1 - beta) steps.
eps = 1e-8        only stops division by zero when sqrt(v) is 0.

Weight decay ("W" in AdamW): every step each weight is pulled a little toward 0
(w -= lr * wd * w), which limits overfitting. It is applied to matrices only:
    decay group    : every parameter with ndim >= 2 (Linear weights, token / position embeddings)
    no-decay group : every parameter with ndim < 2  (biases, LayerNorm weight and bias)
A LayerNorm weight starts at 1; decay would push it toward 0 and shrink the normalised output.

How the groups change the formula: the decay term uses the wd of the group the weight is in.
In the decay group wd = 0.1, so the last term is active. In the no-decay group wd = 0, so the
last term vanishes and only the Adam step remains.

Why decay is outside m and v: in the old Adam, decay was added to the gradient (g = g + wd * w)
and then divided by sqrt(v), so weights with big gradients were decayed less. AdamW keeps it
out of m and v, so every weight decays at the same rate.

The learning rate is NOT fixed here: the training loop calls set_lr() at every step
with the value from engine/schedule.py (warmup + cosine).
"""
#
# * Note: weight decay is not applied in gpt2 tranning.
#

import inspect

import torch
import torch.nn as nn


def build_optimizer(model: nn.Module, lr: float = 6e-4, weight_decay: float = 0.1,
                    betas: tuple = (0.9, 0.95), eps: float = 1e-8,
                    fused: bool | None = None, verbose: bool = True) -> torch.optim.AdamW:
    # model.parameters() returns a tied weight (wte / lm_head) only once
    params = [p for p in model.parameters() if p.requires_grad]
    decay = [p for p in params if p.ndim >= 2] #metrics
    no_decay = [p for p in params if p.ndim < 2] #vector

    groups = [
        {"params": decay, "weight_decay": weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]

    # fused AdamW is faster but CUDA only: turn it on automatically on a GPU
    if fused is None:
        fused = torch.cuda.is_available() and "fused" in inspect.signature(torch.optim.AdamW).parameters

    if verbose:
        n_decay = sum(p.numel() for p in decay)
        n_no_decay = sum(p.numel() for p in no_decay)
        print(f"[optim] decay      : {len(decay):4d} tensors, {n_decay:,} params (wd={weight_decay})")
        print(f"[optim] no decay   : {len(no_decay):4d} tensors, {n_no_decay:,} params (wd=0)")
        print(f"[optim] AdamW lr={lr} betas={betas} eps={eps} fused={fused}")

    return torch.optim.AdamW(groups, lr=lr, betas=betas, eps=eps, fused=fused)


def set_lr(optimizer: torch.optim.Optimizer, lr: float) -> None:
    for g in optimizer.param_groups:
        g["lr"] = lr
   
        
        