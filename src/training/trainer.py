r"""
Training loop for GPT-2 pretraining (step based, no epochs).

    result = fit(model, cfg, get_batch, n_train_tokens=...)

get_batch(split, gen) -> (x, y), both (micro_batch, block_size) long tensors.
    split is "train" or "val"; gen is a torch.Generator, so batch order can be resumed exactly.

One optimizer step:
    1. lr = max_lr * lr_factor(step)            (warmup + cosine, set at every step)
    2. every eval_interval steps: validation loss, perplexity, best.pt
    3. zero_grad once, then accum_steps micro-batches: forward under bf16 autocast,
       (loss / accum_steps).backward()
    4. clip the gradient norm, optimizer.step()
    5. log loss, lr, grad norm, tokens/sec; stop if the loss is not finite
    6. every save_interval steps: last.pt (model, optimizer, RNG states, next step)

Epochs: if n_train_tokens > 0, the run prints "===== epoch N done =====" every time the tokens seen
(done_steps * tokens_per_step) cross a multiple of n_train_tokens. It is computed from the step number
only, so it is correct after a resume too. Batches are random windows, so an epoch is approximate.

Run folder: <out_dir>/<name>_s<seed>/ with config.json, train_log.csv, val_log.csv,
last.pt (resumable), best.pt (lowest val loss), final.pt (after the last step).
Run the same command again after a crash: it continues from last.pt.
Returns {'run_dir', 'status' (finished | stopped | already_done), 'best_val', 'first_loss', 'final_loss'}.
"""

import contextlib
import dataclasses
import json
import math
import os
import random
import time

import torch
import torch.nn as nn

from src.training import checkpoint as ckpt
from src.training.config import TrainConfig
from src.training.loggers import CSVLogger
from src.training.optimizer import build_optimizer, set_lr
from src.training.scheduler import lr_factor


def pick_device(name: str = "auto") -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dev = torch.device(name)
    if dev.type == "cuda" and not torch.cuda.is_available():
        raise SystemExit(f"device={name} but no CUDA GPU is available")
    return dev


def amp_context(amp: str, device: torch.device):
    """Returns a function that gives a fresh autocast context (or a no-op)."""
    if amp == "none":
        return contextlib.nullcontext
    if amp == "bf16":
        return lambda: torch.autocast(device.type, dtype=torch.bfloat16)
    raise ValueError(f"unknown amp {amp}")


def get_rng_state(gen: torch.Generator) -> dict:
    return {
        "gen": gen.get_state(),
        "cpu": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        "py": random.getstate(),
    }


def set_rng_state(s: dict, gen: torch.Generator) -> None:
    gen.set_state(s["gen"])
    torch.set_rng_state(s["cpu"])
    if s["cuda"] is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(s["cuda"])
    random.setstate(s["py"])


@torch.no_grad()
def estimate_loss(model: nn.Module, get_batch, cfg: TrainConfig, device, amp) -> float:
    """Mean loss over eval_iters validation batches. A fixed generator gives the SAME
    validation batches at every evaluation, so the numbers can be compared over time."""
    model.eval()
    g = torch.Generator().manual_seed(1234)
    total = 0.0
    for _ in range(cfg.eval_iters):
        x, y = get_batch("val", g)
        x, y = x.to(device), y.to(device)
        with amp():
            _, loss = model(x, y)
        total += loss.item()
    model.train()
    return total / cfg.eval_iters


def fit(model: nn.Module, cfg: TrainConfig, get_batch, resume: bool = True,
        n_train_tokens: int = 0) -> dict:
    torch.manual_seed(cfg.seed)
    random.seed(cfg.seed)
    device = pick_device(cfg.device)
    amp = amp_context(cfg.amp, device)

    run_dir = os.path.join(cfg.out_dir, f"{cfg.name}_s{cfg.seed}")
    os.makedirs(run_dir, exist_ok=True)
    last_path = os.path.join(run_dir, "last.pt")

    model.to(device)
    raw_model = model                                    # always save THIS one (not the compiled one)
    optimizer = build_optimizer(raw_model, lr=cfg.max_lr, weight_decay=cfg.weight_decay,
                                betas=tuple(cfg.betas), verbose=True)
    gen = torch.Generator().manual_seed(cfg.seed)        # training batch order

    # ---- resume
    start_step, best_val = 0, float("inf")
    resumed = resume and os.path.exists(last_path)
    if resumed:
        ck = ckpt.load(last_path, map_location="cpu")    # cpu: RNG states must stay on cpu
        if ck.get("done"):
            print(f"{run_dir} is already finished (done=True). Delete the folder to train again.")
            return {"run_dir": run_dir, "status": "already_done", "best_val": ck["best_val"],
                    "first_loss": None, "final_loss": None}
        raw_model.load_state_dict(ck["model"])
        optimizer.load_state_dict(ck["optimizer"])
        set_rng_state(ck["rng"], gen)
        start_step, best_val = ck["step"], ck["best_val"]
        print(f"Resumed from {last_path} at step {start_step}")

    with open(os.path.join(run_dir, "config.json"), "w") as f:
        json.dump(dataclasses.asdict(cfg), f, indent=2)

    train_log = CSVLogger(os.path.join(run_dir, "train_log.csv"),
                          ["step", "loss", "lr", "grad_norm", "tokens_per_sec", "mem_gb"],
                          resume_step=start_step if resumed else None)
    val_log = CSVLogger(os.path.join(run_dir, "val_log.csv"),
                        ["step", "val_loss", "perplexity", "best", "sec"],
                        resume_step=start_step if resumed else None)

    if cfg.compile:
        model = torch.compile(raw_model)

    tokens_per_step = cfg.micro_batch * cfg.block_size * cfg.accum_steps
    msg = (f"run={run_dir} device={device} amp={cfg.amp} steps={start_step}->{cfg.max_steps} "
           f"tokens/step={tokens_per_step:,}")
    if n_train_tokens > 0:
        msg += f"  epochs={cfg.max_steps * tokens_per_step / n_train_tokens:.2f} (1 epoch = {n_train_tokens:,} tokens)"
    print(msg)

    def last_state(next_step: int, done: bool) -> dict:
        return {"step": next_step, "model": raw_model.state_dict(), "optimizer": optimizer.state_dict(),
                "rng": get_rng_state(gen), "best_val": best_val, "done": done,
                "config": dataclasses.asdict(cfg)}

    def validate(step: int) -> None:
        nonlocal best_val
        t0 = time.time()
        val = estimate_loss(model, get_batch, cfg, device, amp)
        improved = val < best_val
        if improved:
            best_val = val
            ckpt.save(raw_model.state_dict(), os.path.join(run_dir, "best.pt"))
        ppl = math.exp(min(val, 20.0))
        val_log.log({"step": step, "val_loss": val, "perplexity": ppl, "best": int(improved),
                     "sec": time.time() - t0})
        print(f"[val] step {step}  val_loss {val:.4f}  ppl {ppl:.2f}" + ("  *best*" if improved else ""))

    model.train()
    first_loss, loss_val, status = None, None, "finished"
    for step in range(start_step, cfg.max_steps):
        t0 = time.time()

        # 1. learning rate for this step
        lr = cfg.max_lr * lr_factor(step, cfg.max_steps, cfg.warmup_steps, min_lr=cfg.min_lr)
        set_lr(optimizer, lr)

        # 2. validation
        if step % cfg.eval_interval == 0:
            validate(step)

        # 3. accumulate gradients over accum_steps micro-batches
        optimizer.zero_grad(set_to_none=True)
        loss_accum = torch.zeros((), device=device)
        for _ in range(cfg.accum_steps):
            x, y = get_batch("train", gen)
            x, y = x.to(device), y.to(device)
            with amp():
                _, loss = model(x, y)
            loss = loss / cfg.accum_steps
            loss_accum += loss.detach()
            loss.backward()

        # 4. clip (returns the norm) and step
        grad_norm = torch.nn.utils.clip_grad_norm_(
            raw_model.parameters(), cfg.grad_clip if cfg.grad_clip > 0 else float("inf"))
        optimizer.step()

        # 5. log
        if device.type == "cuda":
            torch.cuda.synchronize()
        dt = time.time() - t0
        loss_val = loss_accum.item()
        if not math.isfinite(loss_val):
            raise RuntimeError(f"Loss is {loss_val} at step {step}; stopping.")
        if first_loss is None:
            first_loss = loss_val
        done_steps = step + 1
        if step % cfg.log_interval == 0 or step == cfg.max_steps - 1:
            tps = tokens_per_step / dt
            mem = torch.cuda.max_memory_allocated(device) / 2 ** 30 if device.type == "cuda" else 0.0
            train_log.log({"step": step, "loss": loss_val, "lr": lr, "grad_norm": float(grad_norm),
                           "tokens_per_sec": tps, "mem_gb": mem})
            ep_txt = f"  ep {done_steps * tokens_per_step / n_train_tokens:.2f}" if n_train_tokens > 0 else ""
            print(f"step {step}/{cfg.max_steps}  loss {loss_val:.4f}  lr {lr:.2e}  "
                  f"norm {float(grad_norm):.2f}  {tps:,.0f} tok/s  mem {mem:.1f}GB{ep_txt}")

        # 5b. epoch boundary: a multiple of n_train_tokens was crossed during this step
        if n_train_tokens > 0:
            ep_now = done_steps * tokens_per_step // n_train_tokens
            ep_before = step * tokens_per_step // n_train_tokens
            if ep_now > ep_before:
                print(f"===== epoch {ep_now} done (step {done_steps}, train loss {loss_val:.4f}) =====")
                if cfg.save_every_epochs and ep_now % cfg.save_every_epochs == 0:
                    ckpt.save(raw_model.state_dict(), os.path.join(run_dir, f"epoch_{ep_now}.pt"))
                    print(f"saved epoch_{ep_now}.pt")

        # 6. save (the value stored is the NEXT step to run)
        if cfg.save_interval and done_steps % cfg.save_interval == 0 and done_steps < cfg.max_steps:
            ckpt.save(last_state(done_steps, done=False), last_path)
        if cfg.stop_at_step and done_steps >= cfg.stop_at_step and done_steps < cfg.max_steps:
            ckpt.save(last_state(done_steps, done=False), last_path)
            print(f"Stopped after step {done_steps} (stop_at_step). Run the same command to continue.")
            return {"run_dir": run_dir, "status": "stopped", "best_val": best_val,
                    "first_loss": first_loss, "final_loss": loss_val}

    # ---- end of training
    validate(cfg.max_steps)
    ckpt.save(raw_model.state_dict(), os.path.join(run_dir, "final.pt"))
    ckpt.save(last_state(cfg.max_steps, done=True), last_path)
    if n_train_tokens > 0:
        print(f"Total epochs seen: {cfg.max_steps * tokens_per_step / n_train_tokens:.2f}")
    print(f"Training finished. best val_loss {best_val:.4f}. Weights: {os.path.join(run_dir, 'final.pt')}")
    return {"run_dir": run_dir, "status": status, "best_val": best_val,
            "first_loss": first_loss, "final_loss": loss_val}
    
    
    