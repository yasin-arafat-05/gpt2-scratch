"""
Test a trained GPT-2 checkpoint: sample text, compare with OpenAI's gpt2, look at next-token probabilities.

usage (project root):
python -m scripts.test_model --run runs/<run-folder>                            # built-in prompts, final.pt
python -m scripts.test_model --run runs/<run-folder> --prompt "The capital of France is"
python -m scripts.test_model --run runs/<run-folder> --compare --next           # + OpenAI gpt2, + top next tokens
python -m scripts.test_model --run runs/<run-folder> --interactive              # type your own prompts
python -m scripts.test_model --run runs/<run-folder> --ckpt best.pt --temperature 0   # temperature 0 = greedy

arguments:
--run           run folder (needed)
--ckpt          file in the run folder (final.pt | best.pt | last.pt | step_*.pt) or a full path. Default final.pt
--prompt        a prompt (repeat the flag for several); default: a few built-in prompts
--num_samples   samples per prompt (sample k uses seed + k)
--max_new_tokens, --temperature, --top_k, --seed      sampling settings
--device        auto (default) | cpu | cuda
--n_head        only if the model does not use 64-dim heads (default: n_embed // 64, true for 124M and 300M)
--compare       also run OpenAI's pretrained gpt2 with the same prompts and seeds
--next          also print the 8 most likely next tokens after each prompt
--interactive   type prompts (commands:  :temp 0.7  :len 100  :topk 40  :next  :quit)
--save          append everything to <run>/test_samples.txt

This is a BASE model: it continues your text, it does not answer questions like a chat model.
The model size is read from the weights, so no --config is needed. The text is cut at the first
<|endoftext|> the model writes.
"""

import argparse
import os
import sys
import time

import torch

from src.model.config import GPTConfig
from src.model.gpt import GPT
from src.tokenizer.gpt2_tiktoken import GPT2Tokenizer
from src.training import checkpoint as ckpt

DEFAULT_PROMPTS = [
    "The capital of France is",
    "Photosynthesis is the process by which",
    "In 1969, Neil Armstrong",
    "Machine learning is a field of",
    "The three main causes of the French Revolution were",
    "Once upon a time, there was a little robot who",
    "Q: What is the largest planet in our solar system?\nA:",
    "def fibonacci(n):",
]


def get_args():
    p = argparse.ArgumentParser(description="Test a trained GPT-2 checkpoint")
    p.add_argument("--run", required=True)
    p.add_argument("--ckpt", default="final.pt")
    p.add_argument("--prompt", action="append")
    p.add_argument("--num_samples", type=int, default=2)
    p.add_argument("--max_new_tokens", type=int, default=80)
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--top_k", type=int, default=50)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    p.add_argument("--n_head", type=int, default=0)
    p.add_argument("--compare", action="store_true")
    p.add_argument("--next", action="store_true")
    p.add_argument("--interactive", action="store_true")
    p.add_argument("--save", action="store_true")
    return p.parse_args()


def find_checkpoint(run: str, ckpt_arg: str) -> str:
    path = ckpt_arg if os.path.isfile(ckpt_arg) else os.path.join(run, ckpt_arg)
    if not os.path.isfile(path):
        found = sorted(f for f in os.listdir(run) if f.endswith(".pt")) if os.path.isdir(run) else []
        raise SystemExit(f"checkpoint not found: {path}\n.pt files in '{run}': {found or 'none (is --run right?)'}")
    return path


def infer_config(sd: dict, n_head: int = 0) -> GPTConfig:
    """Model size from the weight shapes. Heads cannot be read from shapes: default n_embed // 64."""
    vocab_size, n_embed = sd["transformer.wte.weight"].shape
    block_size = sd["transformer.wpe.weight"].shape[0]
    n_layers = 1 + max(int(k.split(".")[2]) for k in sd if k.startswith("transformer.h."))
    return GPTConfig(block_size=block_size, vocab_size=vocab_size, n_layers=n_layers,
                     n_head=n_head or n_embed // 64, n_embed=n_embed, dropout=0.0,
                     bias="transformer.h.0.attn.c_attn.bias" in sd)


def load_my_model(run: str, ckpt_name: str, n_head: int):
    path = find_checkpoint(run, ckpt_name)
    raw = ckpt.load(path, map_location="cpu")
    note = ""
    if isinstance(raw, dict) and isinstance(raw.get("model"), dict):             # last.pt
        sd = raw["model"]
        note = f", saved after {raw['step']} steps"
    else:                                                                         # best.pt / final.pt: weights only
        sd = raw
    sd = ckpt.strip_prefix(sd)
    cfg = infer_config(sd, n_head)
    model = GPT(cfg)
    model.load_state_dict(sd)
    return model, f"{path}{note}  [layers={cfg.n_layers} heads={cfg.n_head} embed={cfg.n_embed} block={cfg.block_size}]"


def settings_text(s: dict) -> str:
    temp = "greedy" if s["temperature"] <= 0 else f"temperature={s['temperature']} top_k={s['top_k']}"
    return f"{temp} max_new_tokens={s['max_new_tokens']} next_tokens={'on' if s['show_next'] else 'off'}"


def sample(model, tok, prompt: str, s: dict, device, k: int):
    temperature, top_k = (1.0, 1) if s["temperature"] <= 0 else (s["temperature"], s["top_k"])
    ids = tok.encode(prompt) or [tok.eot_token]                                   # empty prompt: start from <|endoftext|>
    idx = torch.tensor(ids, dtype=torch.long, device=device).unsqueeze(0)
    torch.manual_seed(s["seed"] + k)
    out = model.generate(idx, s["max_new_tokens"], temperature=temperature, top_k=top_k)
    new = out[0, len(ids):].tolist()
    ended = tok.eot_token in new
    if ended:
        new = new[:new.index(tok.eot_token)]
    return prompt + tok.decode(new), ended


@torch.no_grad()
def next_tokens(model, tok, prompt: str, device, n: int = 8) -> str:
    ids = (tok.encode(prompt) or [tok.eot_token])[-model.config.block_size:]
    idx = torch.tensor(ids, dtype=torch.long, device=device).unsqueeze(0)
    logits, _ = model(idx)
    p = torch.softmax(logits[0, -1].float(), dim=-1)
    top = torch.topk(p, n)
    return "  ".join(f"{tok.decode([i])!r} {v * 100:.1f}%" for v, i in zip(top.values.tolist(), top.indices.tolist()))


def run_prompts(models, tok, prompts, s, device, num_samples, log):
    for prompt in prompts:
        if s["show_next"]:
            for name, model in models:
                line = f"--- [{name}] next token after {prompt!r}:\n    {next_tokens(model, tok, prompt, device)}\n"
                print(line)
                log.append(line)
        for k in range(num_samples):
            for name, model in models:
                text, ended = sample(model, tok, prompt, s, device, k)
                block = (f"--- [{name}] prompt: {prompt!r}  sample {k + 1}"
                         f"{'  (model wrote <|endoftext|>)' if ended else ''}\n{text}\n")
                print(block)
                log.append(block)


def interactive(models, tok, s, device, log):
    print("Type a prompt and press Enter (the model CONTINUES your text, it is not a chat model).")
    print("commands:  :temp 0.7   :len 100   :topk 40   :next (show/hide next tokens)   :quit")
    while True:
        try:
            line = input("\n> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not line:
            continue
        if line.startswith(":"):
            cmd, *rest = line[1:].split()
            try:
                if cmd == "quit":
                    break
                elif cmd == "temp":
                    s["temperature"] = float(rest[0])
                elif cmd == "len":
                    s["max_new_tokens"] = int(rest[0])
                elif cmd == "topk":
                    s["top_k"] = int(rest[0])
                elif cmd == "next":
                    s["show_next"] = not s["show_next"]
                else:
                    print("unknown command")
                    continue
            except (IndexError, ValueError):
                print("usage:  :temp 0.7 | :len 100 | :topk 40 | :next | :quit")
                continue
            print("settings:", settings_text(s))
            continue
        run_prompts(models, tok, [line], s, device, 1, log)
        s["seed"] += 1                                      # a new sample every time


def main():
    args = get_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")            # emoji / Bangla never crash printing
    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device)
    tok = GPT2Tokenizer()

    mine, desc = load_my_model(args.run, args.ckpt, args.n_head)
    models = [("mine", mine.to(device).eval())]
    print(f"mine: {desc}\nparams: {mine.num_params() / 1e6:.1f}M  device: {device}")
    if args.compare:
        models.append(("openai-gpt2", GPT.from_pretrained("gpt2").to(device).eval()))

    s = {"temperature": args.temperature, "top_k": args.top_k, "max_new_tokens": args.max_new_tokens,
         "seed": args.seed, "show_next": args.next}
    print(f"{settings_text(s)}  seed={args.seed}\n")

    log = []
    t0 = time.time()
    if args.interactive:
        interactive(models, tok, s, device, log)
    else:
        run_prompts(models, tok, args.prompt or DEFAULT_PROMPTS, s, device, args.num_samples, log)
        print(f"({time.time() - t0:.1f} s)")

    if args.save and log:
        path = os.path.join(args.run, "test_samples.txt")
        with open(path, "a", encoding="utf-8") as f:
            f.write(f"\n===== {time.strftime('%Y-%m-%d %H:%M:%S')}  {desc}  {settings_text(s)} =====\n" + "\n".join(log))
        print(f"saved to {path}")


if __name__ == "__main__":
    main()