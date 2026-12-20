import argparse
import tiktoken
import torch

from src.model.gpt import GPT


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--prompt", default="Hello, I'm a language model,")
    p.add_argument("--max_new_tokens", type=int, default=40)
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--top_k", type=int, default=50)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    torch.manual_seed(args.seed)
    enc = tiktoken.get_encoding("gpt2")
    model = GPT.from_pretrained("gpt2").eval()

    idx = torch.tensor(enc.encode(args.prompt)).unsqueeze(0)
    out = model.generate(idx, args.max_new_tokens,
                         temperature=args.temperature, top_k=args.top_k)
    print(enc.decode(out[0].tolist()))


if __name__ == "__main__":
    main()
    
    