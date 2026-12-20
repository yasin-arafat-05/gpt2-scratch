
<br>

# `#01: GPT-2 Architecture Diagram`

<br>

![image](./assets/image.png)

<br>

```txt
chatgpt-2-from-scartch/
├── README.md, pyproject.toml, uv.lock, .python-version, .gitignore
├── train.py                    # root-train-scripts
│
├── configs/
│   ├── lm_base.yml             # all default
│   ├── gpt2_debug_cpu.yml      # laptop test
│   ├── gpt2_124m.yml
│   └── gpt2_300m.yml
│
├── data/                       # gitignore
│   └── processed/              # train.bin, val.bin, meta.json
│
├── src/
│   ├── tokenizer/              # gpt2_tiktoken.py  (bpe.py: later)
│   ├── data/                   # prepare.py, loader.py
│   ├── model/                  # config, attention, mlp, block, gpt
│   ├── training/               # config, trainer, optimizer, scheduler, checkpoint, loggers (csv)
│   ├── evaluation/             # perplexity.py, hellaswag.py
│   └── utils/                  # config.py (yaml loader)
│
├── scripts/                    # generate.py, evaluate.py
├── tests/                      # model, generate, hf_equivalence, optim, scheduler, trainer, config, data
├── runs/                       # <name>_s<seed>/: csv log, last.pt, best.pt, final.pt  (gitignore)
└── notebooks/
```
# gpt2-scratch
