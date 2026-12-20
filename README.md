
<br>

# `#01: GPT-2 Architecture Diagram`

<br>

![image](./assets/image.png)

<br>

```txt
gpt2-scratch/
├── README.md
├── requirements.txt
├── pyproject.toml              # optional
├── .gitignore                  # data/, checkpoints/, runs/ ignore 
│
├── configs/
│   ├── gpt2_124m.yaml          # 12 layer, d=768, 12 head
│   ├── gpt2_300m.yaml          # 20 layer, d=1024, 16 head
│   └── gpt2_debug.yaml         # smll model, for test
│
├── data/                       # add .gitignore
│   ├── raw/                    
│   └── processed/
│       ├── train.bin
│       ├── val.bin
│       └── meta.json           # vocab size, token count
│
├── src/
│   ├── __init__.py
│   │
│   ├── tokenizer/
│   │   ├── __init__.py
│   │   ├── gpt2_tiktoken.py    # tiktoken wrapper
│   │   └── bpe.py              # my custom BPE
│   │
│   ├── data/
│   │   ├── __init__.py
│   │   ├── prepare.py          # download -> tokenize -> .bin
│   │   └── loader.py           # memmap -> random batch
│   │
│   ├── model/
│   │   ├── __init__.py
│   │   ├── config.py           # GPTConfig dataclass
│   │   ├── attention.py        # CausalSelfAttention
│   │   ├── mlp.py
│   │   ├── block.py            # Transformer block
│   │   └── gpt.py              # whole GPT architecture + generate()
│   │
│   ├── training/
│   │   ├── __init__.py
│   │   ├── trainer.py          # training loop
│   │   ├── optimizer.py        # AdamW, weight decay groups
│   │   ├── scheduler.py        # warmup + cosine
│   │   └── checkpoint.py       # save / resume
│   │
│   ├── evaluation/
│   │   ├── __init__.py
│   │   ├── perplexity.py       # val loss, ppl, bits-per-byte
│   │   ├── hellaswag.py        # HellaSwag eval
│   │   └── lm_harness.py       # lm-evaluation-harness wrapper
│   │
│   └── utils/
│       ├── __init__.py
│       ├── logging.py          # wandb / tensorboard
│       └── seed.py
│
├── scripts/
│   ├── prepare_data.py         # python scripts/prepare_data.py --config ...
│   ├── train.py
│   ├── evaluate.py
│   ├── generate.py
│   └── load_hf_weights.py      # HF gpt2 → (verify my model with hf model)
│
├── tests/
│   ├── test_model_shapes.py
│   ├── test_causal_mask.py     # future token leakaged?
│   ├── test_overfit_batch.py   # 1 batch overfit test
│   └── test_hf_equivalence.py  # Compare with HF logits
│
│
├── runs/                       # logs, tensorboard
└── notebooks/
    └── inspect_samples.ipynb
```
# gpt2-scratch
