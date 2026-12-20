from dataclasses import dataclass


@dataclass
class TrainConfig:
    # run
    name: str = "gpt2_124m"
    out_dir: str = "runs"
    seed: int = 0
    device: str = "auto"          # auto | cpu | cuda

    # schedule (step based, no epochs)
    max_steps: int = 2000
    warmup_steps: int = 100
    max_lr: float = 6e-4
    min_lr: float = 0.1           # FRACTION of max_lr

    # optimizer
    weight_decay: float = 0.1
    betas: tuple = (0.9, 0.95)
    grad_clip: float = 1.0        # 0 = no clipping (the norm is still logged)

    # batch: tokens per step = micro_batch * block_size * accum_steps
    micro_batch: int = 4
    accum_steps: int = 128        # 4 * 1024 * 128 = 524,288 tokens per step
    block_size: int = 1024

    # eval / log / save
    eval_interval: int = 250
    eval_iters: int = 50
    log_interval: int = 10
    save_interval: int = 500
    stop_at_step: int = 0         # >0: stop cleanly there, run again to continue

    # speed
    amp: str = "bf16"             # bf16 | none
    compile: bool = False
    
    # epochs:
    epochs: float = 0.0     # > 0: max_steps is computed from this (needs the dataset size)
    save_every_epochs: int = 10    # > 0: keep a weights file epoch_<N>.pt every N epochs (needs n_train_tokens)
    
    def __post_init__(self):
        self.betas = tuple(self.betas)
        
        