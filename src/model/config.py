from dataclasses import dataclass

@dataclass
class GPTConfig:
    block_size: int = 1024  # context length / context window
    vocab_size: int = 50257
    n_layers : int = 12 
    n_head : int = 12 
    n_embed : int = 768 # d_model
    dropout : float = 0.1
    bias : bool = True 
    
    def __post_init__(self):
        assert self.n_embed%self.n_head==0,(
            f"n_embd ({self.n_embd}) must be divisible by n_head ({self.n_head})"
        )

    