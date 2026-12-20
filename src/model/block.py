import torch
import torch.nn as nn 
from src.model.mlp import MLP
from src.model.config import GPTConfig
from src.model.attention import CausalSelfAttention

class Block(nn.Module):
    def __init__(self, config:GPTConfig):
        super().__init__()
        self.ln_1 = nn.LayerNorm(config.n_embed,bias=config.bias)
        self.attn = CausalSelfAttention(config)
        self.ln_2 = nn.LayerNorm(config.n_embed,bias=config.bias)
        self.mlp = MLP(config)
    
    def forward(self,x):
        x_res = x 
        x = self.ln_1(x)
        x = self.attn(x)
        x = x + x_res
        
        x_res = x 
        x = self.ln_2(x)
        x = self.mlp(x)
        x = x + x_res
        return x 
        