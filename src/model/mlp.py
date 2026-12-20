
import torch
import torch.nn as nn 
from src.model.config import GPTConfig

class MLP(nn.Module):
    def __init__(self,config:GPTConfig):
        super().__init__()
        self.c_fc = nn.Linear(in_features=config.n_embed,out_features=4*config.n_embed,bias=config.bias)
        self.act = nn.GELU(approximate='tanh')
        self.c_proj = nn.Linear(in_features=4*config.n_embed,out_features=config.n_embed,bias=config.bias)
        self.dropout = nn.Dropout(p=config.dropout)
    
    def forward(self,x):
        x = self.c_fc(x)
        x = self.act(x)
        x = self.c_proj(x)
        x = self.dropout(x)
        return x 
    

