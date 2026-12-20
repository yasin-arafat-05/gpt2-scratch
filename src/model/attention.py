import torch 
import torch.nn as nn 
import torch.nn.functional as F 
from src.model.config import GPTConfig

class CausalSelfAttention(nn.Module):
    def __init__(self,config:GPTConfig):
        super().__init__()
        # gpt 2 use qkv into a single layer:
        self.c_attn = nn.Linear(in_features=config.n_embed,out_features=3*config.n_embed,bias=config.bias)
        self.c_proj = nn.Linear(in_features=config.n_embed,out_features=config.n_embed,bias=config.bias)
        self.n_embed = config.n_embed
        self.n_head = config.n_head
        self.head_dim = self.n_embed//config.n_head
        self.dropout_p = config.dropout
        
        self.proj_drop = nn.Dropout(p=config.dropout)
    
    def forward(self,x:torch.Tensor)->torch.Tensor:
        # batch_size, seq_len(no. of token), _(d_model->dim of embedding)/n_embed
        B,S,E  = x.shape
        
        # B,S,E -> atten -> B,S,3E -> split dim=2:
        q,k,v = self.c_attn(x).split(self.n_embed,dim=2)
        
        # reshape it for multi-head-attention:
        # # transpose -> (batch_size,nhead,seq_len,head_dim)
        q = q.view(B,S,self.n_head,self.head_dim).transpose(1,2)
        k = k.view(B,S,self.n_head,self.head_dim).transpose(1,2)
        v = v.view(B,S,self.n_head,self.head_dim).transpose(1,2)
        
        # spda: flash attention
        y = F.scaled_dot_product_attention(
            query=q,
            key=k,
            value=v,
            attn_mask=None,
            dropout_p = self.dropout_p if self.training else 0.0,
            is_causal=True
        )
        
        # reshape it back: 
        y = y.transpose(1,2).contiguous().view(B,S,E)
        
        # output projection + dropout: (residual projection -> mentioned in GPT-2 Paper)
        return self.proj_drop(self.c_proj(y))
        
        
        
    