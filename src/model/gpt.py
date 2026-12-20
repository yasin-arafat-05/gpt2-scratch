import math
import torch
import torch.nn as nn 
import torch.nn.functional as F 
from src.model.block import Block
from src.model.config import GPTConfig

class GPT(nn.Module):
    def __init__(self,config:GPTConfig):
        super().__init__()
        self.config = config
        self.transformer = nn.ModuleDict(
            dict(
                
                wte = nn.Embedding(config.vocab_size,config.n_embed), # Token Embedding
                # here, our positional encoding is learable:
                wpe = nn.Embedding(config.block_size,config.n_embed), # Positional Encoding
                drop = nn.Dropout(p=config.dropout),
                h = nn.ModuleList([Block(config) for _ in range(config.n_layers)]),
                ln_f = nn.LayerNorm(config.n_embed,bias=config.bias),
            )
        )
        self.lm_head = nn.Linear(config.n_embed,config.vocab_size,bias=False) 
        
        # weight tying: (this two share same weight matrix)
        self.transformer.wte.weight = self.lm_head.weight
        
        
        # initilize weights:
        self.apply(self._init_weights)
        
        # Residual Projection Scaling -> From GPT-2 Paper
        # in block.py, there are two residual connection means, 1 pass = 12 layers
        # 2 * 12 = 24: addition, may gradient explode occur. That's why while initilize 
        # the weight, reduce the variance.
        for name,param in self.named_parameters():
            if name.endswith("c_proj.weight"):
                nn.init.normal_(param,mean=0,std=0.02 / math.sqrt(2 * config.n_layers))
    
    
    def _init_weights(self,module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight,mean=0,std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module,nn.Embedding):
            nn.init.normal_(module.weight,mean=0,std=0.02)
           
        
    def forward(self, idx, targets=None):
        # Batch_size = no. of sequence
        # T = no. of Token in each sequence
        B, T = idx.shape
        
        assert T <= self.config.block_size, (
            f"sequence length {T} > block_size {self.config.block_size}"
        )

        # position index: 0, 1, ..., T-1
        pos = torch.arange(0, T, device=idx.device)

        tok_emb = self.transformer.wte(idx)    # (B, T, E)
        pos_emb = self.transformer.wpe(pos)    # (T, E)
        x = self.transformer.drop(tok_emb + pos_emb)   # broadcast -> (B, T, E)

        for block in self.transformer.h:
            x = block(x)

        # final layer_norm and lm_head: 
        x = self.transformer.ln_f(x)
        logits = self.lm_head(x)  # (B, T, vocab_size)

        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)),   # (B*T, V)
                targets.reshape(-1),                   # (B*T,)
            )
        return logits, loss

    def num_params(self):
        """ 
            It's return total number of parameters of our model. 
        """
        return sum(p.numel() for p in self.parameters())
    
    
    @torch.no_grad()
    def generate(self,idx,max_new_tokens,temperature=0.7,top_k=None):
        
        for _ in range(max_new_tokens):
            # 1. T < (block_size/sequence_length)
            idx_cond = idx[:,-self.config.block_size:]
                    
            # 2. Run the model: (B,T,V) = (Batch_Size,Token, Vocab_size)
            logits, _ = self(idx_cond) # B, T, V
            
            # 3. Take the last token from logits and use temperatue scaling:
            logits = logits[:,-1,:]/temperature #(B,V)
            
            # 4. Get the top-k:
            if top_k is not None:
                v, _ = torch.topk(logits,min(top_k,logits.size(-1)))
                # take the min value from v(will be theshold) and less than
                # this will be -inf
                logits[logits < v[:, [-1]]] = float('-inf')
                
            # 5. from logic -> probability:
            prob = F.softmax(logits,dim=-1)
            
            # 6. argmax -> always max, multinomial -> based on probability random token.
            idx_next = torch.multinomial(prob,num_samples=1) # (B,1)
            
            # 7. add:
            idx = torch.cat((idx, idx_next), dim=1)   # (B, T) + (B, 1) -> (B, T+1)
        return idx 

    
    @classmethod
    def from_pretrained(cls, model_type="gpt2"):
        from transformers import GPT2LMHeadModel

        # 1. our model, with the same shape as OpenAI's GPT-2 small
        config = GPTConfig(n_layers=12, n_head=12, n_embed=768,
                           vocab_size=50257, block_size=1024,
                           bias=True, dropout=0.0)
        model = cls(config)
        sd = model.state_dict()

        # 2. HF model and its weights
        hf = GPT2LMHeadModel.from_pretrained(model_type)
        sd_hf = hf.state_dict()

        # 3. keys to copy: skip mask buffers and the tied lm_head
        keys = [k for k in sd_hf
                if not k.endswith(".attn.masked_bias")
                and not k.endswith(".attn.bias")
                and k != "lm_head.weight"]

        # 4. HF uses Conv1D, so these 4 weights are stored transposed
        transposed = ("attn.c_attn.weight", "attn.c_proj.weight",
                      "mlp.c_fc.weight", "mlp.c_proj.weight")

        # 5. copy
        with torch.no_grad():
            for k in keys:
                if k.endswith(transposed):
                    assert sd_hf[k].shape[::-1] == sd[k].shape, k
                    sd[k].copy_(sd_hf[k].t())
                else:
                    assert sd_hf[k].shape == sd[k].shape, k
                    sd[k].copy_(sd_hf[k])

        # 6. make sure nothing was missed (lm_head.weight is tied to wte)
        expected = {k for k in sd if k != "lm_head.weight"}
        assert set(keys) == expected, f"mismatch: {set(keys) ^ expected}"
        return model
        



