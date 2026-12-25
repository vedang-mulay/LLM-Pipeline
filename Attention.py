import torch, math
import torch.nn as nn
import torch.nn.functional as F
from einops import einsum,rearrange,reduce

from RoPE import RoPE
from RoPE import apply_rotation

from Config import Config


class Attention(nn.Module):
    def __init__(self,cfg):
        super().__init__()
        assert cfg.d % cfg.h == 0, "d doesn't evenly divide by h"
        self.h = cfg.h
        self.d = cfg.d
        self.dh = cfg.d // cfg.h
        self.q_proj,self.k_proj,self.v_proj,self.o_proj = [nn.Linear(cfg.d,cfg.d,bias=False) for _ in range(4)]
        self.register_buffer("mask",torch.triu(torch.ones((cfg.max_seq_len,cfg.max_seq_len)).to(torch.bool),diagonal=1),persistent=False)
        self.r = RoPE(self.dh,cfg.max_seq_len,cfg.base)


    def forward(self,x):
        t = x.shape[1]
        q, k, v = self.q_proj(x), self.k_proj(x), self.v_proj(x)

        q = rearrange(q,"b t (h dh) -> b h t dh",h = self.h)
        k = rearrange(k,"b t (h dh) -> b h t dh",h = self.h)
        v = rearrange(v,"b t (h dh) -> b h t dh",h = self.h)
        cos_slice, sin_slice = self.r(t)
        q_rot = apply_rotation(q,cos_slice,sin_slice)
        k_rot = apply_rotation(k,cos_slice,sin_slice)
        # scores = einsum(q_rot,k_rot, "b h t1 dh, b h t2 dh -> b h t1 t2")/math.sqrt(self.dh)
        # weights = scores.masked_fill(self.mask[:t,:t],float("-inf")).softmax(-1)
        # weighted_sum = einsum(weights,v,"b h t1 t2,b h t2 dh -> b h t1 dh")
        out = F.scaled_dot_product_attention(q_rot,k_rot,v,is_causal=True)
        merged_heads = rearrange(out,"b h t dh -> b t (h dh)")
        return self.o_proj(merged_heads)

class Attention_OLD(nn.Module):
    def __init__(self,cfg):
        super().__init__()
        assert cfg.d % cfg.h == 0, "d doesn't evenly divide by h"
        self.h = cfg.h
        self.d = cfg.d
        self.dh = cfg.d // cfg.h
        self.q_proj,self.k_proj,self.v_proj,self.o_proj = [nn.Linear(cfg.d,cfg.d,bias=False) for _ in range(4)]
        self.register_buffer("mask",torch.triu(torch.ones((cfg.max_seq_len,cfg.max_seq_len)).to(torch.bool),diagonal=1),persistent=False)
        self.r = RoPE(self.dh,cfg.max_seq_len,cfg.base)


    def forward(self,x):
        t = x.shape[1]
        q, k, v = self.q_proj(x), self.k_proj(x), self.v_proj(x)

        q = rearrange(q,"b t (h dh) -> b h t dh",h = self.h)
        k = rearrange(k,"b t (h dh) -> b h t dh",h = self.h)
        v = rearrange(v,"b t (h dh) -> b h t dh",h = self.h)
        cos_slice, sin_slice = self.r(t)
        q_rot = apply_rotation(q,cos_slice,sin_slice)
        k_rot = apply_rotation(k,cos_slice,sin_slice)
        scores = einsum(q_rot,k_rot, "b h t1 dh, b h t2 dh -> b h t1 t2")/math.sqrt(self.dh)
        weights = scores.masked_fill(self.mask[:t,:t],float("-inf")).softmax(-1)
        weighted_sum = einsum(weights,v,"b h t1 t2,b h t2 dh -> b h t1 dh")
        merged_heads = rearrange(weighted_sum,"b h t dh -> b t (h dh)")
        return self.o_proj(merged_heads)
        
        