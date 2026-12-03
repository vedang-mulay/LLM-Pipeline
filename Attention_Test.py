import torch, math
import torch.nn as nn
import torch.nn.functional as F
from einops import einsum,rearrange,reduce

from RoPE_Test import RoPE_Test
from RoPE_Test import apply_rotation

# TODO Create a config file

max_seq_len = 1024 # will go into a config
rope_base = 10000

class Attention(nn.Module):
    def __init__(self,d,h):
        super().__init__()
        assert d % h == 0, "d doesn't evenly divide by h"
        self.h = h
        self.d = d
        self.dh = d // h
        self.q_proj,self.k_proj,self.v_proj,self.o_proj = [nn.Linear(d,d,bias=False) for _ in range(4)]
        self.register_buffer("mask",torch.triu(torch.ones((max_seq_len,max_seq_len)).to(torch.bool),diagonal=1),persistent=False)
        self.r = RoPE_Test(self.dh,max_seq_len,rope_base)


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
        