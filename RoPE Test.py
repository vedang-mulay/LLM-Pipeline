import torch
import torch.nn as nn
from einops import einsum, rearrange, reduce


batch = 64
d_head = 8
time = 8
max_seq = 1024
base = 10000


class RoPE_Test(nn.Module):
    def __init__(self,d_head,max_seq_len,base):
        super().__init__()
        assert d_head % 2 == 0, "d_head needs to be even"
        self.max_seq_len = max_seq_len
        pair_indices = torch.arange(0,d_head//2)
        exp = -2 * pair_indices / d_head
        freqs = base ** exp
        positions = torch.arange(0, max_seq_len)
        angles = einsum(positions,freqs,"p, f -> p f")
        dupe_angles = torch.cat([angles,angles],dim=-1).float()


        self.register_buffer("cosine",torch.cos(dupe_angles),persistent=False)
        self.register_buffer("sine",torch.sin(dupe_angles),persistent=False)

    def forward(self, seq, pos = 0):
        cos_slice = self.cosine[pos:pos + seq]
        sin_slice = self.sine[pos:pos + seq]
        return cos_slice, sin_slice


def apply_rotation(x,cos_slice,sin_slice):
    d_head = x.shape[-1]
    x1,x2 = torch.split(x,d_head//2,dim=-1)
    companion = torch.cat([-1*x2,x1],dim=-1)
    cmb = x * cos_slice + companion * sin_slice
    return cmb