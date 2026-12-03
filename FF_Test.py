import torch
import torch.nn as nn
import torch.nn.functional as F

class MLP(nn.Module):
    def __init__(self,d,h):
        super().__init__()
        self.d, self.h = d, h
        self.gate_proj = nn.Linear(self.d, self.h, bias=False)
        self.up_proj = nn.Linear(self.d,self.h,bias=False)
        self.silu = nn.SiLU()
        self.down_proj = nn.Linear(self.h,self.d,bias=False)

    def forward(self,x):
        x_gate = self.gate_proj(x)
        x_up = self.up_proj(x)
        gate_silu = self.silu(x_gate)
        hidden = gate_silu * x_up
        x_down_proj = self.down_proj(hidden)
        return x_down_proj
