import torch
import torch.nn as nn
import torch.nn.functional as F

from Config import Config

class MLP(nn.Module):
    def __init__(self,cfg: Config):
        super().__init__()
        self.d, self.hidden = cfg.d, cfg.ff_hidden
        self.gate_proj = nn.Linear(self.d, self.hidden, bias=False)
        self.up_proj = nn.Linear(self.d,self.hidden,bias=False)
        self.silu = nn.SiLU()
        self.down_proj = nn.Linear(self.hidden,self.d,bias=False)

    def forward(self,x):
        x_gate = self.gate_proj(x)
        x_up = self.up_proj(x)
        gate_silu = self.silu(x_gate)
        hidden = gate_silu * x_up
        x_down_proj = self.down_proj(hidden)
        return x_down_proj

class MLP_MoE(nn.Module):
    def __init__(self,cfg: Config):
        super().__init__()
        self.d, self.hidden = cfg.d, cfg.ff_hidden_moe
        self.gate_proj = nn.Linear(self.d, self.hidden, bias=False)
        self.up_proj = nn.Linear(self.d,self.hidden,bias=False)
        self.silu = nn.SiLU()
        self.down_proj = nn.Linear(self.hidden,self.d,bias=False)

    def forward(self,x):
        x_gate = self.gate_proj(x)
        x_up = self.up_proj(x)
        gate_silu = self.silu(x_gate)
        hidden = gate_silu * x_up
        x_down_proj = self.down_proj(hidden)
        return x_down_proj

def mlp_wrapper_moe(mlp_output):
    
    return mlp_output,0.0

