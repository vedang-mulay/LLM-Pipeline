import torch
import torch.nn as nn
import torch.nn.functional as F

from RoPE import RoPE, apply_rotation
from RMSNorm import RMS_Norm
from FF import MLP
from MoE import MoE
from Attention import Attention
from Config import Config

class Block(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        assert cfg.d % cfg.h == 0
        self.d = cfg.d
        self.h = cfg.h
        self.attn = Attention(cfg)
        if self.cfg.moe:
            self.mlp = MoE(cfg)
        else:
            self.mlp = MLP(cfg)
        self.rmsnorm1 = RMS_Norm(cfg)
        self.rmsnorm2 = RMS_Norm(cfg)

    def forward(self,x):
        x = x + self.attn(self.rmsnorm1(x))
        if self.cfg.moe:
            x_mlp, aux = self.mlp(self.rmsnorm2(x))
            x = x + x_mlp
            return x,aux
        else:
            x = x + self.mlp(self.rmsnorm2(x))
            return x,0
