import torch
import torch.nn as nn
import torch.nn.functional as F

from RoPE_Test import RoPE_Test, apply_rotation
from RMSNorm_Test import RMS_Norm_Test
from FF_Test import MLP
from Attention_Test import Attention
from Config_Test import Config

class Block(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        assert cfg.d % cfg.h == 0
        self.d = cfg.d
        self.h = cfg.h
        self.attn = Attention(self.d,self.h)
        self.mlp = MLP(self.d,int(8/3 * self.d))
        self.rmsnorm1 = RMS_Norm_Test(self.d)
        self.rmsnorm2 = RMS_Norm_Test(self.d)

    def forward(self,x):
        x = x + self.attn(self.rmsnorm1(x))
        x = x + self.mlp(self.rmsnorm2(x))
        return x
