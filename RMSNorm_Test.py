import torch
import torch.nn as nn
import torch.nn.functional as F

from Config_Test import Config


class RMS_Norm_Test(nn.Module):
    def __init__(self,cfg):
        super().__init__()
        self.d = cfg.d
        self.eps = cfg.eps
        self.gain = nn.Parameter(torch.ones(cfg.d,dtype=torch.float32))

    def forward(self,x):
        x = x.float()
        xt = torch.mean(x ** 2, -1, keepdim=True)
        xte = xt + self.eps
        xtsqrt = torch.sqrt(xte)
        x_i = self.gain * x / xtsqrt
        return x_i