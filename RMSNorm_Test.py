import torch
import torch.nn as nn
import torch.nn.functional as F




class RMS_Norm_Test(nn.Module):
    def __init__(self,d,eps=1e-6):
        super().__init__()
        self.d = d
        self.eps = eps
        self.gain = nn.Parameter(torch.ones(d,dtype=torch.float32))

    def forward(self,x):
        x = x.float()
        xt = torch.mean(x ** 2, -1, keepdim=True)
        xte = xt + self.eps
        xtsqrt = torch.sqrt(xte)
        x_i = self.gain * x / xtsqrt
        return x_i