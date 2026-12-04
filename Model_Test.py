import torch, math
import torch.nn as nn
import torch.nn.functional as F

from Config_Test import Config
from Block_Test import Block
from RMSNorm_Test import RMS_Norm_Test

from einops import rearrange

class Model(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.embd = nn.Embedding(cfg.vocab_size,cfg.d)
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layers)])
        self.norm = RMS_Norm_Test(cfg)
        self.out = nn.Linear(cfg.d,cfg.vocab_size,bias=False)
        for n, p in self.named_parameters():
            if n.endswith("gain"):
                continue
            if n.endswith("o_proj.weight") or n.endswith("down_proj.weight"):
                torch.nn.init.normal_(p,mean=0.0,std=0.02 / math.sqrt(2 * cfg.n_layers))
            else:
                torch.nn.init.normal_(p,mean=0.0,std=0.02)
        self.num_params = sum(p.numel() for p in self.parameters())
        self.num_trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)

    def forward(self,idx, targets = None):
        x = self.embd(idx)
        for block in self.blocks:
            x = block(x)

        x_norm = self.norm(x)
        logits = self.out(x_norm)
        
        if targets is None:
            return logits, None
        logits = rearrange(logits,"b t vocabsize -> (b t) vocabsize")
        targets = rearrange(targets,"b t -> (b t)")
        loss = F.cross_entropy(logits,targets)
        return logits, loss