from FF import MLP_MoE

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import einsum,rearrange,reduce

# Not computationally efficient, work on efficiency later

class MoE(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.n_experts = cfg.n_experts
        self.d = cfg.d
        self.router = nn.Linear(self.d,self.n_experts,bias=False)
        self.experts = nn.ModuleList([MLP_MoE(self.cfg) for _ in range(self.n_experts)])

    def forward(self, x):
        b, t = x.shape[0], x.shape[1]
        x_flat = rearrange(x, "b t ... -> (b t) ...")
        out = torch.zeros_like(x_flat)
        k = self.cfg.top_k_moe
        scores = self.router(x)
        values, indices = torch.topk(scores,k=k,dim=-1)
        indices_flat = rearrange(indices,"b t ... -> (b t) ...")
        sm = F.softmax(values,-1)
        gates = torch.zeros_like(scores).scatter(-1,indices,sm)
        gates_flat = rearrange(gates,"b t ... -> (b t) ...")

        
        for i,e in enumerate(self.experts):
            mask = (indices_flat == i).any(dim=-1)
            mask_nonzero = torch.nonzero(mask).squeeze(-1)
            if len(mask_nonzero) == 0:
                continue
            selected_x_flat = x_flat[mask_nonzero]
            expert_called = e(selected_x_flat)
            weights = gates_flat[mask_nonzero,i].unsqueeze(-1)
            mult = expert_called * weights
            out.index_add_(0,mask_nonzero,mult)

        unflatten = rearrange(out,"(b t) w -> b t w",t=t)

        nonzero = (gates > 0.0).float()
        avg_batch = reduce(nonzero, "b t e -> e","mean")
        div_by_k = avg_batch/k

        prob_per_expert = F.softmax(scores,-1)
        avg_over_batch_time = reduce(prob_per_expert,"b t e -> e", "mean")

        mult_bl = div_by_k * avg_over_batch_time
        sum_E_prods_mult_E = mult_bl.sum() * self.n_experts

        return unflatten, sum_E_prods_mult_E
        

