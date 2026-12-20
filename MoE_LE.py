from FF import MLP_MoE,mlp_wrapper

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import einsum,rearrange,reduce

# Not computationally efficient, work on efficiency later

class MoE_LE(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.n_experts = cfg.n_experts
        self.d = cfg.d
        self.router = nn.Linear(self.d,self.n_experts,bias=False)
        self.experts = nn.ModuleList([MLP_MoE(self.cfg) for _ in range(self.n_experts)])

    def forward(self, x):
        k = self.cfg.top_k_moe
        scores = self.router(x)
        values, indices = torch.topk(scores,k=k,dim=-1)
        sm = F.softmax(values,-1)
        gates = torch.zeros_like(scores).scatter(-1,indices,sm)

        exp_list = []
        for e in self.experts:
            exp_list.append(e(x))

        exp_cmb = torch.stack(exp_list,dim=2)
        wtd_sum = einsum(gates,exp_cmb,"b t e, b t e d -> b t d")

        nonzero = (gates > 0.0).float()
        avg_batch = reduce(nonzero, "b t e -> e","mean")
        div_by_k = avg_batch/k

        prob_per_expert = F.softmax(scores,-1)
        avg_over_batch_time = reduce(prob_per_expert,"b t e -> e", "mean")

        mult = div_by_k * avg_over_batch_time
        sum_E_prods_mult_E = mult.sum() * self.n_experts

        return wtd_sum, sum_E_prods_mult_E
        

