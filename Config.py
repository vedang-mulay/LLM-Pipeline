from dataclasses import dataclass



@dataclass
class Config:
    max_seq_len: int = 256
    d: int = 256
    h: int = 4
    base: int = 10000
    ff_hidden: int = int(((d * 8/3) // 64 if (d * 8/3) % 64 == 0 else ((d * 8/3) // 64) + 1) * 64)
    ff_hidden_moe: int = int(ff_hidden / 2)
    eps: int = 1e-6
    vocab_size: int = 8192
    n_layers: int = 6
    batch_size: int = 32
    lr: float = 5e-5

    peak_lr: float = 5e-4
    warmup: int = 150

    cosine_decay: float = .1 * peak_lr
    adamw_b1:float = .9
    adamw_b2:float = .95

    grad_clip: float = 1.0
    val_steps:int = 20 # on every 50 batches
    seed: int = 1337
    max_steps: int = 4600 # if validation loss is still falling, do more steps, avoid drops in training loss with a rising or flat val loss
    optim_grad_accum: int = 8

    log_interval:int = 250

    eval_interval:int = 250

    n_experts: int = 8
    
    moe: bool = True

    top_k_moe: int = 2
