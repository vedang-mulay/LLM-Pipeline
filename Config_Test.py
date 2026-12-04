from dataclasses import dataclass



@dataclass
class Config:
    max_len: int = 1024
    d: int = 720
    h: int = 12
    base: int = 10000
    ff_hidden: int = int(((d * 8/3) // 64 if (d * 8/3) % 64 == 0 else ((d * 8/3) // 64) + 1) * 64)
    eps: int = 1e6
    vocab_size: 20000
    n_layer: int = 12
