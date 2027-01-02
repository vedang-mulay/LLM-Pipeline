from dataclasses import dataclass



@dataclass
class Config:
    max_seq_len: int = 64 #1024
    d: int = 128 #768
    h: int = 4 #12
    base: int = 10000
    ff_hidden: int = int(((d * 8/3) // 64 if (d * 8/3) % 64 == 0 else ((d * 8/3) // 64) + 1) * 64) if d else None
    ff_hidden_moe: int = int(ff_hidden / 2) if ff_hidden else None
    eps: float = 1e-6
    vocab_size: int = 32768
    n_layers: int = 2 #12
    batch_size: int = 8 #32
    min_lr: float = 5e-5

    peak_lr: float = 5e-4
    warmup: int = 10 #150

    # cosine_decay: float = .1 * peak_lr
    adamw_b1:float = .9
    adamw_b2:float = .95

    grad_clip: float = 1.0
    val_steps:int = 5 #20 # on every 50 batches
    seed: int = 1337
    max_steps: int = 50 # if validation loss is still falling, do more steps, avoid drops in training loss with a rising or flat val loss
    optim_grad_accum: int = 1 # Not implemented yet

    log_interval:int = 10

    eval_interval:int = 25

    n_experts: int = 8
    moe: bool = False
    top_k_moe: int = 2
    aux_loss_weight: float = 0.01
    weight_decay: float = 0.1
    

    training_data_path: str = "laptop_data_encoded.bin"
    val_data_path: str = "laptop_data_encoded_val.bin"

    use_autocast: bool = False
    use_compile: bool = False
    use_fused_optimizer: bool = False

    checkpoint_path: str = "checkpoint_resume_test_1.pt"
    checkpoint_resume: str = None

def get_test_cfg():
    cfg = Config(max_steps=50,d=128,n_layers=2,max_seq_len=64,batch_size=8,
                 checkpoint_resume=None)
    return cfg

def get_laptop_cfg():
    cfg = Config(max_steps=4600,d=256,n_layers=6,h=4,max_seq_len=256,batch_size=32)
    return cfg

def get_GPU_cfg():
    cfg = Config(max_steps=4600,
                 d=768,
                 n_layers=12,
                 h=12,
                 max_seq_len=1024,
                 vocab_size=32768,
                 batch_size=32,
                 use_autocast=True,
                 use_compile=True,
                 use_fused_optimizer=True,
                 )
    return cfg

