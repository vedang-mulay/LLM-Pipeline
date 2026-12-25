import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributed import init_process_group, destroy_process_group
from torch.nn.parallel import DistributedDataParallel as DDP

import numpy as np,math
import os

from Config import Config
from Model import Model

from Misc_Func import cosine_decay,get_best_device,get_batch,get_val_loss,save_state_dict,get_best_device_ddp
import time


print(f"os.environ.get('RANK'): {os.environ.get("RANK")}")
print(f'os.environ.get("WORLD_SIZE"): {os.environ.get("WORLD_SIZE")}')


is_ddp = "RANK" in os.environ
print(f"is_ddp = {is_ddp}")

if is_ddp:
    init_process_group(backend="gloo")
    rank = int(os.environ["RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    device = get_best_device_ddp()
else:
    rank, world_size = 0, 1
    device = get_best_device()
is_main = rank == 0

print(f"rank {rank}; is_main {is_main}")

# torch.distributed.init_process_group("gloo") #or nccl for NVIDIA GPUs
cfg = Config()
torch.manual_seed(cfg.seed + rank)


data = np.memmap("laptop_data_encoded.bin",dtype=np.uint16, mode="r")
val = np.memmap("laptop_data_encoded_val.bin",dtype=np.uint16, mode="r")

val_batches = [get_batch(val,cfg,device) for _ in range(cfg.val_steps)]

m = Model(cfg)
m.to(device)
raw = m

if is_ddp:
    m = DDP(m)
    raw = m.module

adamw = optim.AdamW(raw.parameters())
t1 = time.perf_counter()
if is_main:
    print("Starting Training Loop.")
    print(f"device: {device}")
    total_params = sum(p.numel() for p in raw.parameters())
    print(f"total_params: {total_params:,}")
    print(f"Config values: {cfg.n_layers} layers; {cfg.d} d; {cfg.h} h; {cfg.max_steps} max steps; {cfg.max_seq_len} max seq len; {cfg.batch_size} batch size.")

for i in range(cfg.max_steps):
    lr = cosine_decay(i)
    for group in adamw.param_groups:
        group["lr"] = lr

    x, y = get_batch(data, cfg, device)

    logits, loss, aux = m(x, y)

    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(m.parameters(), max_norm=1.0)
    adamw.step()
    adamw.zero_grad()

    if is_main and ((i % cfg.eval_interval == 0) or (i == cfg.max_steps - 1)):
        train_loss = loss.item()
        norm_item = norm.item()
        val_loss = get_val_loss(raw,val_batches)
        print(f"step {i}; train loss {train_loss}; val loss {val_loss}; lr {lr}; norm item {norm_item}",flush=True)
        save_state_dict(raw,adamw,cfg,i,train_loss,val_loss,"chkpt_new_attn.pt")

t2 = time.perf_counter()
if is_main:
    print(f"elapsed time: {t2 - t1}")

# if is_main:
#     torch.save(raw.state)