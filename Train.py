import torch
import torch.nn as nn
import torch.optim as optim

import numpy as np,math

from Config import Config
from Model import Model

from Misc_Func import cosine_decay,get_best_device,get_batch,get_val_loss,save_state_dict
import time

cfg = Config()
device = get_best_device()
data = np.memmap("laptop_data_encoded.bin",dtype=np.uint16, mode="r")
val = np.memmap("laptop_data_encoded_val.bin",dtype=np.uint16, mode="r")
torch.manual_seed(cfg.seed)
val_batches = [get_batch(val,cfg,device) for _ in range(cfg.val_steps)]

m = Model(cfg)
m.to(device)
adamw = optim.AdamW(m.parameters())
t1 = time.perf_counter()
print("Starting Training Loop.")
print(f"device: {device}")
print(f"parameters: {m.parameters()}")
print(f"Config values: {cfg.n_layers} layers; {cfg.d} d; {cfg.h} h; {cfg.max_steps} max steps; {cfg.max_seq_len} max seq len; {cfg.batch_size} batch size.")

for i in range(cfg.max_steps):
    lr = cosine_decay(i)
    for group in adamw.param_groups:
        group["lr"] = lr

    x, y = get_batch(data, cfg, device)

    logits, loss = m(x, y)

    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(m.parameters(), max_norm=1.0)
    adamw.step()
    adamw.zero_grad()

    if (i % cfg.eval_interval == 0) or (i == cfg.max_steps - 1):
        train_loss = loss.item()
        norm_item = norm.item()
        val_loss = get_val_loss(m,val_batches)
        print(f"step {i}; train loss {train_loss}; val loss {val_loss}; lr {lr}; norm item {norm_item}",flush=True)
        save_state_dict(m,adamw,cfg,i,train_loss,val_loss,"chkpt.pt")

t2 = time.perf_counter()
print(f"elapsed time: {t2 - t1}")