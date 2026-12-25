from Config import Config
import math,numpy as np,random
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
import os

from einops import einsum,rearrange,reduce
from dataclasses import asdict

from Model import Model

def cosine_decay(step: int):
    cfg = Config()

    if step <= cfg.warmup:
        return cfg.peak_lr * step/cfg.warmup
    elif step > cfg.warmup and step < cfg.max_steps:
        progress = (step - cfg.warmup)/(cfg.max_steps - cfg.warmup)
        coef = 0.5 * (1 + math.cos(math.pi * progress))
        lr = cfg.lr + coef * (cfg.peak_lr - cfg.lr)
        return lr
    else:
        return cfg.lr


def get_batch(data,cfg,device):
    data_len = len(data)
    window_positions = torch.randint(0,data_len - cfg.max_seq_len,size=(cfg.batch_size,1))
    window_range = torch.arange(0,cfg.max_seq_len+1)
    wr_row = rearrange(window_range,"r -> 1 r")
    window_batch = window_positions + wr_row
    data = data.astype(np.int64)
    tokens = torch.from_numpy(data[window_batch])
    x = tokens[:,:-1].to(device)
    y = tokens[:,1:].to(device)
    # move tensors to the correct device

    return x,y

def get_best_device():
    if torch.cuda.is_available():
        device = "cuda"
    if torch.backends.mps.is_available():
        device = "mps"
    else:
        device = "cpu"

    return device

def get_best_device_ddp():
    if torch.cuda.is_available():
        device = "cuda"
    else:
        device = "cpu"

    return device

def get_val_loss(m,l):
    loss_total = 0
    m.eval()
    batch_num = len(l)
    with torch.no_grad():
        for x,y in l:
            logits, loss, aux = m(x,y)
            loss_total += loss.item()

    m.train()
    return loss_total / batch_num

def save_state_dict(m,o,cfg,step,train_loss,val_loss,path):
    sd = {
        "model": m.state_dict(),
        "optimizer": o.state_dict(),
        "step": step,
        "config": asdict(cfg),
        "train_loss": train_loss,
        "val_loss": val_loss,
    }

    torch.save(sd,path + ".tmp")
    os.replace(path + ".tmp",path)


def load_state_dict_(path,device):
    ckpt = torch.load(path, map_location = device)
    cfg_dict = ckpt["config"]
    cfg = Config(**cfg_dict)
    m = Model(cfg)
    m.to(device)
    m.load_state_dict(ckpt["model"])
    step = ckpt["step"]
    o = AdamW(m.parameters())
    lr = cosine_decay(step)
    o.load_state_dict(ckpt["optimizer"])
    for group in o.param_groups:
        group['lr'] = lr

    train_loss = ckpt["train_loss"]
    val_loss = ckpt["val_loss"]
    

    return m, o, cfg, step, train_loss, val_loss

@torch.no_grad()
def generate_ids(m,starting_ids, num_new_tokens, temperature,bod_token_id,cfg, top_k=False):
    full_sequence = starting_ids
    for n in range(num_new_tokens):
        if full_sequence.shape[1] > cfg.max_seq_len:
            starting_ids = full_sequence[:,-cfg.max_seq_len:]
        else:
            starting_ids = full_sequence
        logits, _ = m(starting_ids)
        last_pos = logits[:,-1,:]
        last_pos = last_pos/temperature
        if top_k:
            values, indices = torch.topk(last_pos,top_k)
            threshold_value = values[:,-1].item() # verify this makes sense
            last_pos[last_pos < threshold_value] = float("-inf")
        sm = F.softmax(last_pos,-1)
        drawn = torch.multinomial(sm,num_samples=1)
        full_sequence = torch.cat([full_sequence,drawn],dim=-1)
        if drawn == bod_token_id:
            break

    return full_sequence


    
