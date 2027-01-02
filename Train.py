import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributed import init_process_group, destroy_process_group
from torch.nn.parallel import DistributedDataParallel as DDP

import numpy as np,math
import os,json

from dataclasses import asdict

from Config import Config,get_test_cfg,get_laptop_cfg,get_GPU_cfg
from Model import Model

from Misc_Func import cosine_decay,get_best_device,get_batch,get_val_loss,save_state_dict,get_best_device_ddp,load_shards
import time



is_ddp = "RANK" in os.environ

if is_ddp:
    init_process_group(backend="nccl" if torch.cuda.is_available() else "gloo")
    rank = int(os.environ["RANK"])
    local_rank = int(os.environ["LOCAL_RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    device = get_best_device_ddp(local_rank)
else:
    rank,local_rank,world_size = 0, 0, 1
    device = get_best_device()
is_main = rank == 0

# torch.distributed.init_process_group("gloo") #or nccl for NVIDIA GPUs
cfg = get_test_cfg()

torch.manual_seed(cfg.seed)

training_arrays, validation_arrays, training_tokens_list, validation_tokens_list, manifest = load_shards("shards/test/")
assert cfg.vocab_size == manifest["vocab_size"], f"Manifest vocab size is different from the config vocab size. Manifest vocab size: {manifest["vocab_size"]}, cfg vocab size: {cfg.vocab_size}."
val_weights = torch.tensor(validation_tokens_list, dtype=torch.float)
train_weights = torch.tensor(training_tokens_list, dtype=torch.float)
val_batches = [get_batch(validation_arrays,val_weights,cfg,device) for _ in range(cfg.val_steps)]


m = Model(cfg)
m.to(device)
raw = m


adamw = optim.AdamW(raw.parameters(),betas=(cfg.adamw_b1,cfg.adamw_b2),weight_decay=cfg.weight_decay)

if cfg.checkpoint_resume is not None:
    loaded = torch.load(cfg.checkpoint_resume, map_location=device)
    m.load_state_dict(loaded["model"])
    adamw.load_state_dict(loaded["optimizer"])
    start_step = loaded["step"] + 1
else:
    start_step = 0

torch.manual_seed(cfg.seed + rank + start_step)

if is_ddp:
    if torch.cuda.is_available():
        m = DDP(m, device_ids=[local_rank])
    else:
        m = DDP(m)
    raw = m.module



t1 = time.perf_counter()
if is_main:
    print("Starting Training Loop.")
    if cfg.checkpoint_resume is not None:
        print(f"Resumes from a previous checkpoint, start step is: {start_step}")
    print(f"device: {device}")
    total_params = sum(p.numel() for p in raw.parameters())
    print(f"total_params: {total_params:,}")
    print(f"Config values: {cfg.n_layers} layers; {cfg.d} d; {cfg.h} h; {cfg.max_steps} max steps; {cfg.max_seq_len} max seq len; {cfg.batch_size} batch size.")
    log_dict_interval={"Type":"Start",
                       "Config":asdict(cfg),
                       "Parameter Count":total_params,
                       "World Size": world_size,
                       "Start Step": start_step,
                       "Manifest Training Tokens": manifest["train_tokens"],
                       "Manifest Val Tokens": manifest["val_tokens"]
                       }
    with open(cfg.log_file_path, "a") as f:
        f.write(json.dumps(log_dict_interval) + '\n')

tokens_per_step = cfg.batch_size * cfg.max_seq_len * world_size

for i in range(start_step,cfg.max_steps):

    lr = cosine_decay(i,cfg)
    for group in adamw.param_groups:
        group["lr"] = lr

    x, y = get_batch(training_arrays,train_weights, cfg, device)

    logits, loss, aux = m(x, y)
    total_loss = loss + aux * cfg.aux_loss_weight
    total_loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(m.parameters(), max_norm=cfg.grad_clip)
    adamw.step()
    adamw.zero_grad()

    if is_main and ((i % cfg.eval_interval == 0) or (i == cfg.max_steps - 1)):
        train_loss = loss.item()
        norm_item = norm.item()
        val_loss = get_val_loss(raw,val_batches)
        elapsed_time_from_t1 = time.perf_counter() - t1
        steps_completed = i + 1 - start_step
        tokens_per_sec = steps_completed * tokens_per_step / elapsed_time_from_t1

        log_dict_interval = {"Type": "Eval",
                             "Step": i,
                             "Train Loss": train_loss,
                             "Val Loss": val_loss,
                             "LR": lr,
                             "Norm": norm_item,
                             "Secs Elapsed":elapsed_time_from_t1,
                             "Tokens Per Sec": tokens_per_sec}
        with open(cfg.log_file_path, "a") as f:
            f.write(json.dumps(log_dict_interval) + '\n')

        print(f"step {i}; train loss {train_loss}; val loss {val_loss}; lr {lr}; norm item {norm_item}",flush=True)
        save_state_dict(raw,adamw,cfg,i,train_loss,val_loss,cfg.checkpoint_path)

if is_ddp:
    destroy_process_group()

t2 = time.perf_counter()
elapsed_time = t2 - t1
if is_main:
    print(f"elapsed time: {elapsed_time}")

    tokens_processed = (cfg.max_steps - start_step) * tokens_per_step
    tokens_per_sec = tokens_processed / elapsed_time

    print(f"tokens per step: {tokens_per_step}\n"
      f"tokens processed: {tokens_processed}\n"
      f"tokens per second: {tokens_per_sec}")

