# WIP, Not yet finished

import polars as pl

import torch
import torch.nn as nn
import torch.nn.functional as F

import os, pathlib


from Model_Test import Model
from Config_Test import Config

from bpe_tokenizer import BPE_Tokenizer


counter = 0
path = "/Volumes/Archive/HF_DataSets/data/"
pl_data = pathlib.Path(path)
train_split_point = 0.7
batch_size = 32
tok = BPE_Tokenizer()

sorted_list_pqts = sorted([f for f in pl_data.rglob("*.parquet") if f.is_file() and not f.name.startswith(".")])
list_len = len(sorted_list_pqts)
train_split_point = int(list_len*train_split_point)
train_split = sorted_list_pqts[:train_split_point]
val_split = sorted_list_pqts[train_split_point:]

print(train_split[:5])
for f in train_split[:5]:
    print(f"parquet file size: {f.stat().st_size}")
    pqt = pl.read_parquet(f)
    print(f"read parquet text is: {pqt['text']}")

cfg = Config()
model = Model(cfg)
device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    elif torch.backends.mps.is_available():
        return torch.device("mps")
    else:
        return torch.device("cpu")

optimizer = torch.optim.AdamW(model.parameters(),lr=cfg.lr)
batch_list =[]

# Train the BPE Tokenizer
for f_idx,f in enumerate(train_split):
    batch_list.append(f['text'])
    if (f_idx % batch_size == 0) or (len(batch_list) < batch_size):
        tok.create_word_token_freq(batch_list)
        batch_list = []



device = get_device()
for epoch in range(cfg.num_epochs):
    for f_idx,f in enumerate(train_split):
        batch_list[f_idx % batch_size] = f['text']
        if f_idx % batch_size == 0:
            tokenized_batch = 
        print(f"epoch {epoch}, file {f_idx}")
        pqt = pl.read_parquet(f)
        pqt_text = pqt['text']
        tokenized =
        _, loss, = model(tokenized)
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()

        if f_idx % 100 == 0:
            print(f"loss: {loss:>7f}")
        


        
