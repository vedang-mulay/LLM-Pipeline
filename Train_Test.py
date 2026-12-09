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
tok_batch_list =[]

# Tokenizer is trained on these files

tok_train_file_1 = "/Volumes/Archive/HF_DataSets/data/CC-MAIN-2025-26/000_00000.parquet"
tok_train_file_2 = "/Volumes/Archive/HF_DataSets/data/CC-MAIN-2024-51/000_00000.parquet"
tok_train_file_3 = "/Volumes/Archive/HF_DataSets/data/CC-MAIN-2023-50/000_00000.parquet"
tok_train_file_4 = "/Volumes/Archive/HF_DataSets/data/smol-smoltalk/train-00000-of-00004.parquet"
tok_train_file_5 = "/Volumes/Archive/HF_DataSets/data/smol-smoltalk/train-00001-of-00004.parquet"
tok_train_file_6 = "/Volumes/Archive/HF_DataSets/data/smol-smoltalk/train-00002-of-00004.parquet"
tok_train_file_7 = "/Volumes/Archive/HF_DataSets/data/smol-smoltalk/train-00003-of-00004.parquet"

pqt1 = pl.read_parquet(tok_train_file_1)
pqt2 = pl.read_parquet(tok_train_file_2)
pqt3 = pl.read_parquet(tok_train_file_3)
pqt4 = pl.read_parquet(tok_train_file_4)
pqt5 = pl.read_parquet(tok_train_file_5)
pqt6 = pl.read_parquet(tok_train_file_6)
pqt7 = pl.read_parquet(tok_train_file_7)

tok_train_list = [
    pqt1['text'],
    pqt2['text'],
    pqt3['text'],
    pqt4['messages'],
    pqt5['messages'],
    pqt6['messages'],
    pqt7['messages'],]


# Train the BPE Tokenizer
for f_idx,f in enumerate(tok_train_list):
    tok.create_word_token_freq(f)
tok.train()


# Tokenize the files for the pre-training run

path = "/Volumes/Archive/HF_DataSets/data/"
subpath1 = "CC-MAIN-2025-26"
subpath2 = "CC-MAIN-2024-51"
subpath3 = "CC-MAIN-2023-50"
subpaths = [subpath1,subpath2,subpath3]

files_ = []
files_.extend(sorted([f['text'] for f in (pathlib.Path(path + subpath1)).rglob("*.parquet") if f.is_file() and not f.name.startswith(".")])[:10])
files_.extend(sorted([f['text'] for f in (pathlib.Path(path + subpath2)).rglob("*.parquet") if f.is_file() and not f.name.startswith(".")])[:10])
files_.extend(sorted([f['text'] for f in (pathlib.Path(path + subpath3)).rglob("*.parquet") if f.is_file() and not f.name.startswith(".")])[:10])


total_file_count = len(files_)
train_split_count = int(total_file_count * train_split_point)
train_split = files_[:train_split_count]
val_split = files_[train_split_count:]

tokenized_files = tok.batch_encode(train_split)


# Train the Model (Pre-Training)
window_size = 1024 + 1
batched_windows = []
device = get_device()
for epoch in range(cfg.num_epochs):
    tokenized = ""
    batch_list = []
    w = []
    for f_idx,f in enumerate(train_split):
        tokenized = tokenized + f

    list_of_windows = [w[i: (i + window_size)] for i in range(0,len(tokenized) - window_size + 1,window_size)] # Full sized windows only

    for i,l in enumerate(list_of_windows):
        batched_windows.append(l)
        if i % batch_size == 0:
            _, loss, = model(batched_windows)
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()

            print(f"loss: {loss:>7f}")

            


        


        
