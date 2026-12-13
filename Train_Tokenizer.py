

import polars as pl

import torch
import torch.nn as nn
import torch.nn.functional as F

import os, pathlib


from Model_Test import Model
from Config_Test import Config

from bpe_tokenizer import BPE_Tokenizer

tok = BPE_Tokenizer()

tok_batch_list =[]

# Tokenizer is trained on these files

tok_train_file_1 = "/Volumes/Archive/HF_DataSets/data/CC-MAIN-2025-26/000_00000.parquet"
tok_train_file_2 = "/Volumes/Archive/HF_DataSets/data/CC-MAIN-2024-51/000_00000.parquet"
tok_train_file_3 = "/Volumes/Archive/HF_DataSets/data/CC-MAIN-2023-50/train-00000-of-00030.parquet"
tok_train_file_4 = "/Volumes/Archive/HF_DataSets/smol-smoltalk/data/train-00000-of-00004.parquet"
tok_train_file_5 = "/Volumes/Archive/HF_DataSets/smol-smoltalk/data/train-00001-of-00004.parquet"
tok_train_file_6 = "/Volumes/Archive/HF_DataSets/smol-smoltalk/data/train-00002-of-00004.parquet"
tok_train_file_7 = "/Volumes/Archive/HF_DataSets/smol-smoltalk/data/train-00003-of-00004.parquet"

pqt1 = pl.read_parquet(tok_train_file_1, columns=["text"])
pqt2 = pl.read_parquet(tok_train_file_2, columns=["text"])
pqt3 = pl.read_parquet(tok_train_file_3, columns=["text"])
pqt4 = pl.read_parquet(tok_train_file_4)
pqt5 = pl.read_parquet(tok_train_file_5)
pqt6 = pl.read_parquet(tok_train_file_6)
pqt7 = pl.read_parquet(tok_train_file_7)

tok_train_list1 = [
    pqt1['text'].to_list(),
    pqt2['text'].to_list(),
    pqt3['text'].to_list()]


tok_train_list2 = [pqt4['messages'],
    pqt5['messages'],
    pqt6['messages'],
    pqt7['messages'],
]

tok_train_list2_msgs = []
# Train the BPE Tokenizer
for cons_series in tok_train_list2:
    cons_list = cons_series.to_list()
    for con in cons_list:
        for msg in con:
            if msg['content']:
                tok_train_list2_msgs.append(msg['content'])
counter = 0
n = 25000
tok_train_list2_msgs_list = [tok_train_list2_msgs[i:i+n] for i in range(0,len(tok_train_list2_msgs),n)]
print("Counting every 25000 messages.")
for ll in tok_train_list2_msgs_list:
    print(f"counter is {counter}")
    tok.create_word_token_freq(ll)
    counter += 1

tok_train_list1_texts = []
n2 = 10000
for txts in tok_train_list1:
    tok_train_list1_texts.extend(txts)
docs_count = len(tok_train_list1_texts)
counter2 = 0
tok_train_list1_texts_list = [tok_train_list1_texts[i:i+n2] for i in range(0,docs_count,n2)]
print("Counting every 10000 documents.")
for tt in tok_train_list1_texts_list:
    print(f"counter is {counter2}")
    tok.create_word_token_freq(tt)
    counter2 += 1

# test = ['aaabdaaabac']
# tok.create_word_token_freq(test)

tok.train()