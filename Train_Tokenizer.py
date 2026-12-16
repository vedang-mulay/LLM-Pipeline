# A very rough Tokenizer Trainer

import polars as pl

import torch
import torch.nn as nn
import torch.nn.functional as F

import os, pathlib


from Model_Test import Model
from Config_Test import Config

from bpe_tokenizer import BPE_Tokenizer

import psutil, os
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq


def train_tokenizer():
    print("Inside train_tokenizer.")
    tok = BPE_Tokenizer()

    tok_batch_list = []

    # Tokenizer is trained on these files

    tok_train_file_1 = "/Volumes/Archive/HF_DataSets/data/CC-MAIN-2025-26/000_00000.parquet"
    tok_train_file_2 = "/Volumes/Archive/HF_DataSets/data/CC-MAIN-2024-51/000_00000.parquet"
    tok_train_file_3 = "/Volumes/Archive/HF_DataSets/data/CC-MAIN-2023-50/train-00000-of-00030.parquet"
    tok_train_file_4 = "/Volumes/Archive/HF_DataSets/smol-smoltalk/data/train-00000-of-00004.parquet"
    tok_train_file_5 = "/Volumes/Archive/HF_DataSets/smol-smoltalk/data/train-00001-of-00004.parquet"
    tok_train_file_6 = "/Volumes/Archive/HF_DataSets/smol-smoltalk/data/train-00002-of-00004.parquet"
    tok_train_file_7 = "/Volumes/Archive/HF_DataSets/smol-smoltalk/data/train-00003-of-00004.parquet"

    pqt_file_paths1 = [tok_train_file_1,tok_train_file_2,tok_train_file_3]

    pqt_file_paths2 = [tok_train_file_4,tok_train_file_5,tok_train_file_6,tok_train_file_7]

    chunk_size = 5000
    proc = psutil.Process(os.getpid())
    print("3 FineWeb-Edu files, chunk_size 5000")
    for p in pqt_file_paths1:
        print(f"iterating over filepath {p}", flush=True)
        pf = pq.ParquetFile(p)
        for i, batch in enumerate(pf.iter_batches(batch_size=chunk_size, columns=['text'])):
            tok.create_word_token_freq(batch.column("text").to_pylist())
            if i % 20 == 0:
                print(f"batch {i}: RSS {proc.memory_info().rss/1e9:.2f} GB, "
                    f"entries {tok.get_Vec_Freqs_size():,}", flush=True)   # use your attribute name

    print("4 smol-smoltalk files, chunk_size 5000",flush=True)
    for p in pqt_file_paths2:
        print(f"iterating over filepath {p}", flush=True)
        pf = pq.ParquetFile(p)
        for i, batch in enumerate(pf.iter_batches(batch_size=chunk_size, columns=["messages"])):
            msgs = batch.column('messages')
            structs = pc.list_flatten(msgs)
            content = pc.struct_field(structs, "content")
            texts = pc.drop_null(content).to_pylist()
            tok.create_word_token_freq(texts)
            if i % 20 == 0:
               print(f"batch {i}: RSS {proc.memory_info().rss/1e9:.2f} GB, "
                    f"entries {tok.get_Vec_Freqs_size():,}", flush=True)   # use your attribute name
             


    # test = ['aaabdaaabac']
    # tok.create_word_token_freq(test)
    print("Starting training function")
    tok.train()
    print("Saving tokenizer")
    tok.save_tokenizer("saved_tokenizer_1.txt")
    print("done saving tokenizer")

def main():
    train_tokenizer()


if __name__ == "__main__":
    main()