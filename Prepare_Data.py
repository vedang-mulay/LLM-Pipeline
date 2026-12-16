# WIP, Not yet finished

import polars as pl

import torch
import torch.nn as nn
import torch.nn.functional as F

import os, pathlib

from Model_Test import Model
from Config_Test import Config

from bpe_tokenizer import BPE_Tokenizer

import psutil
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

import numpy as np
from itertools import chain
import time

# initial run will use only one parquet from the FineWeb-Edu dataset, see pl_data below.

# path = "/Volumes/Archive/HF_DataSets/data/"
# path2 = "/Volumes/Archive/HF_DataSets/smol-smoltalk/data/"
pl_data = "/Volumes/Archive/HF_DataSets/data/CC-MAIN-2025-26/000_00000.parquet"

####
tok = BPE_Tokenizer()
tok.load_tokenizer("saved_tokenizer_1.txt")
chunk_size = 1000
encoded_docs_batch = []
pf = pq.ParquetFile(pl_data)


toks1 = 0
total_el_time_batch_enc = 0
it = iter(pf.iter_batches(batch_size=chunk_size, columns=["text"]))
first = next(it)
with open("laptop_data_encoded_val.bin","wb") as f:
    t1 = time.perf_counter()
    enc = tok.batch_encode([t for t in first.column("text").drop_null().to_pylist()])
    t2 = time.perf_counter()
    total_el_time_batch_enc += t2 - t1
    arr = np.fromiter(chain.from_iterable(enc),dtype=np.uint16)
    toks1 += len(arr)
    arr.tofile(f)

toks2 = 0
with open("laptop_data_encoded.bin","wb") as f:
    for i, batch in enumerate(it):
        if i % 20 == 0:
            print(f"batch {i}, toks {toks2}")
        if toks2 > 35000000:
            print("docs above 35M, breaking loop.")
            break
        batch_list = [t for t in batch.column("text").drop_null().to_pylist()]
        t1 = time.perf_counter()
        encoded_docs_batch = tok.batch_encode(batch_list)
        t2 = time.perf_counter()
        total_el_time_batch_enc += t2 - t1

        
        arr = np.fromiter(chain.from_iterable(encoded_docs_batch), dtype=np.uint16)
        
        toks2 += len(arr)
        arr.tofile(f)

print(f"Total Elapsed time for encoding only: {total_el_time_batch_enc}. Total toks: {toks1+toks2}. Toks per sec: {(toks1+toks2)/total_el_time_batch_enc}")

    







