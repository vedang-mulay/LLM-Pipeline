# WIP, Not yet finished. Currently a single core process.

import polars as pl

import torch
import torch.nn as nn
import torch.nn.functional as F

import os, pathlib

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


####




def worker_setup(tok_path):
    global tok
    tok = BPE_Tokenizer()
    tok.load_tokenizer(tok_path)



def encode_to_file(chunk_size,path,output_dir,shard_limit,token_limit = None):
    p = pathlib.Path(path)

    path_name = p.name
    path_stem = p.stem
    path_suffix = p.suffix
    path_parent = p.parent.name

    pf = pq.ParquetFile(path)
    toks1 = 0
    total_el_time_batch_enc = 0
    it = iter(pf.iter_batches(batch_size=chunk_size, columns=["text"]))
    first = next(it)

    file_name_val = output_dir + "/" + path_parent + "_" + path_stem + "_encoded_val.bin"
    with open(file_name_val,"wb") as f:
        t1 = time.perf_counter()
        enc = tok.batch_encode([t for t in first.column("text").drop_null().to_pylist()])
        t2 = time.perf_counter()
        total_el_time_batch_enc += t2 - t1
        arr = np.fromiter(chain.from_iterable(enc),dtype=np.uint16)
        toks1 += len(arr)
        arr.tofile(f)

    toks2 = 0
    toks2_total = 0
    shard_index = 0
    stop_flag = False
    tok_dict = {}
    tok_dict[file_name_val] = toks1
    while True:
        
        stop_flag = True
        file_name = output_dir + "/" + path_parent + "_" + path_stem + f"_train_shard_{shard_index:04d}.bin"
        with open(file_name,"wb") as f:
            for i, batch in enumerate(it):
                if i % 20 == 0:
                    print(f"batch {i}, toks {toks2}")

                batch_list = batch.column("text").drop_null().to_pylist()
                t1 = time.perf_counter()
                encoded_docs_batch = tok.batch_encode(batch_list)
                t2 = time.perf_counter()
                total_el_time_batch_enc += t2 - t1
                
                arr = np.fromiter(chain.from_iterable(encoded_docs_batch), dtype=np.uint16)
                toks2_total += len(arr)
                toks2 += len(arr)
                arr.tofile(f)
                if toks2 > shard_limit:
                    print(f"docs above 100M, toks2 is {toks2}, total toks2 {toks2_total}, breaking loop.")
                    stop_flag=False
                    tok_dict[file_name] = toks2
                    toks2 = 0
                    shard_index += 1
                    break

        if toks2 > 0:
            print(f"End of file final shard. toks2 {toks2} toks2_total {toks2_total}")
            tok_dict[file_name] = toks2
        if stop_flag:
            if toks2 == 0:
                os.remove(file_name)
            break
    return tok_dict,total_el_time_batch_enc,toks1,toks2_total



def main():
    t_total1 = time.perf_counter()
    pl_data = "/Volumes/Archive/HF_DataSets/data/CC-MAIN-2025-26/000_00000.parquet"
    worker_setup("saved_tokenizer_2.txt")
    chunk_size = 1000
    
    token_limit = 5_000_000
    shard_limit = 100_000_000

    out_dir = "shards/test"
    pathlib.Path(out_dir).mkdir(parents=True, exist_ok=True)
    tok_dict, total_el_time_batch_enc, toks1, toks2_total = encode_to_file(chunk_size=chunk_size,
                                                                           path=pl_data,
                                                                           output_dir=out_dir,
                                                                           shard_limit=shard_limit,
                                                                           token_limit=token_limit)

    t_total2 = time.perf_counter()
    print(f"Total Elapsed time for encoding only: {total_el_time_batch_enc}. Total toks: {toks1+toks2_total}. Toks per sec: {(toks1+toks2_total)/total_el_time_batch_enc}")
    print(f"Total Elapsed time for entire script: {t_total2 - t_total1}")

if __name__ == "__main__":
    main()








