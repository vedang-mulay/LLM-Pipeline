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
import time,json
from functools import partial
from concurrent.futures import ProcessPoolExecutor

# initial run will use only one parquet from the FineWeb-Edu dataset, see pl_data below.

# path = "/Volumes/Archive/HF_DataSets/data/"
# path2 = "/Volumes/Archive/HF_DataSets/smol-smoltalk/data/"


####




def worker_setup(tok_path):
    global tok
    tok = BPE_Tokenizer()
    tok.load_tokenizer(tok_path)



def encode_to_file(path,split,chunk_size,output_dir,shard_limit,token_limit = None):
    p = pathlib.Path(path)

    path_name = p.name
    path_stem = p.stem
    path_suffix = p.suffix
    path_parent = p.parent.name

    pf = pq.ParquetFile(path)
    total_el_time_batch_enc = 0
    it = iter(pf.iter_batches(batch_size=chunk_size, columns=["text"]))

    toks = 0
    toks_total = 0
    shard_index = 0
    stop_flag = False
    tok_dict = {}
    while True:
        
        stop_flag = True
        file_path_key =  path_parent + "_" + path_stem + f"_{split}_shard_{shard_index:04d}.bin"
        file_path = output_dir + "/" + file_path_key
        
        with open(file_path,"wb") as f:
            for i, batch in enumerate(it):
                if i % 20 == 0:
                    print(f"Worker {path_stem}, batch {i}, toks {toks}")
                if token_limit and toks_total >= token_limit:
                    print(f"Worker {path_stem}, reached token limit: {token_limit}, current tokens are {toks_total}")
                    stop_flag = True
                    break
                batch_list = batch.column("text").drop_null().to_pylist()
                t1 = time.perf_counter()
                encoded_docs_batch = tok.batch_encode(batch_list)
                t2 = time.perf_counter()
                total_el_time_batch_enc += t2 - t1
                
                arr = np.fromiter(chain.from_iterable(encoded_docs_batch), dtype=np.uint16)
                toks_total += len(arr)
                toks += len(arr)
                arr.tofile(f)
                if toks > shard_limit:
                    print(f"Worker {path_stem}, docs above 100M, toks2 is {toks}, total toks2 {toks_total}, breaking loop.")
                    stop_flag=False
                    tok_dict[file_path_key] = {"split":split, "tokens": toks}
                    toks = 0
                    shard_index += 1
                    break

        if toks > 0:
            print(f"Worker {path_stem}, End of file final shard. toks {toks} toks_total {toks_total}")
            tok_dict[file_path_key] = {"split":split, "tokens": toks}
        if stop_flag:
            if toks == 0:
                os.remove(file_path)
            break
    return {"shard dict":tok_dict,"encoding seconds": total_el_time_batch_enc,"total tokens":toks_total,"source":str(path)}



def main():
    t_total1 = time.perf_counter()
    tokenizer_fp = "saved_tokenizer_2.txt"
    root = pathlib.Path("/Volumes/Archive/HF_DataSets/data/CC-MAIN-2025-26/")
    files = sorted(root.rglob("*.parquet"))
    kept = [p for p in files if not p.name.startswith(".")]
    val_parquet = kept[0]
    train_parquets = kept[1:3]
    worker_setup(tokenizer_fp)
    chunk_size = 1000
    token_limit_val = 2_000_000
    token_limit_train = 3_000_000
    shard_limit = 1_000_000
    out_dir = "shards/test"
    pathlib.Path(out_dir).mkdir(parents=True, exist_ok=True)
    val_dict = encode_to_file(split="val",chunk_size=chunk_size,
                                    path=val_parquet,
                                    output_dir=out_dir,
                                    shard_limit=shard_limit,
                                    token_limit=token_limit_val)
    job = partial(encode_to_file, split="train",chunk_size=chunk_size,output_dir=out_dir,shard_limit=shard_limit,token_limit=token_limit_train)
    total_time_batch_enc = val_dict["encoding seconds"]
    toks_total = val_dict["total tokens"]
    with ProcessPoolExecutor(max_workers=2, initializer = worker_setup, initargs=(tokenizer_fp,)) as pool:
        results = list(pool.map(job, train_parquets))
    final_results= {}

    val_key = val_parquet.parent.name + "_" + val_parquet.stem

    final_results[val_key] = val_dict["shard dict"]
    for r in results:
        total_time_batch_enc += r["encoding seconds"]
        toks_total += r["total tokens"]
        path = pathlib.Path(r["source"])
        final_results[path.parent.name + "_" + path.stem] = r["shard dict"]
    train_tokens = 0
    val_tokens = 0

    for k,v in final_results.items():
        for k2,v2 in v.items():
            if v2["split"] == "val":
                val_tokens += v2["tokens"]
            elif v2["split"] == "train":
                train_tokens += v2["tokens"]
    assert train_tokens + val_tokens == toks_total, "Token counts don't match."
    bod_id = tok.get_special_id("<|BOD|>")
    manifest = {"shards":final_results,
                "train_tokens": train_tokens,
                "val_tokens": val_tokens,
                "tokenizer_file": tokenizer_fp,
                "vocab_size": tok.get_vocab_size(),
                "bod_id":bod_id,
                "dtype": "uint16",
                "val_source": str(val_parquet),
                "train_sources": [str(tps) for tps in train_parquets],
                "shard_limit": shard_limit,
                "token_limit_train": token_limit_train,
                "token_limit_val": token_limit_val,
                "chunk_size": chunk_size
                }
    with open(out_dir + "/manifest.json","w") as f:
        json.dump(manifest,f,indent=2)


    t_total2 = time.perf_counter()
    total_elapsed = t_total2 - t_total1
    
    
    print(f"Total Elapsed time for encoding only: {total_time_batch_enc}. Total toks: {toks_total}. Toks per sec: {(toks_total)/total_time_batch_enc}")
    print(f"Total Elapsed time for entire script: {total_elapsed}; total token rate: {toks_total/total_elapsed}")
    
    print(f"train tokens: {train_tokens}, val tokens: {val_tokens}")


if __name__ == "__main__":
    main()








