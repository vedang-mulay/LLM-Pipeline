# WIP, Not yet finished

import polars as pl

import torch
import torch.nn as nn
import torch.nn.functional as F

import os, pathlib

counter = 0
path = "/Volumes/Archive/HF_DataSets/data/"
pl_data = pathlib.Path(path)
train_split_point = 0.7

sorted_list_pqts = sorted([f for f in pl_data.rglob("*.parquet") if not f.startswith(".")])
list_len = len(sorted_list_pqts)
train_split_point = int(list_len*train_split_point)
train = sorted_list_pqts[:train_split_point]
val = sorted_list_pqts[train_split_point:]
