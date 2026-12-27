
import numpy as np
import pyarrow as pa
import json
import pyarrow.compute as pc
import pyarrow.parquet as pq

# fp = "/Volumes/Archive/HF_DataSets/data/CC-MAIN-2025-26/000_00000.parquet"
# fp2 = "/Volumes/Archive/HF_DataSets/data/CC-MAIN-2025-26/000_00014.parquet"
# print(pq.ParquetFile(fp2).metadata.num_rows * 1076)
out_dir = "shards/test/"

with open(out_dir+"manifest.json") as f:
    json_f = json.load(f)

validation_arrays = []
training_arrays = []
validation_tokens_list = []
training_tokens_list = []
for k,v in json_f["shards"].items():
    for k2,v2 in v.items():
        full_path = out_dir + k2
        arr = np.memmap(full_path,dtype=json_f["dtype"],mode="r")
        assert len(arr) == v2["tokens"], "Array len is not the same as token count in the manifest"
        if v2["split"] == "val":
            validation_arrays.append(arr)
            validation_tokens_list.append(v2["tokens"])
        elif v2["split"] == "train":
            training_arrays.append(arr)
            training_tokens_list.append(v2["tokens"])
        else:
            raise RuntimeError("No val or train found in the split, check the file to make sure the contents exist.")

print(f"Training arrays len: {len(training_arrays)}")
print(f"Validation arrays len: {len(validation_arrays)}")
print(f"Sum of training tokens: {sum(training_tokens_list)}")
print(f"type(training arrays [0]): {type(training_arrays[0])}")
print(f"training_arrays[0][:5]: {training_arrays[0][:5]}")

