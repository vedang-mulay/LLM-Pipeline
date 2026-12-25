import numpy as np

data_new = np.load("encode_baseline.npz")
print(data_new.files)
print(data_new['lengths'])

data_old = np.load("encode_baseline_old.npz")
print(data_old.files)
print(data_old['lengths'])

print(np.array_equal(data_old["ids"],data_new["ids"]))