
from datasets import load_dataset

ds = load_dataset("HuggingFaceFW/fineweb-edu", "default",split="train",streaming=True)

print(len(list(next(iter(ds)))))

ds = load_dataset()