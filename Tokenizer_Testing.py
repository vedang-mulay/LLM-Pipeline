from bpe_tokenizer import BPE_Tokenizer

import polars as pl
import time
import numpy as np
from itertools import chain

tok = BPE_Tokenizer()

tok.load_tokenizer("saved_tokenizer_2.txt")

def bytes_to_text(bytes):
    return [b.decode() for b in bytes]

print(f"special <|BOD|> {tok.get_special_id("<|BOD|>")}")
print(f"special <|SYSTEM|> {tok.get_special_id("<|SYSTEM|>")}")
print(f"special <|USER|> {tok.get_special_id("<|USER|>")}")
print(f"special <|ASSISTANT|> {tok.get_special_id("<|ASSISTANT|>")}")
print(f"special <|END|> {tok.get_special_id("<|END|>")}")
print(f"special <|PAD|> {tok.get_special_id("<|PAD|>")}")

non_ascii = "Zoë's café in Kraków serves crème brûlée; 東京の朝は静かです, а вечер тёплый — naïve? Sí, ¡claro! 🙂 €5 ≈ ¥800."

spaced = "   The  quick   brown fox    jumps  over   the lazy   dog.   "

tabs_newlines = "\tIndented\tline\n\n\nThree newlines above,  two spaces here, and a trailing tab.\t\n"

edge_cases = [
    "",
    "a",
    " ",
    "     ",
    "\n",
    "Supercalifragilisticexpialidociousantidisestablishmentarianism",
    "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
    "1234567890 3.14159 -42 1,000,000",
    "hello@example.com https://example.org/path?x=1&y=2",
]

paragraph = (
    "The lighthouse keeper climbed the spiral stairs every evening, counting each "
    "of the ninety-two steps out of habit more than need. From the gallery he could "
    "see the harbor lights come on one by one, and beyond them the slow line of "
    "fishing boats returning with the tide. He trimmed the wick, polished the lens, "
    "and wrote the weather in the log: wind from the northwest, moderate swell, "
    "visibility good. Nothing in the entry suggested that this night would be "
    "different from the thousand before it, and for the first few hours, it was not."
)

long_text = """A river begins as almost nothing. High in the hills, rain collects in the hollows between rocks and seeps downward through moss and gravel until enough of it gathers to move. The first channel is narrow enough to step across. It runs clear and cold, fast over stones, and its sound carries a long way in the quiet.

Lower down, other streams join it. Each one brings water from a different slope, along with whatever that slope has to give: fine sand, fallen leaves, the minerals that color the banks red or grey. The channel widens and slows. Fish that could not have lived in the steep upper reaches find deep pools here, and herons stand at the edges waiting for them.

People have always settled beside rivers. Water for drinking and for crops is the obvious reason, but there are others. A river is a road that needs no building. Grain, timber, and stone can be floated downstream on rafts with far less effort than hauling them overland. Towns grew at the places where a river could be crossed, or where a waterfall forced travelers to unload their boats and carry the cargo around.

A river also keeps a record. In its bends, where the current slackens, it drops the material it has been carrying, the heaviest first. Layer upon layer, these deposits build up over centuries. Someone who digs into a riverbank can read the layers like pages: a band of coarse gravel from a great flood, a dark stripe of ash from a fire upstream, a thin line of clay from a long dry period when the water barely moved.

By the time it reaches the plain, the river has changed character entirely. It is broad and brown and unhurried, winding in wide loops across land it has built from its own sediment. Sometimes it cuts through the neck of a loop and abandons the old course, leaving a curved lake behind. The plain is covered with the traces of these former channels, visible from high ground as faint crescents in the fields.

At last the river meets the sea. Fresh water spreads over salt, the current dies, and the remaining silt settles to form mudflats and marshes. Birds gather there in great numbers. The water that fell as rain on a distant hillside has finished its journey, though not for long. The sun will lift it again, the wind will carry it inland, and somewhere in the hills it will begin once more."""

special_names = ["<|BOD|>", "<|SYSTEM|>", "<|USER|>", "<|ASSISTANT|>", "<|END|>", "<|PAD|>"]

##### ROUND TRIP

print(f"non_ascii test {non_ascii == bytes_to_text(tok.batch_decode(tok.batch_encode([non_ascii]),True))[0]}")



print(f"spaced test {spaced == bytes_to_text(tok.batch_decode(tok.batch_encode([spaced]),True))[0]}")
print(f"tabs_newlines test {tabs_newlines == bytes_to_text(tok.batch_decode(tok.batch_encode([tabs_newlines]),True))[0]}")
# Edge cases loop
for i,item in enumerate(edge_cases):
    print(f"edge cases test {i} {item == bytes_to_text(tok.batch_decode(tok.batch_encode([item]),True))[0]}")

print(f"paragraph test {paragraph == bytes_to_text(tok.batch_decode(tok.batch_encode([paragraph]),True))[0]}")
print(f"long_text test {long_text == bytes_to_text(tok.batch_decode(tok.batch_encode([long_text]),True))[0]}")

for i,s in enumerate(special_names):
    print(f"special names test {i} {s == bytes_to_text(tok.batch_decode(tok.batch_encode([s]),True))[0]}")

# Throughput measurement
tok_train_file_1 = "/Volumes/Archive/HF_DataSets/data/CC-MAIN-2025-26/000_00001.parquet"

df = pl.read_parquet(tok_train_file_1,columns=["text"], n_rows=5000)
texts = df['text'].drop_nulls().to_list()
start = time.perf_counter()
encoded_texts = tok.batch_encode(texts)
elapsed = time.perf_counter() - start
print(f"elapsed time is {elapsed}")
n_tokens = sum(len(doc) for doc in encoded_texts)
print(f"tokens per second {n_tokens / elapsed}")


ids = np.fromiter(chain.from_iterable(encoded_texts), dtype=np.uint16)
lengths = np.array([len(doc) for doc in encoded_texts],dtype=np.int64)
np.savez("encode_baseline.npz", ids=ids, lengths=lengths)

###### to load and compare:
# ref = np.load("encode_baseline.npz")
# np.array_equal(ids, ref["ids"])
# np.array_equal(lengths, ref['lengths'])