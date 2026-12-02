
## TODO: split into words that include a space or end-word symbol
## Best to do this with a regex pattern

import re

re_ = r"[\w]+\b\s|[\w]+[.,!?;:]"

text = "The tokenization algorithm reads the corpus, and the corpus rewards the algorithm with repetition. Repetition is the foundation of compression: when the algorithm encounters the same characters again and again, it merges the characters into larger and larger units. Consider the words internationalization, internationally, and international; the algorithm should discover that international is a reusable unit, and that internationalization is simply international plus a suffix. Likewise, misunderstanding, understanding, and understandable share the unit understand, while characterization, characteristically, and uncharacteristic share the unit character. Short words such as the, and, of, and that appear constantly, so the algorithm should merge the short words early; long words such as electroencephalography, counterrevolutionary, and incomprehensibility appear rarely, so the algorithm should split the long words into smaller, reusable pieces. A good tokenization of this corpus therefore produces few tokens for the repeated words and several tokens for the rare words, and a good tokenization of the corpus can always be reversed to recover the corpus exactly."
vocab_size = 50000

# text_word_tokens = text3.split(" ")
text_word_tokens = re.findall(re_,text)

word_token_freq = {}

def replace_with_sub(text, sub, indices, rep_sub):
    replacements = 0
    for idx in indices:
        text[(idx + replacements * (len(rep_sub)-len(sub))):(idx+len(sub)+ replacements * (len(rep_sub)-len(sub)))] = rep_sub
        replacements += 1
    return text


def findall_list(list_, sublist, overlapping=False):
    sublist_len = len(sublist) if overlapping is False else 1
    idx_list = []
    for i in range(len(list_) - sublist_len+1):
        j = 0
        for j in range(sublist_len):
            if list_[i+j] != sublist[j]:
                break
            if j == sublist_len -1:
                idx_list.append(i)
                i += sublist_len
    return idx_list

# results in a dict of unique words with instance counts
def get_word_token_freq(text_word_tokens):
    word_token_freq = {}
    for wt in text_word_tokens:
        if wt in word_token_freq.keys():
            word_token_freq[wt] += 1
        else:
            word_token_freq[wt] = 1
    return word_token_freq


def accumulate_sub_word_freqs(list_bytes,word_freq):
    for i in range(len(list_bytes)-1):
        pair = (list_bytes[i],list_bytes[i+1])
        if pair in subword_token_freq.keys():
            subword_token_freq[pair] += word_freq
        else:
            subword_token_freq[pair] = word_freq
    return 


def full_decode_from_list(id_list):
    while max(id_list) > 255:
        for c in id_list:
            if c in unmerges.keys():
                idxs = findall_list(id_list,[c])
                id_list = replace_with_sub(id_list,[c],idxs,list(unmerges[c]))
    return bytes(id_list).decode("utf-8",errors="replace")

def decode_from_list(id_list):
    # print(f"decode from list: id_list{id_list}, {max(id_list)}")
    while max(id_list) > 255:
        for c in id_list:
            if c in unmerges.keys():
                idxs = findall_list(id_list,[c])
                id_list = replace_with_sub(id_list,[c],idxs,list(unmerges[c]))
    return id_list

counter = 0
word_token_freq = get_word_token_freq(text_word_tokens)
merges = {}
unmerges = {}
vocab = {i: bytes([i]) for i in range(256)}
next_merge_token = 256
while len(vocab) < vocab_size:
    subword_token_freq = {}
    counter += 1
    if counter > 10000:
        break
    print(f"ITERATION {counter}, len of vocab {len(vocab)}/{vocab_size}, length of word token freq {len(word_token_freq)}")
    for wt,freq in word_token_freq.items():
        # word_freq = findall_list(text_word_tokens,[wt])

        bytes_ = bytearray(wt,encoding="utf-8")
        list_of_bytes = list(bytes_) # convert the letters to byte numbers 0 - 255
        # print(f"size of merges: {len(merges)}, list: {merges}")
        for (k1,k2),v in merges.items():
            # apply compress
            # print(f"inside merge loop, keys: {(k1,k2)} and value {v}")
            key_list = [k1,k2]
            indices_sub = findall_list(list_of_bytes,key_list)
            list_of_bytes = replace_with_sub(list_of_bytes,key_list,indices_sub,[v])

        
        accumulate_sub_word_freqs(list_of_bytes,freq)
    
    # print(subword_token_freq)
    
    max_freq_sub_word_value = -1
    if len(subword_token_freq) > 0:
        max_freq_sub_word_key,max_freq_sub_word_value = max(subword_token_freq.items(), key=lambda kv: kv[1])


    print(f"max_freq_sub_word_key {max_freq_sub_word_key}; max_freq_sub_word_value {max_freq_sub_word_value}")
    if max_freq_sub_word_value == 0:
        print("continuing: max_freq_sub_word_value is 0")
        continue
    if max_freq_sub_word_value == 1:
        print("breaking: max_freq_sub_word_value is 1")
        break
    else:
        merges[max_freq_sub_word_key] = next_merge_token
        unmerges[next_merge_token] = max_freq_sub_word_key
        
        decoded_keys = decode_from_list(list(max_freq_sub_word_key))
        vocab[next_merge_token] = decoded_keys
        next_merge_token += 1


print("out of while loop:")
print(f"original token list (base vocab): {text_word_tokens}")

print(f"after loop decoded vocab {vocab}")


for k,v in vocab.items():
    
    print(f"k is {k}, v is {v}, decoded v is '{full_decode_from_list(list(v))}'")