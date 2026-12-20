from Misc_Func import load_state_dict_,get_best_device,get_val_loss,get_batch,generate_ids

from Model import Model
from Config import Config
from bpe_tokenizer import BPE_Tokenizer

import torch
import torch.nn as nn
import numpy as np



def main():
    device = get_best_device()
    print(f"device is {device}")
    m, o, cfg, step, train_loss, val_loss = load_state_dict_("chkpt.pt",device)
    m.eval()

    val = np.memmap("laptop_data_encoded_val.bin",dtype=np.uint16, mode="r")
    torch.manual_seed(cfg.seed)
    val_batches = [get_batch(val,cfg,device) for _ in range(cfg.val_steps)]

    val_loss_cptd = get_val_loss(m,val_batches)
    if val_loss_cptd != val_loss:
        print(f"computed val loss is not the same as val loss from loaded checkpoint. Computed {val_loss_cptd}, loaded {val_loss}.")
        return
    else:
        print("saved val loss matches the computed val loss.")

    tok = BPE_Tokenizer()
    tok.load_tokenizer("saved_tokenizer_1.txt")

    bod_id = tok.get_special_id('<|BOD|>')
    end_id = tok.get_special_id('<|END|>')

    print(f"BOD token is {bod_id}, END token is {end_id}")

    vocab_size_from_func = tok.get_vocab_size()
    vocab_size_from_cfg = cfg.vocab_size
    if vocab_size_from_cfg == vocab_size_from_func:
        print("vocab sizes match")
    else:
        print(f"vocab sizes don't match. vocab size from func: {vocab_size_from_func}; vocab size from cfg {vocab_size_from_cfg}.")

    
    start_bod = torch.tensor([[bod_id]],dtype=torch.long,device=device)
    print(f"start bod shape {start_bod.shape}")
    bod_return, _ = m(start_bod)
    print("printing returned values after BOD:")
    print(bod_return)
    print(f"arg max is {torch.argmax(bod_return)}")

    gen_ids = generate_ids(m,start_bod,1,.8,bod_id,cfg,5)
    print(f"generated id(s): {gen_ids}")
    print(f"type of gen_ids {type(gen_ids)}")
    decoded = tok.batch_decode(gen_ids.tolist())
    print(f"decoded: {decoded}")

    encoded_2 = tok.batch_encode(["The"])
    encoded_2_tensor = torch.tensor(encoded_2,device=device)
    print(f"encoded test 1 'The': {encoded_2}")
    gen_ids2 = generate_ids(m,encoded_2_tensor,1,.8,bod_id,cfg,5)
    print(f"The gen test: {gen_ids2}")
    decoded_2 = tok.batch_decode(gen_ids2.tolist())
    print(f"'The' test decoded: {decoded_2}")

    long_text = """
    The water cycle is the process by which
    Photosynthesis is important because
    In mathematics, a prime number is
    The American Civil War began in
    Students who want to improve their writing should
    There are three main types of rocks:
    The human heart has four chambers, which
    One of the most important inventions in history was
    To solve this problem, we first need to
    Climate change refers to
    """

    long_text_encoded = tok.batch_encode([long_text])
    lt_tensor = torch.tensor(long_text_encoded, device=device)
    lt_gen = generate_ids(m,lt_tensor,30,.8,bod_id,cfg,5)

    lt_dec = tok.batch_decode(lt_gen.tolist())
    print(f"long text test: {lt_dec[0]}")






    
    


if __name__ == "__main__":
    main()

