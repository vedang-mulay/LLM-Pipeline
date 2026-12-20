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





    
    


if __name__ == "__main__":
    main()

