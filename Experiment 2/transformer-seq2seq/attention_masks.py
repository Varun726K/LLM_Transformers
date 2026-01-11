import torch

def create_padding_mask(seq):
    # seq: [batch_size, seq_len]
    # return: [batch_size, 1, 1, seq_len]
    # mask is 1 where not padding, 0 where padding? 
    # Usually in my attention implementation: "mask shape should be ... attn_scores.masked_fill(mask == 0, -1e9)"
    # So we want 0 for padding positions we want to ignore.
    # Assuming 0 is pad index.
    seq = torch.eq(seq, 0).float() # 1 where 0 (pad), 0 otherwise
    
    # Wait, if I want to mask OUT padding, I want 0 at padding positions.
    # If seq contains pad_idx (say 0), then seq==0 gives 1 at pad.
    # So I want the inverse for "keep".
    
    # Let's assume input is [batch, seq_len].
    # Pad index = 0.
    mask = (seq == 0) # True at pad
    return mask.unsqueeze(1).unsqueeze(2) == False # False at pad, True at content. 
    # Shape [batch, 1, 1, seq_len]

def create_causal_mask(size):
    # size: seq_len
    # return: [size, size]
    # Lower triangular matrix with 1s.
    mask = torch.triu(torch.ones(size, size), diagonal=1).type(torch.bool)
    # mask is True at upper triangle (future). We want to mask these OUT.
    # If we use masked_fill(mask == 0) for attention, we need 0 to be "ignore".
    # So we want 1s in lower triangle (keep) and 0s in upper.
    
    # Standard PyTorch transformer mask:
    # "mask contains -inf at positions to not attend".
    # My attention implementation: masked_fill(mask == 0, -1e9).
    # So mask should be 1 for keep, 0 for ignore.
    
    mask = torch.tril(torch.ones(size, size)).type(torch.bool)
    return mask

def create_masks(src, trg, pad_idx=0):
    # src: [batch, src_len]
    # trg: [batch, trg_len]
    
    src_mask = (src != pad_idx).unsqueeze(1).unsqueeze(2) # [batch, 1, 1, src_len]
    
    trg_pad_mask = (trg != pad_idx).unsqueeze(1).unsqueeze(2) # [batch, 1, 1, trg_len]
    trg_len = trg.shape[1]
    trg_causal_mask = create_causal_mask(trg_len).to(trg.device) # [trg_len, trg_len]
    
    # Combine pad and causal for target
    # We want to ignore if it is pad OR if it is future.
    # Keep if it is NOT pad AND NOT future.
    # trg_mask = trg_pad_mask & trg_causal_mask 
    # broadcasting [batch, 1, 1, trg_len] & [trg_len, trg_len] -> [batch, 1, trg_len, trg_len]
    
    trg_mask = trg_pad_mask & trg_causal_mask
    
    return src_mask, trg_mask
