import torch
import torch.nn as nn
import seaborn as sns
import matplotlib.pyplot as plt
from encoder import TransformerEncoder
import re
import os

# Re-import necessary components (quick hack to avoid circular dependencies if files aren't perfectly structured as modules)
# Ideally we import from train_mlm, but cleaner to redefine config here for a standalone generation script if train_mlm is messy.
from train_mlm import vocab, idx_to_word, encode_sentence, d_model, num_heads, d_ff, num_layers, max_len

model = TransformerEncoder(len(vocab), d_model, num_heads, d_ff, num_layers, max_len=max_len)
model.load_state_dict(torch.load("encoder_mlm.pth"))
model.eval()

def save_attention(sentence, filename):
    encoded = torch.tensor([encode_sentence(sentence)])
    
    attn_maps = []
    def hook_fn(module, input, output):
        attn_maps.append(output[1].detach())
    
    handle = model.layers[0].self_attn.register_forward_hook(hook_fn)
    output = model(encoded)
    handle.remove()
    
    att_weights = attn_maps[0][0] 
    tokens = sentence.lower().split() # Simple split matching our simple tokenizer logic roughly
    
    # Plot Head 1
    plt.figure(figsize=(8,6))
    sns.heatmap(att_weights[0], xticklabels=tokens, yticklabels=tokens, cmap='viridis', annot=True)
    plt.title(f'Self-Attention Weights: "{sentence}"')
    plt.savefig(f"results/{filename}")
    print(f"Saved {filename}")

if not os.path.exists("results"):
    os.makedirs("results")

save_attention("Transformers use [MASK] attention", "attention_heatmap.png")

# Also save sample reconstructions text
with open("results/reconstructions.txt", "w") as f:
    f.write("Input: Transformers use [MASK] attention\n")
    # Predict
    enc = torch.tensor([encode_sentence("Transformers use [MASK] attention")])
    out = model(enc)
    pred = torch.argmax(out, dim=-1)[0]
    rec = [idx_to_word[i.item()] for i in pred]
    f.write(f"Output: {' '.join(rec)}\n")
