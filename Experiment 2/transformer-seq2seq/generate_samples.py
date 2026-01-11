import torch
import json
from transformer import Seq2SeqTransformer
from encoder import TransformerEncoder
from decoder import TransformerDecoder
import re
import os

# Load Config
with open("config.json", "r") as f:
    config = json.load(f)

vocab = config["vocab"]
idx_to_word = {v: k for k, v in vocab.items()}
d_model = config["d_model"]
num_heads = config["num_heads"]
d_ff = config["d_ff"]
num_layers = config["num_layers"]
vocab_size = len(vocab)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Load Model
encoder = TransformerEncoder(vocab_size, d_model, num_heads, d_ff, num_layers)
decoder = TransformerDecoder(vocab_size, d_model, num_heads, d_ff, num_layers)
model = Seq2SeqTransformer(encoder, decoder, vocab["[PAD]"], vocab["[PAD]"], device).to(device)
model.load_state_dict(torch.load("seq2seq.pth"))
model.eval()

def translate_sentence(sentence, max_len=50):
    tokens = re.sub(r'[^\w\s]', '', sentence.lower()).split()
    src_indices = [vocab.get(t, vocab["[PAD]"]) for t in tokens]
    src_tensor = torch.tensor(src_indices).unsqueeze(0).to(device)
    
    src_mask = model.make_src_mask(src_tensor)
    enc_output = model.encoder(src_tensor, src_mask)
    
    trg_indices = [vocab["[SOS]"]]
    
    for i in range(max_len):
        trg_tensor = torch.tensor(trg_indices).unsqueeze(0).to(device)
        trg_mask = model.make_trg_mask(trg_tensor)
        
        output = model.decoder(trg_tensor, enc_output, src_mask, trg_mask)
        pred_token = output.argmax(2)[:,-1].item()
        
        trg_indices.append(pred_token)
        if pred_token == vocab["[EOS]"]:
            break
            
    decoded_words = [idx_to_word[i] for i in trg_indices[1:]] 
    if decoded_words and decoded_words[-1] == "[EOS]":
        decoded_words = decoded_words[:-1]
    return " ".join(decoded_words)

if not os.path.exists("samples"):
    os.makedirs("samples")

# Generate and Save
test_inputs = [
    "AI improves healthcare",
    "What is self-attention?",
    "Machine learning helps",
    "Transformers process data in parallel",
    "Deep learning models can"
]

with open("samples/generated_outputs.txt", "w") as f:
    f.write("Model Generation Samples\n========================\n\n")
    for sent in test_inputs:
        out = translate_sentence(sent)
        f.write(f"Input: {sent}\nOutput: {out}\n\n")
        print(f"Processed: {sent}")
