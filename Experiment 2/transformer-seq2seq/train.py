import torch
import torch.nn as nn
import torch.optim as optim
from transformer import Seq2SeqTransformer
from encoder import TransformerEncoder
from decoder import TransformerDecoder
import re

# --- Dataset (Input S36-S70) ---
# Format: (Type, Input, Output)
data = [
    ("Paraphrase", "AI improves healthcare", "AI enhances medical diagnosis and treatment"),
    ("Paraphrase", "Transformers process data in parallel", "Transformers handle sequences simultaneously"),
    ("Q&A", "What is self-attention?", "Self-attention relates each word to every other word"),
    ("Q&A", "Why is positional encoding required?", "Positional encoding provides word order information"),
    ("Text Generation", "In the future, AI will", "In the future, AI will automate decision systems"),
    ("Text Generation", "Deep learning models can", "Deep learning models can learn abstract features"),
    ("Seq2Seq", "Machine learning helps", "Machine learning helps in data-driven decisions"),
    ("Paraphrase", "Attention improves NLP accuracy", "Attention mechanisms increase NLP performance"),
    ("Q&A", "What is autoregression?", "Autoregression generates output tokens sequentially"),
    ("Text Generation", "Transformers are useful because", "Transformers are useful because they capture global context")
]

# Tokenizer
def tokenize(text):
    # Simple whitespace + punctuation removal
    return re.sub(r'[^\w\s]', '', text.lower()).split()

all_text = " ".join([d[1] for d in data] + [d[2] for d in data])
all_tokens = sorted(list(set(tokenize(all_text))))
vocab = {"[PAD]": 0, "[SOS]": 1, "[EOS]": 2}
for t in all_tokens:
    if t not in vocab:
        vocab[t] = len(vocab)
        
idx_to_word = {i: w for w, i in vocab.items()}
vocab_size = len(vocab)
print(f"Vocab Size: {vocab_size}")

def encode_text(text, add_eos=False):
    tokens = tokenize(text)
    indices = [vocab.get(t, vocab["[PAD]"]) for t in tokens]
    if add_eos:
        indices.append(vocab["[EOS]"])
    return indices

# Prepare Tensors
inputs = []
targets = []

for _, src_text, trg_text in data:
    inputs.append(torch.tensor(encode_text(src_text)))
    targets.append(torch.tensor(encode_text(trg_text, add_eos=True)))

max_len_src = max([len(seq) for seq in inputs])
max_len_trg = max([len(seq) for seq in targets])

src_pad_idx = vocab["[PAD]"]
trg_pad_idx = vocab["[PAD]"]

padded_inputs = torch.full((len(inputs), max_len_src), src_pad_idx, dtype=torch.long)
padded_targets = torch.full((len(targets), max_len_trg), trg_pad_idx, dtype=torch.long)

for i, seq in enumerate(inputs):
    padded_inputs[i, :len(seq)] = seq
for i, seq in enumerate(targets):
    padded_targets[i, :len(seq)] = seq

# --- Model Hyperparams ---
d_model = 32
num_heads = 2
d_ff = 64
num_layers = 2
dropout = 0.1
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

encoder = TransformerEncoder(vocab_size, d_model, num_heads, d_ff, num_layers, dropout=dropout)
decoder = TransformerDecoder(vocab_size, d_model, num_heads, d_ff, num_layers, dropout=dropout)
model = Seq2SeqTransformer(encoder, decoder, src_pad_idx, trg_pad_idx, device).to(device)

optimizer = optim.Adam(model.parameters(), lr=0.001)
criterion = nn.CrossEntropyLoss(ignore_index=trg_pad_idx)

padded_inputs = padded_inputs.to(device)
padded_targets = padded_targets.to(device)

print("Starting Training...")
for epoch in range(300):
    model.train()
    optimizer.zero_grad()
    
    # trg input for teacher forcing: [SOS] + seq (exclude EOS implies shifting?)
    # Wait, usually trg input to decoder is [SOS, w1, w2, ...]
    # Ground Truth for Loss is [w1, w2, ..., EOS]
    # Here we have targets which are [w1...wN, EOS]. 
    # We need to prepend [SOS] for decoder input.
    
    # Let's rebuild targets to explicitly include SOS for decoder input
    # and use the EOS version for loss.
    
    # Just construct decoder input on the fly
    batch_size = padded_targets.shape[0]
    sos_col = torch.full((batch_size, 1), vocab["[SOS]"], device=device, dtype=torch.long)
    
    trg_input = torch.cat((sos_col, padded_targets[:, :-1]), dim=1) 
    # This assumes padded_targets already has EOS at end. 
    # If len is max_len_trg, then trg_input is also max_len_trg.
    
    output = model(padded_inputs, trg_input)
    # output: [batch, trg_len, vocab_size]
    
    loss = criterion(output.view(-1, vocab_size), padded_targets.view(-1))
    loss.backward()
    optimizer.step()
    
    if (epoch+1) % 50 == 0:
        print(f"Epoch {epoch+1}, Loss: {loss.item():.4f}")

torch.save(model.state_dict(), "seq2seq.pth")
print("Model saved.")

# Expose model config for inference
import json
config = {
    "vocab": vocab,
    "d_model": d_model,
    "num_heads": num_heads,
    "d_ff": d_ff,
    "num_layers": num_layers,
    "max_len": 100 
}
with open("config.json", "w") as f:
    json.dump(config, f)
