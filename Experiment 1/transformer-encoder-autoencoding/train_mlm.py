import torch
import torch.nn as nn
import torch.optim as optim
from encoder import TransformerEncoder
import re

# --- Dataset Preparation ---
data = [
    ("SAMPLE1", "AI", "Transformers use [MASK] attention", "Transformers use self attention"),
    ("SAMPLE2", "Space", "Mars is called the [MASK] planet", "Mars is called the red planet"),
    ("SAMPLE3", "Education", "Online learning improves [MASK] access", "Online learning improves educational access"),
    ("SAMPLE4", "Health", "Exercise improves [MASK] health", "Exercise improves mental health"),
    ("SAMPLE5", "Sports", "Cricket is a [MASK] sport", "Cricket is a popular sport"),
    ("SAMPLE6", "Computing", "Python is a [MASK] language", "Python is a programming language"),
    ("SAMPLE7", "AI", "Neural networks have [MASK] layers", "Neural networks have hidden layers"),
    ("SAMPLE8", "Environment", "Trees reduce [MASK] pollution", "Trees reduce air pollution"),
    ("SAMPLE9", "Robotics", "Robots perform [MASK] tasks", "Robots perform repetitive tasks"),
    ("SAMPLE10", "Energy", "Solar power is a [MASK] source", "Solar power is a renewable source")
]

full_text = " ".join([d[2] for d in data] + [d[3] for d in data])
all_tokens = sorted(list(set(re.sub(r'[^\w\s\[\]]', '', full_text.lower().replace("[mask]", "[MASK]")).split())))
if "[MASK]" not in all_tokens:
    all_tokens.append("[MASK]")
if "[PAD]" not in all_tokens:
    all_tokens.append("[PAD]")

vocab = {word: i for i, word in enumerate(all_tokens)}
idx_to_word = {i: word for word, i in vocab.items()}
vocab_size = len(vocab)
print(f"Vocab Size: {vocab_size}")

def encode_sentence(sentence):
    tokens = re.sub(r'[^\w\s\[\]]', '', sentence.lower().replace("[mask]", "[MASK]")).split()
    return [vocab.get(t, vocab["[PAD]"]) for t in tokens] 

inputs = []
targets = []

for _, _, masked_sent, target_sent in data:
    inputs.append(torch.tensor(encode_sentence(masked_sent)))
    targets.append(torch.tensor(encode_sentence(target_sent)))

max_len = max([len(seq) for seq in inputs]) 
pad_idx = vocab["[PAD]"]

# Pad
padded_inputs = torch.full((len(inputs), max_len), pad_idx, dtype=torch.long)
padded_targets = torch.full((len(targets), max_len), pad_idx, dtype=torch.long)

for i, seq in enumerate(inputs):
    padded_inputs[i, :len(seq)] = seq
for i, seq in enumerate(targets):
    padded_targets[i, :len(seq)] = seq

# --- Model ---
d_model = 16 
num_heads = 2
d_ff = 32
num_layers = 2
dropout = 0.1

model = TransformerEncoder(vocab_size, d_model, num_heads, d_ff, num_layers, max_len=max_len, dropout=dropout)

optimizer = optim.Adam(model.parameters(), lr=0.005)
criterion = nn.CrossEntropyLoss(ignore_index=pad_idx)

print("Starting Training...")
for epoch in range(200):
    optimizer.zero_grad()
    output = model(padded_inputs)
    loss = criterion(output.view(-1, vocab_size), padded_targets.view(-1))
    loss.backward()
    optimizer.step()
    
    if (epoch+1) % 50 == 0:
        print(f"Epoch {epoch+1}, Loss: {loss.item():.4f}")

# --- Test ---
print("\n--- Evaluation ---")
model.eval()
with torch.no_grad():
    for _, _, masked_sent, target_sent in data:
        encoded = torch.tensor([encode_sentence(masked_sent)])
        output = model(encoded)
        predictions = torch.argmax(output, dim=-1)
        
        reconstructed_tokens = [idx_to_word[idx.item()] for idx in predictions[0]]
        # Filter out padding for display
        reconstructed_clean = [t for t in reconstructed_tokens if t != "[PAD]"]
        print(f"In: {masked_sent}")
        print(f"Out: {' '.join(reconstructed_clean)}")

torch.save(model.state_dict(), "encoder_mlm.pth")
