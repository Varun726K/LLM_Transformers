# Experiment 1: Transformer Encoder (Autoencoding)

## Objective
To understand Transformer Encoder, Self-Attention, and Autoencoding masked language modeling.

## Architecture
The Encoder consists of a stack of layers, each containing:
1.  **Multi-Head Self-Attention**: Calculates attention weights between all pairs of tokens.
2.  **Feed-Forward Network**: Processes each token independently.
3.  **Residual Connections & Layer Normalization**.
4.  **Positional Encoding**: Adds order information to the embeddings.

### Flow
Input -> Embedding -> Positional Encoding -> [Attention -> Add&Norm -> FeedForward -> Add&Norm] x N -> Linear -> Softmax

## Autoencoding / Masked Language Modeling
We train the model to predict masked words in a sentence.
- **Input**: "Transformers use [MASK] attention"
- **Target**: "Transformers use self attention"

## How to Run
1.  Run the training script:
    ```bash
    python train_mlm.py
    ```
2.  The script will train the model and print reconstructed sentences.
3.  Open `visualize_attention.ipynb` to explore attention maps.

## Sample Output
```
In: Transformers use [MASK] attention
Out: transformers use self attention
```
