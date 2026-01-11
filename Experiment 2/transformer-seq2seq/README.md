# Experiment 2: Transformer Decoder (Seq2Seq / Autoregressive)

## Objective
To understand Transformer Decoder, Causal Masking, Autoregression, and Seq2Seq tasks.

## Architecture
The Encoder-Decoder architecture:
1.  **Encoder**: Standard Transformer Encoder (from Exp 1).
2.  **Decoder**: 
    - Masked Self-Attention (Causal Masking).
    - Cross-Attention (Attends to Encoder Output).
    - Feed-Forward Network.

## Causal Masking
During training, we mask the future tokens in the target sequence so the model can't "cheat" by seeing the next word. It must predict the next token based only on past tokens and the encoder output.

## How to Run
1.  Train the model:
    ```bash
    python train.py
    ```
2.  Run inference:
    ```bash
    python inference.py
    ```

## Sample Output
```
Input: What is self-attention?
Output: selfattention relates each word to every other word
```
