# Mini GPT — Shakespeare from Scratch

A character-level language model built **entirely from scratch** in PyTorch. Trained on the TinyShakespeare dataset (~1.1M characters).

## Architecture

| Component | Value |
|-----------|-------|
| Type | Decoder-only Transformer (Pre-Norm) |
| Parameters | **10.79M** |
| Layers | 6 transformer blocks |
| Attention Heads | 6 (64 dims each) |
| Embedding Dim | 384 |
| Context Window | 256 tokens |
| Dropout | 0.2 |

## Training Results

**GPU:** NVIDIA RTX 3090 Ti (24GB) | **Total: 13,000 steps in ~19 min**

| Step | Train Loss | Val Loss |
|------|-----------|----------|
| 0 | 4.3650 | 4.3640 |
| 1,000 | 2.1880 | 2.2216 |
| 3,000 | 1.6348 | 1.8033 |
| 6,000 | 1.2720 | 1.5360 |
| 9,000 | 1.1235 | **1.4828** (best) |
| 12,000 | 1.0062 | 1.5169 |

> Overfitting begins after ~9K steps (val loss rises while train loss drops)

## Block Variant Ablation

| Variant | Residual | LayerNorm | Result |
|---------|----------|-----------|--------|
| Bare | No | No | Fails to train |
| NormOnly | No | Yes | Slightly better, still poor |
| ResidualOnly | Yes | No | Trains but unstable |
| **Full (Pre-Norm)** | **Yes** | **Yes** | **Fast, stable** |

## Sample Output

See generated_3000_tokens.txt. Preview:

> Hath return'd of forces so depars'd her blood, And bloody purple this chairs abroad those banishment That tentitutes gold one more armiument To some perpetual.

## Key Learnings

1. Residual connections are critical for gradient flow in deep networks
2. LayerNorm stabilizes activations across layers
3. Pre-Norm (normalize before attention) > Post-Norm
4. Scaling Q.K by sqrt(d) prevents softmax saturation
5. Val loss divergence after 9K steps signals overfitting

## Usage
```bash
python train_gpt.py --variant full    # train
python train_more.py                  # continue training
python generate.py                    # generate from checkpoint
```

Based on Andrej Karpathy's nanoGPT lecture series.
