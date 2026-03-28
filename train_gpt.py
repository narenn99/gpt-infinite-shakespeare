"""
Mini GPT — Character-level language model trained on Shakespeare
4 Transformer Block variants to compare:
  1. Bare       — No residual, No LayerNorm
  2. NormOnly   — No residual, LayerNorm exists
  3. ResOnly    — Residual, No LayerNorm
  4. Full       — Residual + LayerNorm (production standard)

Usage:
  python train_gpt.py                  # runs all 4 experiments
  python train_gpt.py --variant full   # runs only the full variant
"""

import os
import argparse
import urllib.request
import torch
import torch.nn as nn
from torch.nn import functional as F

# ═══════════════════════════════════════════════════════════════
# 1. HYPERPARAMETERS
# ═══════════════════════════════════════════════════════════════
batch_size   = 32
block_size   = 256
lr           = 1e-4
n_embd       = 384
n_head       = 6
n_layer      = 6
dropout      = 0.2
max_iters    = 3000
eval_interval = 500
eval_iters   = 200
device       = 'cuda' if torch.cuda.is_available() else 'cpu'

print(f"Using device: {device}")

# ═══════════════════════════════════════════════════════════════
# 2. DATA — Download, encode, split
# ═══════════════════════════════════════════════════════════════
DATA_URL = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
DATA_FILE = "input.txt"

if not os.path.exists(DATA_FILE):
    print("Downloading Shakespeare dataset...")
    urllib.request.urlretrieve(DATA_URL, DATA_FILE)

with open(DATA_FILE, 'r', encoding='utf-8') as f:
    text = f.read()

chars = sorted(list(set(text)))
vocab_size = len(chars)

stoi = {ch: i for i, ch in enumerate(chars)}
itos = {i: ch for i, ch in enumerate(chars)}
encode = lambda s: [stoi[c] for c in s]
decode = lambda l: ''.join([itos[i] for i in l])

data = torch.tensor(encode(text), dtype=torch.long)
n = int(0.9 * len(data))
train_data = data[:n]
val_data   = data[n:]

print(f"Corpus: {len(text):,} chars | Vocab: {vocab_size}")
print(f"Train: {len(train_data):,} tokens | Val: {len(val_data):,} tokens")


def get_batch(split):
    d = train_data if split == 'train' else val_data
    ix = torch.randint(len(d) - block_size, (batch_size,))
    x = torch.stack([d[i:i+block_size] for i in ix])
    y = torch.stack([d[i+1:i+block_size+1] for i in ix])
    return x.to(device), y.to(device)


# ═══════════════════════════════════════════════════════════════
# 3. BUILDING BLOCKS — Head, MultiHead, FeedForward
# ═══════════════════════════════════════════════════════════════
class Head(nn.Module):
    """Single head of self-attention"""

    def __init__(self, head_size):
        super().__init__()
        self.key   = nn.Linear(n_embd, head_size, bias=False)
        self.query = nn.Linear(n_embd, head_size, bias=False)
        self.value = nn.Linear(n_embd, head_size, bias=False)
        self.register_buffer('tril', torch.tril(torch.ones(block_size, block_size)))
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        B, T, C = x.shape
        k = self.key(x)
        q = self.query(x)
        wei = q @ k.transpose(-2, -1) * (C ** -0.5)
        wei = wei.masked_fill(self.tril[:T, :T] == 0, float('-inf'))
        wei = F.softmax(wei, dim=-1)
        wei = self.dropout(wei)
        v = self.value(x)
        return wei @ v


class MultiHeadAttention(nn.Module):
    """Multiple heads running in parallel, then concatenated"""

    def __init__(self, num_heads, head_size):
        super().__init__()
        self.heads = nn.ModuleList([Head(head_size) for _ in range(num_heads)])
        self.proj = nn.Linear(n_embd, n_embd)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        out = torch.cat([h(x) for h in self.heads], dim=-1)
        return self.dropout(self.proj(out))


class FeedForward(nn.Module):
    """Expand 4x → ReLU → compress back"""

    def __init__(self, n_embd):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd),
            nn.ReLU(),
            nn.Linear(4 * n_embd, n_embd),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.net(x)


# ═══════════════════════════════════════════════════════════════
# 4. TRANSFORMER BLOCK VARIANTS
# ═══════════════════════════════════════════════════════════════

# Variant 1: No Residual, No LayerNorm
# x flows straight through — gradients vanish in deep networks
class BlockBare(nn.Module):
    def __init__(self, n_embd, n_head):
        super().__init__()
        head_size = n_embd // n_head
        self.sa = MultiHeadAttention(n_head, head_size)
        self.ffwd = FeedForward(n_embd)

    def forward(self, x):
        x = self.sa(x)
        x = self.ffwd(x)
        return x


# Variant 2: No Residual, but LayerNorm exists
# Norm stabilizes activations, but without residual, gradient highway is missing
class BlockNormOnly(nn.Module):
    def __init__(self, n_embd, n_head):
        super().__init__()
        head_size = n_embd // n_head
        self.ln1 = nn.LayerNorm(n_embd)
        self.sa = MultiHeadAttention(n_head, head_size)
        self.ln2 = nn.LayerNorm(n_embd)
        self.ffwd = FeedForward(n_embd)

    def forward(self, x):
        x = self.sa(self.ln1(x))       # norm → attention (no residual)
        x = self.ffwd(self.ln2(x))     # norm → ffwd     (no residual)
        return x


# Variant 3: Residual, No LayerNorm
# Gradient highway exists, but activations can drift in scale
class BlockResidualOnly(nn.Module):
    def __init__(self, n_embd, n_head):
        super().__init__()
        head_size = n_embd // n_head
        self.sa = MultiHeadAttention(n_head, head_size)
        self.ffwd = FeedForward(n_embd)

    def forward(self, x):
        x = x + self.sa(x)
        x = x + self.ffwd(x)
        return x


# Variant 4: Residual + LayerNorm (Pre-Norm) — the production standard
# Best of both worlds: stable activations + gradient highway
class BlockFull(nn.Module):
    def __init__(self, n_embd, n_head):
        super().__init__()
        head_size = n_embd // n_head
        self.ln1 = nn.LayerNorm(n_embd)
        self.sa = MultiHeadAttention(n_head, head_size)
        self.ln2 = nn.LayerNorm(n_embd)
        self.ffwd = FeedForward(n_embd)

    def forward(self, x):
        x = x + self.sa(self.ln1(x))      # norm → attention → residual
        x = x + self.ffwd(self.ln2(x))    # norm → ffwd     → residual
        return x


VARIANTS = {
    'bare':     (BlockBare,         'Bare (no residual, no norm)'),
    'norm':     (BlockNormOnly,     'Norm only (no residual)'),
    'residual': (BlockResidualOnly, 'Residual only (no norm)'),
    'full':     (BlockFull,         'Full (residual + norm)'),
}


# ═══════════════════════════════════════════════════════════════
# 5. GPT MODEL
# ═══════════════════════════════════════════════════════════════
class GPT(nn.Module):

    def __init__(self, block_class):
        super().__init__()
        self.token_embedding    = nn.Embedding(vocab_size, n_embd)
        self.position_embedding = nn.Embedding(block_size, n_embd)
        self.blocks = nn.Sequential(*[block_class(n_embd, n_head) for _ in range(n_layer)])
        self.ln_f   = nn.LayerNorm(n_embd)
        self.lm_head = nn.Linear(n_embd, vocab_size)

    def forward(self, idx, targets=None):
        B, T = idx.shape
        tok_emb = self.token_embedding(idx)
        pos_emb = self.position_embedding(torch.arange(T, device=device))
        x = tok_emb + pos_emb
        x = self.blocks(x)
        x = self.ln_f(x)
        logits = self.lm_head(x)

        if targets is None:
            return logits, None

        B, T, C = logits.shape
        loss = F.cross_entropy(logits.view(B*T, C), targets.view(B*T))
        return logits, loss

    def generate(self, max_new_tokens=500):
        idx = torch.zeros((1, 1), dtype=torch.long, device=device)
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -block_size:]
            logits, _ = self(idx_cond)
            probs = F.softmax(logits[:, -1, :], dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)
            idx = torch.cat([idx, idx_next], dim=1)
        return decode(idx[0].tolist())


# ═══════════════════════════════════════════════════════════════
# 6. TRAINING LOOP
# ═══════════════════════════════════════════════════════════════
def train(block_class, name):
    model = GPT(block_class).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    params = sum(p.numel() for p in model.parameters()) / 1e6
    history = {'steps': [], 'train': [], 'val': []}

    print(f"\n{'='*60}")
    print(f"  {name}  ({params:.2f}M params)")
    print(f"{'='*60}")

    for step in range(max_iters):

        # --- eval ---
        if step % eval_interval == 0:
            model.eval()
            losses = {}
            with torch.no_grad():
                for split in ['train', 'val']:
                    L = torch.zeros(eval_iters)
                    for k in range(eval_iters):
                        X, Y = get_batch(split)
                        _, loss = model(X, Y)
                        L[k] = loss.item()
                    losses[split] = L.mean().item()
            history['steps'].append(step)
            history['train'].append(losses['train'])
            history['val'].append(losses['val'])
            print(f"  Step {step:5d}  |  train {losses['train']:.4f}  |  val {losses['val']:.4f}")
            model.train()

        # --- train step ---
        xb, yb = get_batch('train')
        _, loss = model(xb, yb)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

    # Final eval
    print(f"  {'—'*50}")
    print(f"  Final     |  train {history['train'][-1]:.4f}  |  val {history['val'][-1]:.4f}")

    return model, history


# ═══════════════════════════════════════════════════════════════
# 7. RUN EXPERIMENTS + PLOT + GENERATE
# ═══════════════════════════════════════════════════════════════
if __name__ == '__main__':

    parser = argparse.ArgumentParser()
    parser.add_argument('--variant', type=str, default='all',
                        choices=['all', 'bare', 'norm', 'residual', 'full'],
                        help='Which variant to train (default: all)')
    args = parser.parse_args()

    # Decide which variants to run
    if args.variant == 'all':
        to_run = VARIANTS
    else:
        key = args.variant
        to_run = {key: VARIANTS[key]}

    # Train
    all_results = {}
    best_model = None
    for key, (block_cls, name) in to_run.items():
        model, history = train(block_cls, name)
        all_results[name] = history
        if key == 'full':
            best_model = model

    # Plot (save to file, no display needed)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    for name, hist in all_results.items():
        ax1.plot(hist['steps'], hist['train'], marker='o', label=name)
        ax2.plot(hist['steps'], hist['val'],   marker='o', label=name)

    ax1.set_title('Train Loss'); ax1.set_xlabel('Step'); ax1.set_ylabel('Loss')
    ax1.legend(); ax1.grid(True)
    ax2.set_title('Val Loss');   ax2.set_xlabel('Step'); ax2.set_ylabel('Loss')
    ax2.legend(); ax2.grid(True)
    plt.tight_layout()
    plt.savefig('loss_comparison.png', dpi=150)
    print("\nPlot saved → loss_comparison.png")

    # Generate sample from best model
    if best_model is not None:
        print("\n" + "="*60)
        print("  Generated Shakespeare (Full variant)")
        print("="*60)
        print(best_model.generate(500))
