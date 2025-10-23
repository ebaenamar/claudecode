#!/usr/bin/env python3
"""
Train Chita-32 from scratch on TinyStories
Simple training script without QAT for faster convergence
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
import numpy as np
from pathlib import Path
from tqdm import tqdm
import json
import argparse
import struct

try:
    from datasets import load_dataset
except:
    print("ERROR: pip install datasets")
    exit(1)


class TinyStoriesDataset(Dataset):
    def __init__(self, split='train', seq_len=128, max_samples=None):
        print(f"Loading TinyStories {split} split...")
        self.dataset = load_dataset("roneneldan/TinyStories", split=split)
        if max_samples:
            self.dataset = self.dataset.select(range(min(max_samples, len(self.dataset))))
        self.seq_len = seq_len
        print(f"Loaded {len(self.dataset)} samples")

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        text = self.dataset[idx]['text']
        # UTF-8 byte encoding
        tokens = [min(b, 255) for b in text.encode('utf-8')[:self.seq_len + 1]]

        # Pad if needed
        if len(tokens) < self.seq_len + 1:
            tokens = tokens + [0] * (self.seq_len + 1 - len(tokens))

        tokens = torch.tensor(tokens[:self.seq_len + 1], dtype=torch.long)
        return tokens[:-1], tokens[1:]


class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        rms = torch.sqrt(torch.mean(x ** 2, dim=-1, keepdim=True) + self.eps)
        return (x / rms) * self.weight


class Attention(nn.Module):
    def __init__(self, dim, n_heads, n_kv_heads):
        super().__init__()
        self.dim = dim
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.head_dim = dim // n_heads
        self.n_rep = n_heads // n_kv_heads

        self.wq = nn.Linear(dim, dim, bias=False)
        self.wk = nn.Linear(dim, n_kv_heads * self.head_dim, bias=False)
        self.wv = nn.Linear(dim, n_kv_heads * self.head_dim, bias=False)
        self.wo = nn.Linear(dim, dim, bias=False)

    def forward(self, x):
        batch, seq_len, _ = x.shape

        q = self.wq(x).view(batch, seq_len, self.n_heads, self.head_dim)
        k = self.wk(x).view(batch, seq_len, self.n_kv_heads, self.head_dim)
        v = self.wv(x).view(batch, seq_len, self.n_kv_heads, self.head_dim)

        # GQA: repeat K and V
        if self.n_rep > 1:
            k = k.repeat_interleave(self.n_rep, dim=2)
            v = v.repeat_interleave(self.n_rep, dim=2)

        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-2, -1)) / (self.head_dim ** 0.5)
        mask = torch.triu(torch.ones(seq_len, seq_len, device=x.device), diagonal=1).bool()
        scores = scores.masked_fill(mask, float('-inf'))

        attn = F.softmax(scores, dim=-1)
        out = torch.matmul(attn, v)
        out = out.transpose(1, 2).contiguous().view(batch, seq_len, self.dim)
        return self.wo(out)


class FeedForward(nn.Module):
    def __init__(self, dim, hidden_dim):
        super().__init__()
        self.w1 = nn.Linear(dim, hidden_dim, bias=False)
        self.w2 = nn.Linear(hidden_dim, dim, bias=False)
        self.w3 = nn.Linear(dim, hidden_dim, bias=False)

    def forward(self, x):
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


class TransformerBlock(nn.Module):
    def __init__(self, dim, n_heads, n_kv_heads, hidden_dim):
        super().__init__()
        self.attention = Attention(dim, n_heads, n_kv_heads)
        self.feed_forward = FeedForward(dim, hidden_dim)
        self.attention_norm = RMSNorm(dim)
        self.ffn_norm = RMSNorm(dim)

    def forward(self, x):
        x = x + self.attention(self.attention_norm(x))
        x = x + self.feed_forward(self.ffn_norm(x))
        return x


class Chita32(nn.Module):
    def __init__(self, vocab_size=512, dim=64, n_layers=5, n_heads=8, n_kv_heads=4, hidden_dim=172, max_seq_len=512):
        super().__init__()
        self.vocab_size = vocab_size
        self.dim = dim

        self.tok_embeddings = nn.Embedding(vocab_size, dim)
        self.layers = nn.ModuleList([
            TransformerBlock(dim, n_heads, n_kv_heads, hidden_dim)
            for _ in range(n_layers)
        ])
        self.norm = RMSNorm(dim)
        self.output = nn.Linear(dim, vocab_size, bias=False)

        # Tie weights
        self.output.weight = self.tok_embeddings.weight

        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, tokens):
        x = self.tok_embeddings(tokens)
        for layer in self.layers:
            x = layer(x)
        x = self.norm(x)
        return self.output(x)


def save_checkpoint(model, filepath, config):
    """Save in llama2.c format"""
    print(f"Saving checkpoint to {filepath}")

    with open(filepath, 'wb') as f:
        # Write config header
        f.write(struct.pack('i', config['dim']))
        f.write(struct.pack('i', config['hidden_dim']))
        f.write(struct.pack('i', config['n_layers']))
        f.write(struct.pack('i', config['n_heads']))
        f.write(struct.pack('i', config['n_kv_heads']))
        f.write(struct.pack('i', config['vocab_size']))
        f.write(struct.pack('i', config['seq_len']))

        # Collect weights in llama2.c order
        weights = []

        # Token embeddings
        weights.append(model.tok_embeddings.weight.data.cpu().numpy())

        # Layers
        for layer in model.layers:
            weights.append(layer.attention_norm.weight.data.cpu().numpy())

        for layer in model.layers:
            weights.append(layer.attention.wq.weight.data.cpu().numpy())

        for layer in model.layers:
            weights.append(layer.attention.wk.weight.data.cpu().numpy())

        for layer in model.layers:
            weights.append(layer.attention.wv.weight.data.cpu().numpy())

        for layer in model.layers:
            weights.append(layer.attention.wo.weight.data.cpu().numpy())

        for layer in model.layers:
            weights.append(layer.ffn_norm.weight.data.cpu().numpy())

        for layer in model.layers:
            weights.append(layer.feed_forward.w1.weight.data.cpu().numpy())

        for layer in model.layers:
            weights.append(layer.feed_forward.w2.weight.data.cpu().numpy())

        for layer in model.layers:
            weights.append(layer.feed_forward.w3.weight.data.cpu().numpy())

        # Final norm
        weights.append(model.norm.weight.data.cpu().numpy())

        # RoPE freqs (zeros placeholder)
        head_size = config['dim'] // config['n_heads']
        rope_size = config['seq_len'] * head_size // 2
        weights.append(np.zeros(rope_size, dtype=np.float32))
        weights.append(np.zeros(rope_size, dtype=np.float32))

        # Write all weights
        all_weights = np.concatenate([w.flatten() for w in weights])
        f.write(all_weights.astype(np.float32).tobytes())

    print(f"Saved {len(all_weights):,} weights ({len(all_weights)*4/1024/1024:.2f} MB)")


def train(args):
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")

    # Config
    config = {
        'vocab_size': 512,
        'dim': 64,
        'hidden_dim': 172,
        'n_layers': 5,
        'n_heads': 8,
        'n_kv_heads': 4,
        'max_seq_len': 128,
        'seq_len': 128  # For checkpoint saving
    }

    # Model
    model = Chita32(
        vocab_size=config['vocab_size'],
        dim=config['dim'],
        hidden_dim=config['hidden_dim'],
        n_layers=config['n_layers'],
        n_heads=config['n_heads'],
        n_kv_heads=config['n_kv_heads'],
        max_seq_len=config['max_seq_len']
    ).to(device)
    num_params = sum(p.numel() for p in model.parameters())
    print(f"Model: {num_params:,} parameters")

    # Data
    train_dataset = TinyStoriesDataset('train', config['seq_len'], args.max_train_samples)
    val_dataset = TinyStoriesDataset('validation', config['seq_len'], args.max_val_samples)

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=4)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=4)

    # Optimizer
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    # Scheduler
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs)

    # Training loop
    best_val_loss = float('inf')

    for epoch in range(args.epochs):
        # Train
        model.train()
        train_loss = 0
        train_tokens = 0

        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{args.epochs}")
        for inputs, targets in pbar:
            inputs, targets = inputs.to(device), targets.to(device)

            optimizer.zero_grad()
            logits = model(inputs)
            loss = F.cross_entropy(logits.view(-1, config['vocab_size']), targets.view(-1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            train_loss += loss.item() * targets.numel()
            train_tokens += targets.numel()

            pbar.set_postfix({'loss': f"{loss.item():.4f}"})

        train_loss /= train_tokens
        train_ppl = np.exp(train_loss)

        # Validation
        model.eval()
        val_loss = 0
        val_tokens = 0

        with torch.no_grad():
            for inputs, targets in val_loader:
                inputs, targets = inputs.to(device), targets.to(device)
                logits = model(inputs)
                loss = F.cross_entropy(logits.view(-1, config['vocab_size']), targets.view(-1))
                val_loss += loss.item() * targets.numel()
                val_tokens += targets.numel()

        val_loss /= val_tokens
        val_ppl = np.exp(val_loss)

        scheduler.step()

        print(f"Epoch {epoch+1}/{args.epochs}")
        print(f"  Train: loss={train_loss:.4f}, ppl={train_ppl:.2f}")
        print(f"  Val:   loss={val_loss:.4f}, ppl={val_ppl:.2f}")

        # Save best model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            save_checkpoint(model, args.output, config)
            print(f"  ✓ Saved best model (val_ppl={val_ppl:.2f})")

    print(f"\nTraining complete! Best val perplexity: {np.exp(best_val_loss):.2f}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', default='models/chita32_trained.bin')
    parser.add_argument('--epochs', type=int, default=10)
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--lr', type=float, default=3e-4)
    parser.add_argument('--weight-decay', type=float, default=0.01)
    parser.add_argument('--max-train-samples', type=int, default=100000)
    parser.add_argument('--max-val-samples', type=int, default=5000)
    args = parser.parse_args()

    print("="*60)
    print("CHITA-32 TRAINING")
    print("="*60)

    train(args)


if __name__ == '__main__':
    main()
