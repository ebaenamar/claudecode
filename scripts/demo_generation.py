#!/usr/bin/env python3
"""
Demo script showing Chita-32 text generation with real examples
Demonstrates what the transformer actually does step-by-step
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import struct
import sys

# ============================================================================
# Chita-32 Model Implementation
# ============================================================================

class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        rms = torch.sqrt(torch.mean(x ** 2, dim=-1, keepdim=True) + self.eps)
        return (x / rms) * self.weight

class Attention(nn.Module):
    def __init__(self, dim, n_heads, n_kv_heads):
        super().__init__()
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.head_dim = dim // n_heads

        self.wq = nn.Linear(dim, n_heads * self.head_dim, bias=False)
        self.wk = nn.Linear(dim, n_kv_heads * self.head_dim, bias=False)
        self.wv = nn.Linear(dim, n_kv_heads * self.head_dim, bias=False)
        self.wo = nn.Linear(n_heads * self.head_dim, dim, bias=False)

    def forward(self, x):
        bsz, seqlen, _ = x.shape

        xq = self.wq(x).view(bsz, seqlen, self.n_heads, self.head_dim)
        xk = self.wk(x).view(bsz, seqlen, self.n_kv_heads, self.head_dim)
        xv = self.wv(x).view(bsz, seqlen, self.n_kv_heads, self.head_dim)

        # Repeat k/v heads to match q heads (GQA)
        n_rep = self.n_heads // self.n_kv_heads
        if n_rep > 1:
            xk = xk.repeat_interleave(n_rep, dim=2)
            xv = xv.repeat_interleave(n_rep, dim=2)

        xq = xq.transpose(1, 2)  # (bsz, n_heads, seqlen, head_dim)
        xk = xk.transpose(1, 2)
        xv = xv.transpose(1, 2)

        # Attention scores
        scores = torch.matmul(xq, xk.transpose(2, 3)) / (self.head_dim ** 0.5)

        # Causal mask
        mask = torch.triu(torch.ones(seqlen, seqlen), diagonal=1).bool().to(x.device)
        scores = scores.masked_fill(mask, float('-inf'))

        attn = F.softmax(scores, dim=-1)
        output = torch.matmul(attn, xv)

        output = output.transpose(1, 2).contiguous().view(bsz, seqlen, -1)
        return self.wo(output)

class FeedForward(nn.Module):
    def __init__(self, dim, hidden_dim):
        super().__init__()
        self.w1 = nn.Linear(dim, hidden_dim, bias=False)  # gate
        self.w2 = nn.Linear(hidden_dim, dim, bias=False)  # down
        self.w3 = nn.Linear(dim, hidden_dim, bias=False)  # up

    def forward(self, x):
        # SwiGLU: silu(gate) * up, then down
        return self.w2(F.silu(self.w1(x)) * self.w3(x))

class TransformerBlock(nn.Module):
    def __init__(self, dim, n_heads, n_kv_heads, hidden_dim):
        super().__init__()
        self.attention = Attention(dim, n_heads, n_kv_heads)
        self.feed_forward = FeedForward(dim, hidden_dim)
        self.attention_norm = RMSNorm(dim)
        self.ffn_norm = RMSNorm(dim)

    def forward(self, x):
        # Pre-norm architecture
        h = x + self.attention(self.attention_norm(x))
        out = h + self.feed_forward(self.ffn_norm(h))
        return out

class Chita32(nn.Module):
    def __init__(self, vocab_size=512, dim=48, n_layers=5, n_heads=8,
                 n_kv_heads=4, hidden_dim=172, max_seq_len=512):
        super().__init__()
        self.dim = dim
        self.vocab_size = vocab_size

        self.tok_embeddings = nn.Embedding(vocab_size, dim)
        self.layers = nn.ModuleList([
            TransformerBlock(dim, n_heads, n_kv_heads, hidden_dim)
            for _ in range(n_layers)
        ])
        self.norm = RMSNorm(dim)
        self.output = nn.Linear(dim, vocab_size, bias=False)

        # Weight tying
        self.output.weight = self.tok_embeddings.weight

    def forward(self, tokens):
        h = self.tok_embeddings(tokens)

        for layer in self.layers:
            h = layer(h)

        h = self.norm(h)
        logits = self.output(h)
        return logits

# ============================================================================
# Text Generation Functions
# ============================================================================

def load_checkpoint(checkpoint_path):
    """Load trained checkpoint from llama2.c format"""

    with open(checkpoint_path, 'rb') as f:
        # Read header (7 integers) to get actual config
        header = struct.unpack('iiiiiii', f.read(7 * 4))
        dim, hidden_dim, n_layers, n_heads, n_kv_heads, vocab_size, seq_len = header

        print(f"Loaded checkpoint: dim={dim}, layers={n_layers}, heads={n_heads}, vocab={vocab_size}")

        # Create model with actual checkpoint config
        config = {
            'vocab_size': vocab_size,
            'dim': dim,
            'n_layers': n_layers,
            'n_heads': n_heads,
            'n_kv_heads': n_kv_heads,
            'hidden_dim': hidden_dim,
            'max_seq_len': seq_len,
        }

        model = Chita32(**config)

        # Read all weights
        weights = []
        while True:
            chunk = f.read(4)
            if not chunk:
                break
            weights.append(struct.unpack('f', chunk)[0])

        print(f"Total weights loaded: {len(weights)}")

        # Load weights into model
        state_dict = {}
        idx = 0

        for name, param in model.named_parameters():
            size = param.numel()
            if idx + size <= len(weights):
                state_dict[name] = torch.tensor(weights[idx:idx+size]).view(param.shape)
                idx += size
            else:
                print(f"Warning: Not enough weights for {name} (need {size}, have {len(weights)-idx})")

        model.load_state_dict(state_dict, strict=False)

    return model

def encode_text(text, vocab_size=512):
    """Byte-level encoding (UTF-8)"""
    return [min(b, vocab_size-1) for b in text.encode('utf-8')]

def decode_tokens(tokens, vocab_size=512):
    """Byte-level decoding"""
    try:
        return bytes([min(t, 255) for t in tokens]).decode('utf-8', errors='ignore')
    except:
        return ''.join(chr(min(t, 255)) for t in tokens)

def generate_text(model, prompt, max_tokens=100, temperature=0.8, top_k=40):
    """Generate text with detailed step-by-step output"""
    model.eval()

    # Encode prompt
    tokens = encode_text(prompt)
    print(f"\n{'='*80}")
    print(f"PROMPT: '{prompt}'")
    print(f"Encoded tokens: {tokens[:20]}{'...' if len(tokens) > 20 else ''}")
    print(f"{'='*80}\n")

    generated_tokens = tokens.copy()

    with torch.no_grad():
        for step in range(max_tokens):
            # Prepare input
            input_tokens = torch.tensor([generated_tokens], dtype=torch.long)

            # Forward pass
            logits = model(input_tokens)

            # Get logits for last token
            next_token_logits = logits[0, -1, :] / temperature

            # Top-k sampling
            if top_k > 0:
                top_k_logits, top_k_indices = torch.topk(next_token_logits, top_k)
                next_token_logits = torch.full_like(next_token_logits, float('-inf'))
                next_token_logits.scatter_(0, top_k_indices, top_k_logits)

            # Sample
            probs = F.softmax(next_token_logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1).item()

            # Show top predictions
            if step < 5 or step % 10 == 0:  # Show first 5 steps and every 10th
                top_probs, top_indices = torch.topk(probs, 5)
                print(f"Step {step+1:3d} | Generated: '{decode_tokens([next_token])}' (token {next_token})")
                print(f"         | Top-5 predictions:")
                for prob, idx in zip(top_probs, top_indices):
                    char = decode_tokens([idx.item()])
                    print(f"         |   '{char}' (token {idx.item()}) - {prob.item():.3f}")
                print()

            generated_tokens.append(next_token)

            # Stop at end of sentence
            current_text = decode_tokens(generated_tokens)
            if current_text.endswith(('.', '!', '?')) and len(current_text) > len(prompt) + 20:
                break

    generated_text = decode_tokens(generated_tokens)
    return generated_text

# ============================================================================
# Main Demo
# ============================================================================

def main():
    print("="*80)
    print("Chita-32 Text Generation Demo")
    print("="*80)
    print()

    checkpoint_path = "models/chita32_trained.bin"
    print(f"Loading checkpoint: {checkpoint_path}")

    try:
        model = load_checkpoint(checkpoint_path)
        print(f"Model loaded successfully!")
        print(f"Total parameters: {sum(p.numel() for p in model.parameters()):,}")
        print()
    except Exception as e:
        print(f"Error loading model: {e}")
        return

    # Test prompts (TinyStories style)
    prompts = [
        "Once upon a time",
        "One day, a little girl",
        "The cat and the dog",
        "There was a big tree",
    ]

    print("\n" + "="*80)
    print("GENERATION EXAMPLES")
    print("="*80)

    for i, prompt in enumerate(prompts, 1):
        print(f"\n{'#'*80}")
        print(f"EXAMPLE {i}/{len(prompts)}")
        print(f"{'#'*80}")

        generated = generate_text(
            model,
            prompt,
            max_tokens=80,
            temperature=0.8,
            top_k=40
        )

        print(f"\n{'='*80}")
        print("FINAL OUTPUT:")
        print(f"{'='*80}")
        print(generated)
        print(f"{'='*80}\n")

        # Show statistics
        print(f"Statistics:")
        print(f"  - Prompt length: {len(prompt)} chars, {len(encode_text(prompt))} tokens")
        print(f"  - Generated length: {len(generated)} chars, {len(encode_text(generated))} tokens")
        print(f"  - Total: {len(generated)} characters")
        print()

if __name__ == "__main__":
    main()
