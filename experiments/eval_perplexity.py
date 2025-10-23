#!/usr/bin/env python3
"""
Evaluate Perplexity on Standard Datasets
=========================================
Compare Chita-32 vs TinyStories baselines
"""

import torch
import numpy as np
from pathlib import Path
from tqdm import tqdm
import json
import argparse
import sys

sys.path.insert(0, str(Path(__file__).parent.parent / 'scripts'))

try:
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from datasets import load_dataset
except ImportError:
    print("ERROR: Install transformers and datasets:")
    print("pip install transformers datasets")
    exit(1)


def load_chita32(model_path):
    """Load Chita-32 model from checkpoint."""
    import struct

    print(f"Loading Chita-32 from {model_path}")

    # Read binary checkpoint
    with open(model_path, 'rb') as f:
        # Read header (7 integers)
        header = struct.unpack('7i', f.read(7 * 4))
        dim, hidden_dim, n_layers, n_heads, n_kv_heads, vocab_size, seq_len = header

        print(f"Model config: dim={dim}, layers={n_layers}, heads={n_heads}, vocab={vocab_size}")

        # Read weights (skip for now - would need full model implementation)
        # For perplexity evaluation, we need the actual model architecture

    # Build model architecture
    from train_qat import QuantizedTransformer

    model = QuantizedTransformer(
        vocab_size=vocab_size,
        dim=dim,
        n_layers=n_layers,
        n_heads=n_heads,
        hidden_dim=hidden_dim,
        max_seq_len=seq_len,
        percentile=15
    )

    # Simple byte-level tokenizer (matching training)
    class ByteTokenizer:
        def __init__(self, vocab_size=512):
            self.vocab_size = vocab_size
            self.pad_token = 0
            self.eos_token = 1

        def __call__(self, text, return_tensors='pt', truncation=True, max_length=512):
            tokens = [min(ord(c), self.vocab_size-1) for c in text]
            if truncation and len(tokens) > max_length:
                tokens = tokens[:max_length]

            if return_tensors == 'pt':
                import torch
                return {'input_ids': torch.tensor([tokens], dtype=torch.long)}
            return {'input_ids': tokens}

    tokenizer = ByteTokenizer(vocab_size)

    return model, tokenizer


def load_tinystories(model_name="roneneldan/TinyStories-1M"):
    """Load TinyStories baseline from HuggingFace."""
    print(f"Loading {model_name}...")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name)

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    return model, tokenizer


def compute_perplexity(model, tokenizer, dataset, max_samples=1000, device='cuda'):
    """Compute perplexity on dataset."""
    model.eval()
    model.to(device)

    total_loss = 0.0
    total_tokens = 0

    with torch.no_grad():
        for i, example in enumerate(tqdm(dataset, desc="Computing perplexity", total=max_samples)):
            if i >= max_samples:
                break

            text = example['text']

            # Skip empty texts (common in WikiText-2)
            if not text or len(text.strip()) == 0:
                continue

            # Tokenize
            inputs = tokenizer(text, return_tensors='pt', truncation=True, max_length=512)
            input_ids = inputs['input_ids'].to(device)

            # Skip if no tokens after tokenization
            if input_ids.size(1) == 0:
                continue

            # Forward pass
            outputs = model(input_ids, labels=input_ids)
            loss = outputs.loss

            # Accumulate
            total_loss += loss.item() * input_ids.size(1)
            total_tokens += input_ids.size(1)

    # Compute perplexity
    avg_loss = total_loss / total_tokens
    perplexity = np.exp(avg_loss)

    return perplexity, avg_loss


def evaluate_all_models(output_file='results/perplexity.json'):
    """Evaluate all models and save results."""

    results = {}

    # Load datasets
    print("\nLoading TinyStories test set...")
    tinystories_test = load_dataset("roneneldan/TinyStories", split="validation")

    print("\nLoading WikiText-2 test set...")
    wikitext_test = load_dataset("wikitext", "wikitext-2-raw-v1", split="test")

    # Models to evaluate (skip Chita-32 for now - needs full model loading)
    models_to_eval = [
        ("TinyStories-1M", "roneneldan/TinyStories-1M"),
        ("TinyStories-3M", "roneneldan/TinyStories-3M"),
        # ("Chita-32", "models/stories260K.bin"),  # TODO: Implement full model loading
    ]

    # Device
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"\nUsing device: {device}")

    # Evaluate each model
    for model_name, model_path in models_to_eval:
        print(f"\n{'='*60}")
        print(f"Evaluating: {model_name}")
        print(f"{'='*60}")

        # Load model
        if "TinyStories" in model_name:
            model, tokenizer = load_tinystories(model_path)
        else:
            model, tokenizer = load_chita32(model_path)

        if model is None:
            print(f"Skipping {model_name} (not available)")
            continue

        # Count parameters
        num_params = sum(p.numel() for p in model.parameters())
        print(f"Parameters: {num_params:,}")

        # Evaluate on TinyStories
        print("\nEvaluating on TinyStories test set...")
        ts_ppl, ts_loss = compute_perplexity(model, tokenizer, tinystories_test, max_samples=1000, device=device)

        # Evaluate on WikiText-2
        print("\nEvaluating on WikiText-2 test set...")
        wt_ppl, wt_loss = compute_perplexity(model, tokenizer, wikitext_test, max_samples=500, device=device)

        # Store results
        results[model_name] = {
            'parameters': num_params,
            'tinystories': {
                'perplexity': float(ts_ppl),
                'loss': float(ts_loss)
            },
            'wikitext2': {
                'perplexity': float(wt_ppl),
                'loss': float(wt_loss)
            }
        }

        print(f"\nResults for {model_name}:")
        print(f"  TinyStories perplexity: {ts_ppl:.2f}")
        print(f"  WikiText-2 perplexity:  {wt_ppl:.2f}")

        # Clean up
        del model
        torch.cuda.empty_cache()

    # Save results
    Path(output_file).parent.mkdir(parents=True, exist_ok=True)
    with open(output_file, 'w') as f:
        json.dump(results, f, indent=2)

    print(f"\n✓ Results saved to: {output_file}")

    # Print comparison table
    print(f"\n{'='*60}")
    print("PERPLEXITY COMPARISON")
    print(f"{'='*60}")
    print(f"{'Model':<20} {'Params':<12} {'TinyStories':<15} {'WikiText-2':<15}")
    print(f"{'-'*60}")

    for model_name, data in results.items():
        params_str = f"{data['parameters']/1e6:.1f}M" if data['parameters'] > 1e6 else f"{data['parameters']/1e3:.0f}K"
        ts_ppl = data['tinystories']['perplexity']
        wt_ppl = data['wikitext2']['perplexity']
        print(f"{model_name:<20} {params_str:<12} {ts_ppl:<15.2f} {wt_ppl:<15.2f}")

    return results


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Evaluate perplexity on standard datasets')
    parser.add_argument('--output', type=str, default='results/perplexity.json',
                       help='Output file for results')
    parser.add_argument('--max-samples', type=int, default=1000,
                       help='Maximum samples to evaluate')

    args = parser.parse_args()

    results = evaluate_all_models(output_file=args.output)

    print("\n✅ Evaluation complete!")
