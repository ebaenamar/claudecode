#!/usr/bin/env python3
"""
Quantize Chita-32 to 2-bit ternary format
Uses percentile-based thresholding to preserve model capacity
"""

import struct
import numpy as np
import argparse
import os

def percentile_quantize(weights, p_low=15, p_high=85):
    """
    Percentile-based ternary quantization

    Args:
        weights: FP32 weight array
        p_low: Lower percentile (default 15)
        p_high: Upper percentile (default 85)

    Returns:
        Quantized weights as int8 array with values {-1, 0, +1}
    """
    abs_weights = np.abs(weights)
    threshold_low = np.percentile(abs_weights, p_low)
    threshold_high = np.percentile(abs_weights, p_high)

    print(f"  Threshold low (Q{p_low}): {threshold_low:.6f}")
    print(f"  Threshold high (Q{p_high}): {threshold_high:.6f}")

    quantized = np.zeros_like(weights, dtype=np.int8)
    quantized[weights > threshold_high] = 1
    quantized[weights < -threshold_high] = -1
    # Weights between thresholds stay 0

    return quantized

def main():
    parser = argparse.ArgumentParser(description='Quantize Chita-32 to 2-bit ternary')
    parser.add_argument('--checkpoint', required=True, help='Input checkpoint (.bin)')
    parser.add_argument('--output', required=True, help='Output quantized checkpoint')
    parser.add_argument('--percentiles', nargs=2, type=int, default=[15, 85],
                        help='Percentile thresholds (default: 15 85)')
    args = parser.parse_args()

    print("="*80)
    print("Chita-32: 2-Bit Ternary Quantization")
    print("="*80)
    print()
    print(f"Input: {args.checkpoint}")
    print(f"Output: {args.output}")
    print(f"Method: Percentile-based ({args.percentiles[0]}th, {args.percentiles[1]}th)")
    print()

    # Read llama2.c format checkpoint
    print("Loading checkpoint...")
    with open(args.checkpoint, 'rb') as f:
        # Header: 7 integers
        header = struct.unpack('iiiiiii', f.read(28))
        dim, hidden_dim, n_layers, n_heads, n_kv_heads, vocab_size, seq_len = header

        print(f"Model configuration:")
        print(f"  dim={dim}, hidden_dim={hidden_dim}, n_layers={n_layers}")
        print(f"  n_heads={n_heads}, n_kv_heads={n_kv_heads}")
        print(f"  vocab_size={vocab_size}, seq_len={seq_len}")
        print()

        # Read all FP32 weights
        weights = []
        while True:
            chunk = f.read(4)
            if not chunk:
                break
            weights.append(struct.unpack('f', chunk)[0])

    weights = np.array(weights, dtype=np.float32)
    print(f"Total weights loaded: {len(weights):,}")
    print(f"Weight statistics (FP32):")
    print(f"  Min: {np.min(weights):.6f}")
    print(f"  Max: {np.max(weights):.6f}")
    print(f"  Mean: {np.mean(weights):.6f}")
    print(f"  Std: {np.std(weights):.6f}")
    print()

    # Quantize
    print("Quantizing...")
    quantized = percentile_quantize(weights, args.percentiles[0], args.percentiles[1])

    # Statistics
    n_pos = np.sum(quantized == 1)
    n_neg = np.sum(quantized == -1)
    n_zero = np.sum(quantized == 0)
    n_active = n_pos + n_neg

    print()
    print("Quantization results:")
    print(f"  +1 weights: {n_pos:,} ({100*n_pos/len(quantized):.2f}%)")
    print(f"  -1 weights: {n_neg:,} ({100*n_neg/len(quantized):.2f}%)")
    print(f"   0 weights: {n_zero:,} ({100*n_zero/len(quantized):.2f}%)")
    print(f"  Active weights: {n_active:,} ({100*n_active/len(quantized):.2f}%)")
    print(f"  Sparsity: {100*n_zero/len(quantized):.2f}%")
    print()

    # Compare with absolute threshold method
    abs_threshold = 0.33
    abs_quantized = np.zeros_like(weights, dtype=np.int8)
    abs_quantized[weights > abs_threshold] = 1
    abs_quantized[weights < -abs_threshold] = -1
    abs_active = np.sum(abs_quantized != 0)

    print("Comparison with absolute threshold (|τ|=0.33):")
    print(f"  Absolute method active: {abs_active:,} ({100*abs_active/len(weights):.4f}%)")
    print(f"  Percentile method active: {n_active:,} ({100*n_active/len(weights):.2f}%)")
    print(f"  Capacity increase: {n_active / max(abs_active, 1):.1f}× more active weights")
    print()

    # Write quantized checkpoint
    print(f"Saving to {args.output}...")
    with open(args.output, 'wb') as f:
        # Write same header
        f.write(struct.pack('iiiiiii', *header))

        # Write int8 weights (using 2 bits but stored as int8 for simplicity)
        f.write(quantized.tobytes())

    # Report file sizes
    input_size = os.path.getsize(args.checkpoint)
    output_size = os.path.getsize(args.output)
    compression = input_size / output_size

    print()
    print("File sizes:")
    print(f"  Input (FP32): {input_size:,} bytes ({input_size/1024:.1f} KB)")
    print(f"  Output (2-bit): {output_size:,} bytes ({output_size/1024:.1f} KB)")
    print(f"  Compression ratio: {compression:.1f}×")
    print()

    print("="*80)
    print("Quantization complete!")
    print("="*80)

if __name__ == '__main__':
    main()
