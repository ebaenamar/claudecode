#!/usr/bin/env python3
"""
Export quantized Chita-32 model to C header for ESP32
Generates model_weights.h with embedded weights array
"""

import struct
import argparse
import os

def main():
    parser = argparse.ArgumentParser(description='Export model to C header')
    parser.add_argument('--checkpoint', required=True, help='Quantized checkpoint (.bin)')
    parser.add_argument('--output', required=True, help='Output C header (.h)')
    parser.add_argument('--model-name', default='chita32', help='Model name prefix')
    parser.add_argument('--array-width', type=int, default=16,
                        help='Number of values per line')
    args = parser.parse_args()

    print("="*80)
    print("Export Chita-32 to C Header")
    print("="*80)
    print()
    print(f"Input: {args.checkpoint}")
    print(f"Output: {args.output}")
    print(f"Model name: {args.model_name}")
    print()

    # Read checkpoint
    print("Reading checkpoint...")
    with open(args.checkpoint, 'rb') as f:
        header = struct.unpack('iiiiiii', f.read(28))
        dim, hidden_dim, n_layers, n_heads, n_kv_heads, vocab_size, seq_len = header

        print(f"Model config:")
        print(f"  dim={dim}, hidden_dim={hidden_dim}, n_layers={n_layers}")
        print(f"  n_heads={n_heads}, n_kv_heads={n_kv_heads}")
        print(f"  vocab_size={vocab_size}, seq_len={seq_len}")

        weights = []
        while True:
            chunk = f.read(1)  # int8
            if not chunk:
                break
            weights.append(struct.unpack('b', chunk)[0])  # signed int8

    print(f"Total weights: {len(weights):,}")
    print()

    # Count weight distribution
    n_pos = sum(1 for w in weights if w == 1)
    n_neg = sum(1 for w in weights if w == -1)
    n_zero = sum(1 for w in weights if w == 0)

    print("Weight distribution:")
    print(f"  +1: {n_pos:,} ({100*n_pos/len(weights):.2f}%)")
    print(f"  -1: {n_neg:,} ({100*n_neg/len(weights):.2f}%)")
    print(f"   0: {n_zero:,} ({100*n_zero/len(weights):.2f}%)")
    print()

    # Generate C header
    print(f"Generating C header...")
    with open(args.output, 'w') as f:
        # Header guard
        guard = f"MODEL_WEIGHTS_{args.model_name.upper()}_H"

        f.write(f"// {args.model_name.upper()} weights\n\n")
        f.write(f"#ifndef {guard}\n")
        f.write(f"#define {guard}\n\n")
        f.write("#include <stdint.h>\n\n")
        f.write(f"#define MODEL_DIM {dim}\n")
        f.write(f"#define MODEL_N_WEIGHTS {len(weights)}\n\n")
        f.write(f"const int8_t model_weights[{len(weights)}] = {{\n")

        for i in range(0, len(weights), args.array_width):
            row = weights[i:i+args.array_width]
            row_str = ', '.join(f"{w:2d}" for w in row)
            f.write(f"    {row_str},\n")

        f.write("};\n\n")
        f.write(f"#endif // {guard}\n")

    print(f"Generated: {args.output}")
    print("Export complete!")

if __name__ == '__main__':
    main()
