#!/usr/bin/env python3
"""
Convert llama2.c checkpoint to Chita-32 format with 2-bit ternary quantization
"""

import struct
import numpy as np
import sys
import os

def read_llama2c_checkpoint(filepath):
    """Read llama2.c .bin checkpoint format"""
    print(f"Reading checkpoint: {filepath}")

    with open(filepath, 'rb') as f:
        # Read config
        config = {}
        config['dim'] = struct.unpack('i', f.read(4))[0]
        config['hidden_dim'] = struct.unpack('i', f.read(4))[0]
        config['n_layers'] = struct.unpack('i', f.read(4))[0]
        config['n_heads'] = struct.unpack('i', f.read(4))[0]
        config['n_kv_heads'] = struct.unpack('i', f.read(4))[0]
        config['vocab_size'] = struct.unpack('i', f.read(4))[0]
        config['seq_len'] = struct.unpack('i', f.read(4))[0]

        print(f"\nModel config:")
        print(f"  dim: {config['dim']}")
        print(f"  hidden_dim: {config['hidden_dim']}")
        print(f"  n_layers: {config['n_layers']}")
        print(f"  n_heads: {config['n_heads']}")
        print(f"  vocab_size: {config['vocab_size']}")
        print(f"  seq_len: {config['seq_len']}")

        # Calculate total params
        head_size = config['dim'] // config['n_heads']

        # Read all weights as flat array
        print("\nReading weights...")
        remaining = f.read()
        weights_flat = np.frombuffer(remaining, dtype=np.float32)

        print(f"  Total weight values: {len(weights_flat)}")
        print(f"  Total size: {len(weights_flat) * 4 / 1024:.2f} KB")

    return config, weights_flat

def quantize_to_ternary(weights, threshold=0.33):
    """
    Quantize FP32 weights to ternary {-1, 0, +1}

    Returns:
        ternary: int8 array with values {-1, 0, 1}
        scale: float scaling factor
    """
    # Normalize
    scale = np.max(np.abs(weights))
    if scale == 0:
        scale = 1.0

    normalized = weights / scale

    # Quantize
    ternary = np.zeros_like(weights, dtype=np.int8)
    ternary[normalized <= -threshold] = -1
    ternary[normalized >= threshold] = 1
    # rest are 0

    # Stats
    num_neg = np.sum(ternary == -1)
    num_zero = np.sum(ternary == 0)
    num_pos = np.sum(ternary == 1)
    total = len(ternary)

    sparsity = 100.0 * num_zero / total

    return ternary, scale, {
        'num_neg': num_neg,
        'num_zero': num_zero,
        'num_pos': num_pos,
        'sparsity': sparsity,
        'mse': np.mean((weights - ternary * scale) ** 2)
    }

def pack_ternary_2bit(ternary_values):
    """
    Pack ternary values into 2-bit encoding (4 values per byte)

    Encoding:
      -1 → 00
       0 → 01
      +1 → 10
    """
    # Convert to 2-bit values
    two_bit = np.zeros(len(ternary_values), dtype=np.uint8)
    two_bit[ternary_values == -1] = 0b00
    two_bit[ternary_values == 0] = 0b01
    two_bit[ternary_values == 1] = 0b10

    # Pack 4 values per byte
    num_bytes = (len(two_bit) + 3) // 4
    packed = np.zeros(num_bytes, dtype=np.uint8)

    for i in range(len(two_bit)):
        byte_idx = i // 4
        bit_pos = (i % 4) * 2
        packed[byte_idx] |= (two_bit[i] << bit_pos)

    return packed

def convert_checkpoint(input_path, output_path):
    """Convert llama2.c checkpoint to Chita-32 format"""

    # Read original checkpoint
    config, weights_flat = read_llama2c_checkpoint(input_path)

    print("\n" + "="*60)
    print("Quantizing to 2-bit ternary...")
    print("="*60)

    # Quantize all weights
    ternary, scale, stats = quantize_to_ternary(weights_flat)

    print(f"\nQuantization statistics:")
    print(f"  -1: {stats['num_neg']:,} ({100*stats['num_neg']/len(weights_flat):.1f}%)")
    print(f"   0: {stats['num_zero']:,} ({stats['sparsity']:.1f}% sparsity)")
    print(f"  +1: {stats['num_pos']:,} ({100*stats['num_pos']/len(weights_flat):.1f}%)")
    print(f"  MSE: {stats['mse']:.6f}")
    print(f"  Scale: {scale:.6f}")

    # Pack to 2-bit
    print("\nPacking to 2-bit format...")
    packed = pack_ternary_2bit(ternary)

    original_size = len(weights_flat) * 4  # FP32
    quantized_size = len(packed)
    compression = original_size / quantized_size

    print(f"  Original size: {original_size:,} bytes ({original_size/1024:.2f} KB)")
    print(f"  Quantized size: {quantized_size:,} bytes ({quantized_size/1024:.2f} KB)")
    print(f"  Compression: {compression:.1f}x")

    # Save checkpoint
    print(f"\nSaving to: {output_path}")

    with open(output_path, 'wb') as f:
        # Write header
        f.write(b'CHITA32\x00')  # Magic number
        f.write(struct.pack('i', config['dim']))
        f.write(struct.pack('i', config['hidden_dim']))
        f.write(struct.pack('i', config['n_layers']))
        f.write(struct.pack('i', config['n_heads']))
        f.write(struct.pack('i', config['vocab_size']))
        f.write(struct.pack('i', config['seq_len']))
        f.write(struct.pack('f', scale))
        f.write(struct.pack('i', len(weights_flat)))  # num_weights

        # Write packed weights
        f.write(packed.tobytes())

    print(f"✅ Conversion complete!")
    print(f"\n Model ready for Chita-32 inference")
    print(f"   File: {output_path}")
    print(f"   Size: {os.path.getsize(output_path)/1024:.2f} KB")

if __name__ == '__main__':
    if len(sys.argv) < 2:
        print("Usage: python convert_to_chita32.py <input.bin> [output.bin]")
        print("\nExample:")
        print("  python convert_to_chita32.py models/stories260K.bin models/chita32_260k.bin")
        sys.exit(1)

    input_path = sys.argv[1]
    output_path = sys.argv[2] if len(sys.argv) > 2 else input_path.replace('.bin', '_chita32.bin')

    if not os.path.exists(input_path):
        print(f"Error: Input file not found: {input_path}")
        sys.exit(1)

    convert_checkpoint(input_path, output_path)
