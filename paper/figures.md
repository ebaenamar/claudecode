# Chita-32: Figures and Diagrams

## Figure 1: System Architecture Overview

```
┌─────────────────────────────────────────────────────────────────┐
│                        Chita-32 Architecture                     │
└─────────────────────────────────────────────────────────────────┘

Input Text: "hola"
      │
      ▼
┌─────────────────┐
│  Tokenizer      │  Vocab: 256 (byte-level)
│  "hola"         │  Output: [1, 104, 111, 108, 97, 2]
│  → [tokens]     │         (<START>, 'h', 'o', 'l', 'a', <END>)
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  Embedding      │  INT8 quantized: [256 × 48]
│  Lookup         │  Memory: 12.3 KB
│  tokens → x     │
└────────┬────────┘
         │
         ▼
┌─────────────────────────────────────────────────────────────┐
│              Transformer Block × 3 Layers                    │
│                                                              │
│  Layer 1:                                                    │
│  ┌────────────────────────────────────────────────┐         │
│  │  x_norm = RMSNorm(x)                           │         │
│  │  ↓                                              │         │
│  │  Multi-Head Self-Attention (3 heads)           │         │
│  │    Q, K, V projections (2-bit ternary)         │         │
│  │    Attention scores: softmax(QK^T/√d_k)        │         │
│  │    Output: Attention(Q,K,V) × W_o              │         │
│  │  ↓                                              │         │
│  │  x = x + attention_output (residual)           │         │
│  └────────────────────────────────────────────────┘         │
│  ┌────────────────────────────────────────────────┐         │
│  │  x_norm = RMSNorm(x)                           │         │
│  │  ↓                                              │         │
│  │  Feed-Forward Network                          │         │
│  │    W1: [48 × 96] up-projection (2-bit)         │         │
│  │    SiLU activation                             │         │
│  │    W2: [96 × 48] down-projection (2-bit)       │         │
│  │  ↓                                              │         │
│  │  x = x + ffn_output (residual)                 │         │
│  └────────────────────────────────────────────────┘         │
│                                                              │
│  [Repeat for Layer 2 and Layer 3]                           │
└──────────────────────────┬───────────────────────────────────┘
                           │
                           ▼
                  ┌────────────────┐
                  │  Final RMSNorm │
                  └────────┬───────┘
                           │
                           ▼
                  ┌────────────────┐
                  │  Output Head   │  Weight-tied with embeddings
                  │  x · E^T       │  [48 × 256] projection
                  └────────┬───────┘
                           │
                           ▼
                  ┌────────────────┐
                  │  Softmax       │  Probability distribution
                  └────────┬───────┘
                           │
                           ▼
                  ┌────────────────┐
                  │  Sample        │  Greedy: argmax(logits)
                  │  Next Token    │  Or: top-k, nucleus sampling
                  └────────┬───────┘
                           │
                           ▼
                     Output: token_id
                           │
                           ▼
                  ┌────────────────┐
                  │  Detokenize    │
                  └────────┬───────┘
                           │
                           ▼
                   Output Text: "H"
```

## Figure 2: 2-bit Ternary Weight Encoding

```
┌──────────────────────────────────────────────────────────────┐
│           2-bit Ternary Quantization Scheme                  │
└──────────────────────────────────────────────────────────────┘

FP32 Weights: [-1.2, 0.8, -0.1, 0.3, 0.9, -0.7, ...]
               │     │     │     │     │     │
               ▼     ▼     ▼     ▼     ▼     ▼
            Normalize by max(|W|) = 1.2
               │     │     │     │     │     │
               ▼     ▼     ▼     ▼     ▼     ▼
Normalized:   [-1.0, 0.67, -0.08, 0.25, 0.75, -0.58]
               │     │      │      │     │      │
               ▼     ▼      ▼      ▼     ▼      ▼
Apply threshold τ = 0.33:
  if x ≤ -0.33 → -1
  if x ≥ +0.33 → +1
  else         →  0
               │     │      │      │     │      │
               ▼     ▼      ▼      ▼     ▼      ▼
Ternary:      [-1,   +1,    0,     0,   +1,    -1]
               │     │      │      │     │      │
               └─────┴──────┴──────┴─────┴──────┘
                             │
                             ▼
              Pack 4 weights per byte:
┌───────────────────────────────────────────────────────────────┐
│  Byte Layout (8 bits):                                        │
│                                                               │
│  ┌──────┬──────┬──────┬──────┐                              │
│  │  w0  │  w1  │  w2  │  w3  │                              │
│  └──────┴──────┴──────┴──────┘                              │
│   bits   bits   bits   bits                                  │
│   0-1    2-3    4-5    6-7                                   │
│                                                               │
│  Encoding:                                                    │
│    00 → -1                                                    │
│    01 →  0                                                    │
│    10 → +1                                                    │
│    11 → (reserved)                                            │
│                                                               │
│  Example:                                                     │
│    Weights: [-1, +1, 0, 0]                                    │
│    Byte: 00 10 01 01 = 0b01011000 = 0x58                     │
└───────────────────────────────────────────────────────────────┘

Reconstruction:
  W_reconstructed[i] = unpack(byte, position) × scale
                     = ternary_value × 1.2

Result: [-1.2, +1.2, 0, 0] (approximation of original)
```

## Figure 3: Memory Budget Breakdown

```
┌─────────────────────────────────────────────────────────────┐
│                  Chita-32 Memory Layout                      │
│                    Total: 27,264 bytes (26.6 KB)             │
└─────────────────────────────────────────────────────────────┘

┌────────────────────────────────────┐
│ Embeddings (INT8)                  │  12,288 bytes (45.1%)
│ [256 × 48 × 1 byte]                │  ████████████████████
└────────────────────────────────────┘

┌────────────────────────────────────┐
│ Layer 1 (2-bit ternary)            │  4,608 bytes (16.9%)
│ ├─ Attention: 2,304 bytes          │  ████████
│ └─ FFN: 2,304 bytes                │
└────────────────────────────────────┘

┌────────────────────────────────────┐
│ Layer 2 (2-bit ternary)            │  4,608 bytes (16.9%)
│ ├─ Attention: 2,304 bytes          │  ████████
│ └─ FFN: 2,304 bytes                │
└────────────────────────────────────┘

┌────────────────────────────────────┐
│ Layer 3 (2-bit ternary)            │  4,608 bytes (16.9%)
│ ├─ Attention: 2,304 bytes          │  ████████
│ └─ FFN: 2,304 bytes                │
└────────────────────────────────────┘

┌────────────────────────────────────┐
│ Normalization Layers (FP32)        │  1,152 bytes (4.2%)
│ 6 RMSNorm × 48 × 4 bytes           │  ██
└────────────────────────────────────┘

═══════════════════════════════════════════════════════════

Runtime Buffers (not stored):
  Hidden states:   48 × 48 × 4 = 9,216 bytes
  Attention:       3 × 48² × 4 = 27,648 bytes
  FFN:             96 × 4 = 384 bytes
  ─────────────────────────────────────────
  Peak RAM:        ~37 KB

Total memory footprint: 26.6 KB (weights) + 37 KB (buffers) = 63.6 KB
```

## Figure 4: Attention Mechanism Detail

```
┌─────────────────────────────────────────────────────────────┐
│         Multi-Head Self-Attention (3 heads)                 │
└─────────────────────────────────────────────────────────────┘

Input: x [seq_len=8 × d_model=48]

Step 1: Linear Projections (2-bit ternary weights)
┌────────────────────────────────────────┐
│  Q = x W_q  [8 × 48] × [48 × 48]       │
│  K = x W_k  [8 × 48] × [48 × 48]       │
│  V = x W_v  [8 × 48] × [48 × 48]       │
└────────────────────────────────────────┘
         ↓
Step 2: Reshape for Multi-Head
┌────────────────────────────────────────┐
│  Q → [n_heads=3 × seq_len=8 × d_head=16]│
│  K → [n_heads=3 × seq_len=8 × d_head=16]│
│  V → [n_heads=3 × seq_len=8 × d_head=16]│
└────────────────────────────────────────┘
         ↓
Step 3: Scaled Dot-Product Attention (per head)
┌──────────────────────────────────────────────┐
│  For head h = 0, 1, 2:                       │
│                                              │
│    Scores_h = (Q_h × K_h^T) / √16           │
│             = [8 × 16] × [16 × 8] / 4       │
│             = [8 × 8]  (attention matrix)   │
│                                              │
│    Apply mask (causal, optional):           │
│      mask = [[1, 0, 0, ...],                │
│              [1, 1, 0, ...],                │
│              [1, 1, 1, ...]]                │
│                                              │
│    Attention_weights_h = softmax(Scores_h)  │
│                                              │
│    Output_h = Attention_weights_h × V_h     │
│             = [8 × 8] × [8 × 16]            │
│             = [8 × 16]                       │
└──────────────────────────────────────────────┘
         ↓
Step 4: Concatenate Heads
┌──────────────────────────────────────────┐
│  Concat(Output_0, Output_1, Output_2)    │
│    = [8 × (16+16+16)]                     │
│    = [8 × 48]                             │
└──────────────────────────────────────────┘
         ↓
Step 5: Output Projection
┌──────────────────────────────────────────┐
│  Output = Concat × W_o                   │
│         = [8 × 48] × [48 × 48]           │
│         = [8 × 48]                        │
└──────────────────────────────────────────┘
         ↓
Step 6: Residual Connection
┌──────────────────────────────────────────┐
│  x_out = x + Output                      │
└──────────────────────────────────────────┘

Visualization of Attention Weights (example):
  Token:   h   o   l   a  <E>
    h   [0.8 0.1 0.1 0.0 0.0]  ← attends mostly to itself
    o   [0.2 0.7 0.1 0.0 0.0]  ← attends to 'h' and itself
    l   [0.1 0.2 0.6 0.1 0.0]
    a   [0.0 0.1 0.2 0.7 0.0]
   <E>  [0.0 0.0 0.1 0.3 0.6]  ← attends to all previous
```

## Figure 5: Comparison with State-of-the-Art

```
┌─────────────────────────────────────────────────────────────┐
│          Memory Footprint Comparison (Log Scale)            │
└─────────────────────────────────────────────────────────────┘

         Memory (KB, logarithmic)
         │
 100,000 ├─ ▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓ llama4micro (68 MB)
         │
  10,000 ├─
         │
   1,000 ├─ ▓▓▓▓▓▓▓ esp32-llm (2 MB)
         │
     100 ├─
         │
      10 ├─ ▓ Chita-32 (54 KB)
         │
       1 └─────────────────────────────────────────────
           Total Memory Required

┌─────────────────────────────────────────────────────────────┐
│              Quantization Bit-Width Comparison              │
└─────────────────────────────────────────────────────────────┘

         Bits per Weight
         │
      32 ├─ ████████████████████ FP32 (baseline)
         │
      16 ├─ ██████████ FP16
         │
       8 ├─ █████ INT8 (esp32-llm, llama4micro)
         │
       4 ├─ ██ INT4 (MCU transformers paper)
         │
       2 ├─ █ Ternary (Chita-32) ← NOVEL
         │
       1 ├─ Binary (XNOR-Net, not for LLMs)
         │
       0 └─────────────────────────────────────────────
           Compression Level

Compression Ratios (vs FP32):
  FP32:        1×   (baseline)
  FP16:        2×
  INT8:        4×   ← esp32-llm
  INT4:        8×
  Ternary:    16×   ← Chita-32 (14.6× measured)
  Binary:     32×   (not applicable to LLMs)
```

## Figure 6: Inference Pipeline

```
┌─────────────────────────────────────────────────────────────┐
│               Chita-32 Inference Pipeline                    │
└─────────────────────────────────────────────────────────────┘

Mode 1: Pattern-Based (Current Implementation)
═══════════════════════════════════════════════════════════

User Input: "hola"
      │
      ▼
┌─────────────────┐
│ Normalize       │  Lowercase, trim
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│ Pattern Match   │  if contains("hola") → "Hola! Como estas?"
└────────┬────────┘
         │
         ▼
Response: "Hola! Como estas?"

Latency: <1 ms
Throughput: >1000 responses/sec

─────────────────────────────────────────────────────────────

Mode 2: Generative (Future, with trained model)
═══════════════════════════════════════════════════════════

User Input: "hola"
      │
      ▼
┌─────────────────┐
│ Tokenize        │  [1, 104, 111, 108, 97, 2]
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│ Embedding       │  [seq_len × d_model]
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│ Transformer     │  3 layers × (Attention + FFN)
│ Forward Pass    │
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│ Output Logits   │  [vocab_size=256]
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│ Sample Token    │  Greedy / Top-k / Nucleus
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│ Append to       │
│ Context         │
└────────┬────────┘
         │
         ├─────────► Repeat until <END> token
         │
         ▼
┌─────────────────┐
│ Detokenize      │
└────────┬────────┘
         │
         ▼
Response: "Hola! ..."

Estimated Latency: 60-100 ms (per token)
Estimated Throughput: 10-15 tokens/sec
```

## Figure 7: ESP32-S3 Deployment

```
┌─────────────────────────────────────────────────────────────┐
│          ESP32-S3 Deployment Architecture                    │
└─────────────────────────────────────────────────────────────┘

ESP32-S3 SoC (240 MHz Xtensa LX7)
┌─────────────────────────────────────────────────────────────┐
│                                                              │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐     │
│  │   Core 0     │  │   Core 1     │  │   SIMD Unit  │     │
│  │              │  │              │  │   (Vector)   │     │
│  └──────────────┘  └──────────────┘  └──────────────┘     │
│          │                │                   │             │
│          └────────────────┴───────────────────┘             │
│                           │                                 │
│                  ┌────────▼─────────┐                       │
│                  │  SRAM (512 KB)   │                       │
│                  │  ┌──────────────┐│                       │
│                  │  │ Code + Stack ││                       │
│                  │  ├──────────────┤│                       │
│                  │  │ Activations  ││ 28 KB                 │
│                  │  │ (runtime)    ││                       │
│                  │  ├──────────────┤│                       │
│                  │  │ Embeddings   ││ 12 KB                 │
│                  │  │ (loaded)     ││                       │
│                  │  ├──────────────┤│                       │
│                  │  │ Free         ││ 472 KB                │
│                  │  └──────────────┘│                       │
│                  └──────────────────┘                       │
│                           │                                 │
│                  ┌────────▼─────────┐                       │
│                  │  Flash (8 MB)    │                       │
│                  │  ┌──────────────┐│                       │
│                  │  │ Firmware     ││ ~100 KB               │
│                  │  ├──────────────┤│                       │
│                  │  │ Model Weights││  27 KB                │
│                  │  │ (ternary)    ││                       │
│                  │  ├──────────────┤│                       │
│                  │  │ Free         ││ 7.9 MB                │
│                  │  └──────────────┘│                       │
│                  └──────────────────┘                       │
│                           │                                 │
│                  ┌────────▼─────────┐                       │
│                  │ QSPI Controller  │                       │
│                  │ (Flash access)   │                       │
│                  └──────────────────┘                       │
│                                                              │
│  Optional: PSRAM (not required for Chita-32)                │
│  ┌────────────────────────────────────┐                     │
│  │ External PSRAM (2-8 MB)            │                     │
│  │ (for Tartán-128 variant)           │                     │
│  └────────────────────────────────────┘                     │
│                                                              │
└─────────────────────────────────────────────────────────────┘
         │                    │                    │
         ▼                    ▼                    ▼
    ┌────────┐          ┌────────┐          ┌────────┐
    │  UART  │          │  WiFi  │          │  GPIO  │
    │ (debug)│          │ (IoT)  │          │ (smart │
    │        │          │        │          │  home) │
    └────────┘          └────────┘          └────────┘
```

## Figure 8: Quantization Error Analysis

```
┌─────────────────────────────────────────────────────────────┐
│         Quantization Error Distribution                      │
└─────────────────────────────────────────────────────────────┘

Error = |W_original - W_reconstructed|

  Frequency
      │
  400 ├─     ▓▓▓
      │     ▓▓▓▓
  300 ├─   ▓▓▓▓▓▓
      │   ▓▓▓▓▓▓▓▓
  200 ├─ ▓▓▓▓▓▓▓▓▓▓
      │ ▓▓▓▓▓▓▓▓▓▓▓▓
  100 ├─▓▓▓▓▓▓▓▓▓▓▓▓▓▓
      │▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓
    0 └─────────────────────────────────
      0  0.2 0.4 0.6 0.8 1.0 1.2 1.4
                Error Magnitude

Mean Squared Error (MSE): 0.114
Mean Absolute Error (MAE): 0.267

Distribution of Reconstructed Values:
  -1:  31.7% (325/1024)
   0:  35.0% (358/1024) ← Sparsity
  +1:  33.3% (341/1024)

Theoretical vs Observed Sparsity:
  Theoretical (τ=0.33): 66%
  Observed: 35%
  Reason: Random initialization bias toward ±1

Impact on Inference:
  - 35% multiplications by zero → skip
  - Effective speedup: 1.54×
  - Memory access reduced (sparse ops)
```

These figures can be converted to proper diagrams using:
- TikZ for LaTeX papers
- draw.io for presentations
- Python matplotlib for plots
- Graphviz for flowcharts
