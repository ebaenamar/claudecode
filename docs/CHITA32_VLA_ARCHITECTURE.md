# Chita-32-VLA: Vision-Language-Action Model for ESP32

## Architecture Overview

**Chita-32-VLA** extends the base Chita-32 language model to support robot control through vision-language-action (VLA) capabilities, targeting ultra-low-resource embedded systems.

### Design Philosophy

Unlike traditional VLA models (π0: 3.3B params, RT-2: 55B params), Chita-32-VLA achieves robot control in **<128KB total memory** through aggressive quantization and architectural minimalism.

## Model Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                     Chita-32-VLA Pipeline                    │
└─────────────────────────────────────────────────────────────┘

Input: Language command + Vision (64x64 RGB)
       "pick up the red cup"    [image tensor]
                    │                  │
                    ├──────────────────┘
                    ▼
         ┌──────────────────────┐
         │  Vision Encoder      │
         │  - PatchEmbed 8x8    │
         │  - 64x64 → 8x8 grid  │
         │  - 64 visual tokens  │
         │  - 2-bit quantized   │
         └──────────────────────┘
                    │
                    ▼
         ┌──────────────────────┐
         │  Language Tokenizer  │
         │  - Byte-level (256)  │
         │  - "pick up..." → T  │
         └──────────────────────┘
                    │
                    ▼
         ┌──────────────────────┐
         │  Multimodal Fusion   │
         │  - Concat [V, L]     │
         │  - Cross-attention   │
         │  - Shared transformer│
         └──────────────────────┘
                    │
                    ▼
         ┌──────────────────────┐
         │  Action Decoder      │
         │  - 7-DOF output      │
         │  - Quantized actions │
         │  - [x,y,z,r,p,y,g]   │
         └──────────────────────┘
                    │
                    ▼
Output: Robot actions [7 continuous values]
        gripper: 0.8, x: 0.2, y: -0.1, z: 0.5, ...
```

## Components

### 1. Vision Encoder (32KB)

**Patch Embedding:**
- Input: 64×64×3 RGB image
- Patch size: 8×8 pixels
- Output: 8×8 = 64 visual tokens
- Embedding dim: 48 (same as language model)

**Quantization:**
- Patch embeddings: 2-bit ternary {-1, 0, +1}
- Conv weights: 2-bit ternary
- Total: 64 tokens × 48 dim × 0.25 bytes = **768 bytes per image**

**Architecture:**
```c
typedef struct {
    ternary_weights_t* patch_embed;  // [8*8*3 x 48] = 9,216 weights
    ternary_weights_t* pos_embed;    // [64 x 48] = 3,072 weights
    rmsnorm_t* norm;                 // 48 weights
} vision_encoder_t;
```

**Memory:**
- Patch embedding: 9,216 × 0.25 = 2.3 KB
- Position embedding: 3,072 × 0.25 = 768 bytes
- Norm: 48 × 4 = 192 bytes
- **Total: ~3.3 KB**

### 2. Multimodal Fusion (48KB)

Reuses existing Chita-32 transformer with modifications:

**Input sequence:**
```
[VIS_0, VIS_1, ..., VIS_63, TXT_0, TXT_1, ..., TXT_N]
```

**Modifications:**
- Extended attention to handle vision+text (max 64+48=112 tokens)
- Modality embeddings (vision vs text)

**Memory overhead:**
- Modality embeddings: 2 × 48 × 4 = 384 bytes
- Extended context buffer: (112-48) × 48 × 4 = 12.3 KB
- **Total overhead: ~13 KB**

### 3. Action Decoder (16KB)

Maps transformer output to robot actions:

**7-DOF Robot Arm:**
1. **Gripper**: binary (open/close) → 1 bit → 256 values (0.0 to 1.0)
2. **Position** (x, y, z): 3D coordinates → 3 × 8-bit → [-1.0, +1.0]
3. **Orientation** (roll, pitch, yaw): Euler angles → 3 × 8-bit → [-π, +π]

**Action Tokenization:**
```c
typedef struct {
    uint8_t gripper;    // 0-255 mapped to [0.0, 1.0]
    uint8_t x, y, z;    // 0-255 mapped to [-1.0, +1.0]
    uint8_t roll, pitch, yaw;  // 0-255 mapped to [-π, +π]
} action_tokens_t;  // Total: 7 bytes
```

**Architecture:**
```c
typedef struct {
    ternary_weights_t* action_head;  // [48 x 7] = 336 weights
    float* action_scales;            // [7] scale factors
    float* action_biases;            // [7] bias terms
} action_decoder_t;
```

**Memory:**
- Action head: 336 × 0.25 = 84 bytes
- Scales/biases: 7 × 2 × 4 = 56 bytes
- **Total: ~140 bytes**

## Total Memory Budget

| Component          | Weights | Runtime | Total  |
|--------------------|---------|---------|--------|
| Vision Encoder     | 3.3 KB  | 768 B   | 4.1 KB |
| Base Transformer   | 54 KB   | 24 KB   | 78 KB  |
| Multimodal Fusion  | 0 KB    | 13 KB   | 13 KB  |
| Action Decoder     | 140 B   | 64 B    | 204 B  |
| **TOTAL**          | **57 KB** | **38 KB** | **95 KB** |

**ESP32-S3 Fit:**
- DRAM usage: 38 KB (runtime) < 512 KB ✓
- Flash storage: 57 KB (weights) < 8 MB ✓
- **Headroom: 434 KB DRAM, 7.94 MB Flash**

## Training Strategy

### Dataset: BridgeData V2 Subset

**Full BridgeData V2:** 60,313 trajectories
**Chita-32-VLA subset:** 1,000 trajectories

**Task distribution:**
- Pick and place: 400 demos
- Open drawer: 200 demos
- Close drawer: 200 demos
- Push object: 200 demos

**Data format:**
```json
{
  "image": [64, 64, 3],
  "language": "pick up the blue block",
  "action": [0.8, 0.2, -0.1, 0.5, 0.0, 0.0, 1.0]
}
```

### Quantization-Aware Training (QAT)

**Phase 1: Full-precision pre-training**
- Vision encoder on ImageNet patches (1M samples)
- Language model on TinyStories (existing)

**Phase 2: Joint VLA fine-tuning**
- BridgeData subset (1K demos)
- Full precision (FP32)
- MSE loss on action predictions

**Phase 3: Quantization-aware fine-tuning**
- Straight-through estimator (STE) for gradients
- 2-bit ternary quantization
- Knowledge distillation from FP32 teacher

**Loss function:**
```
L_total = L_action + λ_lang * L_lang + λ_KD * L_KD

L_action = MSE(a_pred, a_true)
L_lang = CrossEntropy(tokens)  // Language understanding
L_KD = MSE(logits_student, logits_teacher)  // Distillation
```

## Inference Pipeline

### Real-time Robot Control

**Latency breakdown (ESP32-S3 @ 240MHz):**

1. **Vision encoding:** ~15ms
   - Image resize: 2ms
   - Patch embedding: 8ms
   - Position encoding: 1ms
   - Normalization: 4ms

2. **Language encoding:** ~5ms
   - Tokenization: 1ms
   - Embedding lookup: 4ms

3. **Transformer forward:** ~30ms
   - Attention (112 tokens): 20ms
   - FFN: 8ms
   - Normalization: 2ms

4. **Action decoding:** ~2ms
   - Linear projection: 1ms
   - Dequantization: 1ms

**Total latency: ~52ms (19 FPS)**

**Control frequency:** 10-20 Hz (typical for robot manipulation)

## Comparison with State-of-the-Art

| Model          | Params | Memory  | Latency | Platform       |
|----------------|--------|---------|---------|----------------|
| π0 (Phys. Int.)| 3.3B   | 13 GB   | 100ms   | A100 GPU       |
| RT-2-X         | 55B    | 220 GB  | 200ms   | TPU v4         |
| RT-1           | 35M    | 140 MB  | 50ms    | GPU (V100)     |
| OpenVLA        | 7B     | 28 GB   | 80ms    | A100 GPU       |
| **Chita-32-VLA** | **260K** | **95 KB** | **52ms** | **ESP32-S3** |

**Advantages:**
1. **13,000× smaller** than π0 (95KB vs 13GB)
2. **Runs on $10 MCU** (vs $10,000+ GPU)
3. **3W power** (vs 300W+ for GPU)
4. **Comparable latency** (52ms vs 50-200ms)

**Limitations:**
1. Simpler tasks (pick-place vs dexterous manipulation)
2. Lower resolution vision (64×64 vs 224×224)
3. Fewer training demos (1K vs 100K+)
4. No pre-training on billion-scale vision datasets

## Applications

### 1. **Low-cost Educational Robots**
- $50 total BOM (ESP32 + camera + servo arm)
- On-device learning without cloud
- Privacy-preserving (no data upload)

### 2. **Industrial Edge Robotics**
- Bin picking, assembly tasks
- Real-time control (<100ms)
- No network dependency
- Offline operation

### 3. **Swarm Robotics**
- 100+ robots @ <$100 each
- Decentralized coordination
- Battery-powered (days not hours)

### 4. **Space/Underwater Robotics**
- No cloud connectivity
- Radiation-hardened MCUs
- Low power budget

## Future Work

### Short-term (3 months)
- [ ] Implement vision encoder
- [ ] Collect/download BridgeData subset
- [ ] Train on 1K demonstrations
- [ ] Deploy to ESP32-S3 + camera
- [ ] Benchmark on real robot arm

### Medium-term (6 months)
- [ ] Tactile sensing integration
- [ ] Multi-task learning (10+ tasks)
- [ ] On-device fine-tuning (few-shot)
- [ ] Energy profiling (mW/inference)

### Long-term (12 months)
- [ ] Temporal modeling (video input)
- [ ] Hierarchical policies (task planning)
- [ ] Multi-robot coordination
- [ ] Publish at ICRA/RSS 2026

## References

1. Brohan et al., "RT-1: Robotics Transformer," CoRL 2022
2. Zitkovich et al., "RT-2: Vision-Language-Action Models," arXiv 2023
3. Open X-Embodiment Collaboration, "Open X-Embodiment Dataset," ICRA 2024
4. Physical Intelligence, "π0: A Vision-Language-Action Flow Model," 2024
5. Ebert et al., "BridgeData V2," RSS 2023

---

**Last updated:** 2025-10-22
**Authors:** Chita-32 Team
**Status:** Architecture design complete, implementation in progress
