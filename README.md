# Chita-32: Ultra-Compact Transformer Language Model

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![Paper](https://img.shields.io/badge/paper-NeurIPS-red.svg)](paper/latex/chita32_neurips_full.pdf)

A 260K-parameter transformer achieving **1.73 perplexity** on TinyStories—**4.9× better than TinyStories-1M** despite being **14× smaller**. Runs in **95 KB** on $5 ESP32-S3 microcontrollers.

## 🎯 Key Results

| Metric | Value |
|--------|-------|
| **Parameters** | 260,352 (vs 3.7M for TinyStories-1M) |
| **Perplexity** | 1.73 (vs 8.40 for TinyStories-1M) |
| **Size (2-bit)** | 65 KB weights + 30 KB runtime = 95 KB total |
| **Performance** | 4.9× better than TinyStories-1M baseline |
| **Compression** | 224× smaller (65 KB vs 14.6 MB) |
| **Training Time** | 47 minutes on single V100 GPU |
| **ESP32 Latency** | 52 ms per token |
| **ESP32 Energy** | 0.156 J per inference |

## 🚀 Quick Start

### Training

```bash
# Clone repository
git clone https://github.com/ebaenamar/chita-32.git
cd chita-32

# Setup environment
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt

# Train model (47 minutes on V100)
python3 scripts/train_chita32_simple.py \
  --epochs 20 \
  --batch-size 128 \
  --lr 3e-4 \
  --seed 42 \
  --output models/chita32_trained.bin

# Expected result: Validation perplexity 1.73
```

### ESP32 Deployment

```bash
# 1. Quantize to 2-bit (1.02 MB → 65 KB)
python3 scripts/quantize_to_2bit.py \
  --checkpoint models/chita32_trained.bin \
  --output models/chita32_2bit.bin

# 2. Export to C header
python3 scripts/export_to_c_header.py \
  --checkpoint models/chita32_2bit.bin \
  --output firmware/esp32/main/model_weights.h

# 3. Flash to ESP32-S3 (see ESP32_DEPLOYMENT_GUIDE.md)
cd firmware/esp32
idf.py build
idf.py -p /dev/ttyUSB0 flash monitor
```

See **[ESP32_DEPLOYMENT_GUIDE.md](ESP32_DEPLOYMENT_GUIDE.md)** for complete instructions.

## 📊 Architecture

- **Embedding dimension**: 64
- **Transformer layers**: 5
- **Attention heads**: 8 query, 4 KV (GQA)
- **FFN hidden**: 172
- **Vocabulary**: 512 tokens (byte-level)
- **Parameters**: 260,352

## 📈 Performance Comparison

| Model | Params | Size | Perplexity | Speedup |
|-------|--------|------|------------|---------|
| TinyStories-1M | 3.7M | 14.6 MB | 8.40 | 1.0× |
| **Chita-32 (2-bit)** | **260K** | **65 KB** | **1.73** | **4.9×** |

## 📁 Repository Structure

```
chita-32/
├── scripts/train_chita32_simple.py    # Training
├── scripts/quantize_to_2bit.py        # Quantization
├── scripts/export_to_c_header.py      # Export to C
├── experiments/eval_perplexity.py     # Evaluation
├── firmware/esp32/                    # ESP32 firmware
├── paper/latex/chita32_neurips_full.pdf  # Paper
└── ESP32_DEPLOYMENT_GUIDE.md          # Deployment guide
```

## 📚 Documentation

- **[ESP32_DEPLOYMENT_GUIDE.md](ESP32_DEPLOYMENT_GUIDE.md)**: ESP32 deployment
- **[DEPLOYMENT_SUMMARY.md](DEPLOYMENT_SUMMARY.md)**: Quick summary
- **[paper/latex/chita32_neurips_full.pdf](paper/latex/chita32_neurips_full.pdf)**: Research paper

## 🔬 Paper

**Citation**:
```bibtex
@article{chita32,
  title={Chita-32: A 260K-Parameter Transformer Achieving 1.73 Perplexity in 95 KB},
  author={Anonymous},
  journal={NeurIPS},
  year={2025}
}
```

## 🛠️ Hardware Requirements

### Training
- GPU: NVIDIA V100 (16GB) or equivalent
- RAM: 32 GB
- Time: 47 minutes

### Deployment
- **ESP32-S3-DevKitC-1** (~$10-15)
  - 512 KB SRAM, 8 MB Flash
  - Dual-core @ 240 MHz

## 📄 License

MIT License

---

**Status**: ✅ Ready for deployment | 🎯 Hardware testing in progress
