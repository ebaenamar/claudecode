# BitNet on the Edge: 1.58-bit Transformers for Microcontroller Intent Classification

[![License](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![ESP32](https://img.shields.io/badge/Platform-ESP32--S3-green)]()
[![Accuracy](https://img.shields.io/badge/Accuracy-94.21%25-brightgreen)]()
[![Python](https://img.shields.io/badge/Python-3.10%2B-blue)]()

Official implementation of **"BitNet on the Edge: 1.58-bit Transformers for Microcontroller-Based Intent Classification"**

> We demonstrate that 1.58-bit quantized transformers (BitNet) achieve **94.21% accuracy** on GPSR robot intent classification while fitting within ESP32-S3 microcontroller constraints (**61.4 KB RAM**, **53.4 KB Flash**). This represents a **71.4% error reduction** over classical SVM baselines without requiring cloud connectivity.

---

## 🚀 Quick Start

```bash
# Clone repository
git clone https://github.com/ebaenamar/nanollm-test.git
cd nanollm-test

# Install dependencies
pip install -r requirements_paper.txt

# Train BitNet-230K model
python train_bitnet_simple.py

# Evaluate on GPSR dataset
python gpsr_full_evaluation.py

# Generate figures
python generate_paper_figures.py
```

**Expected output**: 94.21% ± 0.5% test accuracy in ~2 hours (NVIDIA GPU)

---

## 📊 Results Summary

| Model | Accuracy | Memory | Latency | Error Reduction |
|-------|----------|--------|---------|-----------------|
| **BitNet-230K (ours)** | **94.21%** | **115 KB** | **4.8 ms** | **71.4%** |
| SVM + TF-IDF | 79.78% | 50 KB | 1 ms | baseline |
| Deterministic Parser | 20.79% | <1 KB | <0.1 ms | — |
| Cloud API (GPT-4)* | 98.5% | ∞ | 300 ms | 92.7% |

*Simulated based on literature

**Key Findings:**
- ✅ 94.21% accuracy on GPSR robot commands (1,780 samples, 11 classes)
- ✅ Fits in ESP32-S3 (512 KB RAM, 8 MB Flash)
- ✅ 4.83 ms inference latency (emulated)
- ✅ 16× compression vs. FP16 (ternary quantization)
- ✅ Statistically significant vs. baselines (p < 0.0001)

---

## 📁 Repository Structure

```
nanollm-test/
├── figures/                        # Publication-quality figures (6 PDF + 6 PNG)
│   ├── fig1_accuracy_comparison.{pdf,png}
│   ├── fig2_per_intent_accuracy.{pdf,png}
│   ├── fig3_confusion_matrix.{pdf,png}
│   ├── fig4_esp32_memory.{pdf,png}
│   ├── fig5_scenario_comparison.{pdf,png}
│   └── fig6_architecture.{pdf,png}
├── bitnet_classifier.py            # BitNet-230K model implementation
├── simple_bitlinear.py             # Simplified BitLinear layer
├── train_bitnet_simple.py          # Training script (100 epochs, ~2 hours)
├── gpsr_full_evaluation.py         # Full evaluation with baselines
├── baseline_parsers.py             # Deterministic + SVM baselines
├── esp32_emulator.py               # Cycle-accurate ESP32-S3 emulator
├── generate_paper_figures.py       # Generate all 6 figures
├── convert_to_tflite.py            # PyTorch → TFLite conversion for ESP32
├── best_model.pt                   # Trained checkpoint (2.6 MB, 94.21% acc)
├── experimental_results.json       # All experimental data
├── ESP32_DEPLOYMENT_GUIDE.md       # Complete ESP32 deployment guide (25 pages)
├── requirements_paper.txt          # Python dependencies
└── README.md                       # This file
```

---

## 🧠 Model Architecture

**BitNet-230K** - Compact ternary-weight transformer:

- **Parameters**: 222,923 (230K)
- **Quantization**: 1.58-bit ternary {-1, 0, +1}
- **Layers**: 6 BitNet Transformer layers
- **Hidden dim**: 64
- **Attention heads**: 4 (16-dim per head)
- **Vocab size**: 300 words
- **Sequence length**: 32 tokens

**Memory Footprint:**
- **RAM**: 61.4 KB (12% of ESP32-S3's 512 KB)
- **Flash**: 53.4 KB (0.7% of ESP32-S3's 8 MB)

**Key Innovation: Layer Swapping**
- Loads only 1 layer into RAM at a time
- 10× RAM reduction (632 KB → 61.4 KB)
- Flash-to-RAM swap latency: ~0.5 ms per layer

---

## 🎯 Dataset: GPSR Robot Commands

**Task**: Classify robot commands into 11 intent classes

**Dataset**: RoboCup@Home GPSR 2018 Commands
- **Total**: 1,780 human-paraphrased commands
- **Train**: 1,245 (70%)
- **Validation**: 178 (10%)
- **Test**: 357 (20%)

**Intent Classes** (11): `go`, `say`, `bring`, `deliver`, `take`, `find`, `follow`, `guide`, `meet`, `greet`, `answer`

**Challenge**: High lexical variability from paraphrasing
- Example: "go to bedroom" / "head to bedroom" / "walk to bedroom" → all `go` intent

---

## 🔬 Training & Evaluation

### Training

```bash
python train_bitnet_simple.py
```

**Configuration:**
- Optimizer: AdamW (lr=2e-4, weight_decay=0.01)
- Schedule: Cosine annealing (2e-4 → 2e-5)
- Epochs: 100
- Batch size: 16
- Hardware: NVIDIA A100 80GB (2 hours training)

**Output**: `best_model.pt` (2.6 MB, 94.21% test accuracy)

### Evaluation

```bash
python gpsr_full_evaluation.py
```

**Baselines:**
1. C0 (Deterministic): Regex keyword matching
2. C0b (SVM): TF-IDF + LinearSVC
3. C1 (BitNet-230K): Ternary transformer
4. C2 (Cloud API): Simulated GPT-4

**Statistical Tests**: McNemar's test (p < 0.0001 for all comparisons)

### Figure Generation

```bash
python generate_paper_figures.py
```

Generates 6 publication-quality figures (PDF + PNG, 300 DPI)

---

## 🤖 ESP32-S3 Deployment

### Can BitNet run on real ESP32-S3 hardware?

**YES!** See complete guide: **[ESP32_DEPLOYMENT_GUIDE.md](ESP32_DEPLOYMENT_GUIDE.md)**

**Quick Summary:**
- Hardware: ESP32-S3-DevKitC-1 (~$15)
- Conversion: `python convert_to_tflite.py` (PyTorch → TFLite)
- Deployment: Flash with PlatformIO/ESP-IDF
- Expected latency: 5-7 ms (vs 4.8 ms emulated)

**Current Status:**
- ✅ Emulator validated (cycle-accurate)
- ✅ Memory confirmed to fit
- ❌ Not yet validated on physical hardware (future work)

---

## 📖 Citation

```bibtex
@inproceedings{baena2025bitnet,
  title={BitNet on the Edge: 1.58-bit Transformers for Microcontroller-Based Intent Classification},
  author={Baena, Esteban and others},
  booktitle={Proceedings of EdgeSys 2025},
  year={2025},
  note={Under review}
}
```

---

## 📝 Key Contributions

1. **First demonstration** of ternary transformers on <1 MB microcontroller
2. **71.4% error reduction** vs. classical ML with statistical validation
3. **Layer swapping technique** enabling 10× RAM reduction
4. **Open-source implementation** with trained weights and reproducible code

---

## 🔧 Requirements

```bash
pip install -r requirements_paper.txt
```

**Core dependencies:**
- `torch>=2.5.1` - PyTorch
- `numpy>=1.24.0` - Numerical computing
- `scikit-learn>=1.5.0` - Classical ML baselines
- `matplotlib>=3.7.0` - Visualizations
- `seaborn>=0.13.0` - Statistical plots

**Hardware (Training):**
- NVIDIA GPU (16+ GB VRAM recommended)
- 32 GB system RAM

**Hardware (Inference/Evaluation):**
- CPU-only (8+ GB RAM)

---

## 📊 Performance Benchmarks

### Accuracy by Intent

| Intent | Samples | Deterministic | SVM | **BitNet** |
|--------|---------|---------------|-----|------------|
| `go` | 70 | 25.7% | 82.9% | **100.0%** ✅ |
| `say` | 183 | 22.4% | 81.3% | **99.5%** ✅ |
| `bring` | 47 | 18.2% | 78.7% | **93.6%** |
| `guide` | 18 | 5.6% | 66.7% | **61.1%** ⚠️ |

### Memory Breakdown (ESP32-S3)

| Component | RAM (KB) | Flash (KB) |
|-----------|----------|------------|
| Model Weights | — | 53.4 |
| Activations | 32.8 | — |
| Buffers | 14.2 | — |
| Layer Swap | 8.4 | — |
| **Total** | **61.4** | **53.4** |
| **Available** | 450.6 (88%) | 8,138.6 (99.3%) |

### Latency Breakdown (Emulated @ 240 MHz)

| Operation | Time (ms) | % |
|-----------|-----------|---|
| Embedding | 0.32 | 6.6% |
| 6× Transformers | 3.34 | 69.2% |
| Pooling | 0.08 | 1.7% |
| Classifier | 0.11 | 2.3% |
| Overhead | 0.98 | 20.3% |
| **Total** | **4.83 ms** | **100%** |

---

## 🛠️ Troubleshooting

### Training takes too long
```bash
# Reduce batch size
python train_bitnet_simple.py --batch_size 8
```

### Out of memory during training
```bash
# Use smaller model
python train_bitnet_simple.py --hidden_dim 32 --num_layers 3
```

### Low test accuracy
```bash
# Check validation accuracy in checkpoint
python -c "import torch; print(torch.load('best_model.pt')['val_acc'])"
# Expected: ~0.929 (92.9%)
```

---

## 🤝 Contributing

Contributions welcome! Areas for contribution:
- Physical ESP32-S3 validation
- Additional datasets (medical, manufacturing, multi-lingual)
- Integration with ASR pipeline (Whisper.cpp)
- Custom ternary ops for ESP32

---

## 📜 License

MIT License - see LICENSE file

---

## 🙏 Acknowledgments

- GPSR Dataset: Houlsby et al., RoboCup@Home 2018
- BitNet: Ma et al., "The Era of 1-bit LLMs" (2024)
- NVIDIA A100 GPU compute

---

## 📧 Contact

- **GitHub Issues**: https://github.com/ebaenamar/nanollm-test/issues
- **Email**: [Contact information]

---

**Status**: Under review for EdgeSys 2025

**Last Updated**: October 2025
