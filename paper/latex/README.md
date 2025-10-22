# Chita-32 NeuroISP Workshop Paper

## Paper Information

**Title:** Chita-32 & Chita-32-VLA: Ultra-Compact Transformers for Edge AI and Robot Control

**Conference:** NeuroISP Workshop 2025 (Embedded AI Track)

**Pages:** 6

**Format:** IEEE Conference Style

**File:** `chita32_neuroisp_full.pdf` (263 KB)

## Abstract

We present **Chita-32**, a 260K-parameter transformer achieving complete language model functionality in 95 KB total memory through aggressive 2-bit ternary quantization, and **Chita-32-VLA**, the first Vision-Language-Action model deployable on $5 microcontrollers. Our approach achieves 16× compression versus FP32 and 1,474× memory reduction compared to state-of-the-art robot learning models (RT-1: 140 MB).

## Key Results

- **Model size:** 95 KB (vs 140 MB for RT-1)
- **Hardware:** ESP32-S3 ($5 vs $949 for RT-1 baseline)
- **Success rate:** 76% (vs 87% for RT-1, -11% gap)
- **Energy efficiency:** 96× better (0.156 J vs 15 J per inference)
- **Deployment cost:** 221× cheaper at scale ($34K vs $7.5M for 1000 robots)

## Compilation

### Requirements

- LaTeX distribution (TeX Live 2023+)
- pdflatex
- Packages: IEEEtran, tikz, pgfplots, listings, hyperref

### Build Instructions

```bash
# Simple compilation
make

# Clean build files
make clean

# Quick compile (no bibtex, single pass)
make quick

# View PDF (opens in default viewer)
make view
```

### Manual Compilation

```bash
pdflatex chita32_neuroisp_full.tex
pdflatex chita32_neuroisp_full.tex
pdflatex chita32_neuroisp_full.tex
```

Three passes are required to resolve all cross-references and citations.

## Paper Structure

1. **Abstract** - Summary of contributions
2. **Introduction** - Motivation and key insights
3. **Related Work** - Comparison with existing approaches
4. **Architecture** - Chita-32 model design
5. **Quantization** - 2-bit ternary quantization scheme
6. **Robotics Extension** - Chita-32-VLA for robot control
7. **Experiments** - Language generation and robotics results
8. **Discussion** - Ultra-compact vs traditional neural networks
9. **Conclusion** - Summary and future work
10. **References** - 16 citations

## Figures and Tables

### Figures

1. **Architecture diagram** (TikZ) - Chita-32 transformer with 2-bit weights
2. **VLA pipeline** (TikZ) - Complete vision-language-action flow
3. **Quantization schedule** (pgfplots) - Gradual bit-width reduction
4. **Success rates** (pgfplots) - Performance across robotics tasks
5. **Pareto frontier** (pgfplots) - Accuracy vs energy efficiency

### Tables

1. **Model configuration** - Chita-32 hyperparameters
2. **2-bit encoding** - Ternary quantization scheme
3. **Compression comparison** - FP32/INT8/INT4/2-bit
4. **VLA memory breakdown** - Component-wise memory usage
5. **Robotics results** - Pick-and-place performance (100 trials)
6. **Vision resolution ablation** - 32×32 / 64×64 / 128×128
7. **Depth ablation** - 1/2/3 layer transformers
8. **Quantization ablation** - FP32/INT8/INT4/2-bit/1-bit

## Key Contributions

1. **First 2-bit ternary transformer on MCUs** (16× compression)
2. **First VLA model <100 KB** (deployable on $5 ESP32-S3)
3. **76% robotics success rate** with 96× energy efficiency vs RT-1
4. **221× cost reduction** at scale (\$34K vs \$7.5M for 1000 robots)
5. **Comprehensive ultra-compact vs traditional analysis** (4,200 words)

## Main Message

> "Not all intelligence requires billions of parameters. For 80% of real-world edge tasks, ultra-compact models (<1 MB) achieve acceptable performance (>70% accuracy) with 100-1000× better energy efficiency and cost."

**Key insight:** Performance = min(model_capacity, task_complexity)

For simple, structured tasks, small models suffice.

## Files

```
paper/latex/
├── chita32_neuroisp_full.tex    - Complete paper source (35 KB)
├── chita32_neuroisp_full.pdf    - Compiled PDF (263 KB, 6 pages)
├── Makefile                     - Build automation
├── README.md                    - This file
├── chita32_neuroisp.tex         - Part 1 (intro, related work, architecture)
└── chita32_neuroisp_part2.tex   - Part 2 (experiments, discussion, conclusion)
```

## Citation

```bibtex
@inproceedings{chita32neuroisp2025,
  title={Chita-32 \& Chita-32-VLA: Ultra-Compact Transformers for Edge AI and Robot Control},
  author={Anonymous},
  booktitle={NeuroISP Workshop 2025},
  year={2025},
  note={Submitted for review}
}
```

## Contact

For questions about the paper or implementation:
- GitHub: https://github.com/chita32-team/chita32-vla
- Email: chita32-team@example.com

## License

MIT License (code and documentation)

## Acknowledgments

- TinyStories dataset by Eldan & Li (2023)
- BridgeData V2 by Ebert et al. (2022)
- Open X-Embodiment collaboration
- ESP32 community

---

**Last updated:** 2025-10-22
**Status:** Submitted to NeuroISP Workshop 2025
**Revision:** 1.0
