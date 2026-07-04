# EMA-ResNet: Emotion Attention CNN

> **温度即注意力，聚焦即判决** —— 受人类情绪调节注意力机制启发的通道注意力优化

[![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-red.svg)](https://pytorch.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

## Overview

EMA-ResNet introduces **Emotion Attention (EMA)**, a novel channel attention mechanism inspired by how human emotions regulate attentional breadth. A learnable temperature parameter $T$ modulates sigmoid-based channel attention weights via $y^T$:

- **T < 1**: Uniform, conservative ("safe mode" — preserve all features)
- **T = 1**: Degenerates to standard SE attention (exact identity)
- **T > 1**: Sharp, focused ("confident mode" — amplify discriminative channels)

**Key finding**: The system spontaneously develops a hierarchical attention strategy — shallow layers learn T < 1 (conservative), deep layers learn T > 1 (focused), with T growing monotonically with training data.

## Key Results

| Data Scale | ResNet+SimpleAtt | EMA-ResNet | Δ |
|---|---|---|---|
| 20% (~144 imgs) | 68.33% | **76.11%** | **+7.78%** |
| 40% (~288 imgs) | 83.33% | **84.44%** | +1.11% |
| 100% (~720 imgs) | 95.00% | **96.67%** | +1.67% |

Temperature penalty ($\lambda_T=0.01$) prevents over-focusing at medium data scales, improving accuracy by +3.88% at 40% data.

## Project Structure

```
EMA-CNN/
├── src/
│   ├── model.py          # All model architectures (BaseCNN, ResNetSimpleAtt, EMResNet)
│   ├── loss.py           # Focal Loss variant + LabelSmoothingCE
│   └── utils.py          # MixUp, Grad-CAM, training/eval loops
├── train/
│   ├── train_baseline.py           # Train plain CNN baseline
│   ├── train_resnet_attention.py   # Train ResNet + standard SE attention
│   └── train_ema.py                # Train EMA-ResNet with temperature penalty
├── scripts/
│   ├── run_all.py                  # Full experiment pipeline
│   ├── compare.py                  # Multi-model evaluation & plots
│   ├── analyze_temperature.py      # Temperature analysis & ablation
│   ├── gradcam.py                  # Grad-CAM visualization
│   ├── gradcam_3x4.py              # 3×4 Grad-CAM comparison grid
│   ├── prepare_data.py             # 80/10/10 train/val/test split
│   └── prepare_data_small.py       # 20%/40% subsample generation
├── report/
│   ├── latex/
│   │   ├── main.tex                # Full LaTeX report (ctexart, 27 pages)
│   │   └── figures/                # All 12 figures
│   └── EMA-CNN-final-report.docx   # Word export
├── results/figures/                # Generated figures & plots
└── requirements.txt
```

## Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Download & prepare dataset
python scripts/download_data.py
python scripts/prepare_data.py
python scripts/prepare_data_small.py

# Run full experiment pipeline
python scripts/run_all.py
```

## Brain-Inspired Design

| Cognitive Mechanism | EMA Implementation | Evidence |
|---|---|---|
| **Emotion-modulated attention gain** (Fredrickson, 2001; Easterbrook, 1959) | $T$ modulates sigmoid sharpness: $\tilde{y}=y^T$ | E1: EMA > SimpleAtt at all data scales |
| **Two-stage attention** (Treisman & Gelade, 1980) | Shallow $T_3<1$ (broad) / Deep $T_4>1$ (focused) emerges spontaneously | E2: Temperature evolution trajectories |
| **Yerkes-Dodson optimal arousal** (1908) | $\lambda_T(T-1)^2$ penalty prevents over-focusing | E3: +3.88% with penalty at 40% data |

T=1 provides an **exact degeneracy** to standard channel attention — "not regressing is the floor; gains come from the mechanism itself."

## Report

A full course report (in Chinese) is available:
- **LaTeX**: `report/latex/main.tex` → `main.pdf` (27 pages, compile with XeLaTeX)
- **Word**: `report/EMA-CNN-final-report.docx`

## Citation

```bibtex
@misc{ema-cnn,
  title   = {EMA-ResNet: Emotion Attention CNN with Temperature-Modulated Channel Attention},
  author  = {EMA-CNN Author},
  year    = {2026},
  note    = {Brain-Inspired Computing Course Project}
}
```

## License

MIT
