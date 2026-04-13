# 🌿 Plant Disease Overconfidence Analysis

A deep learning project that demonstrates and mitigates overconfidence in a plant disease classification model using PyTorch.

## 🎯 Project Objective

Train a multi-class plant disease classifier (ResNet18) and evaluate its calibration using standard metrics. Then compare two methods for reducing overconfidence:

1. **Temperature Scaling** — Post-hoc calibration that learns a single temperature parameter
2. **Monte Carlo Dropout** — Bayesian approximation for uncertainty estimation

## 📁 Project Structure

```
research_papr/
├── config.py              # Hyperparameters, paths, class names
├── dataset.py             # Synthetic plant disease dataset generator
├── train.py               # ResNet18 training with dropout
├── evaluate.py            # Baseline & temp-scaled evaluation
├── calibration.py         # ECE, Brier Score, Temperature Scaling
├── mc_dropout.py          # Monte Carlo Dropout inference
├── noise.py               # Gaussian noise, blur, brightness shifts
├── run_experiments.py     # Master orchestrator script
├── utils.py               # Plotting & table utilities
├── requirements.txt       # Python dependencies
└── outputs/
    ├── figures/           # All generated plots
    └── tables/            # Comparison tables
```

## 🚀 Setup & Run

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Run the Full Experiment

```bash
python run_experiments.py
```

This will:
- Generate a synthetic plant disease dataset (4 classes, 2000 images)
- Train a ResNet18 classifier (~15 epochs)
- Evaluate baseline (uncalibrated) model
- Learn temperature scaling on validation set
- Run MC Dropout inference
- Create noisy test data and re-evaluate
- Generate all comparison figures and tables

## 📊 Dataset

Uses **synthetic** plant disease images (no download required) with 4 classes:

| Class | Visual Pattern |
|-------|---------------|
| Tomato_Bacterial_Spot | Green leaf with small dark spots |
| Tomato_Early_Blight | Brown concentric ring patterns |
| Tomato_Late_Blight | Large dark irregular patches |
| Tomato_Healthy | Clean green leaf |

Split: 70% train / 15% validation / 15% test

## 📈 Methods

### Baseline (Uncalibrated)
- Standard ResNet18 with softmax output
- Typically **overconfident** — high confidence even on wrong predictions

### Temperature Scaling
- Learns a single parameter T on the validation set
- Divides logits by T before softmax: `P = softmax(z/T)`
- When T > 1, softens predictions → reduces overconfidence
- Same accuracy, better calibration

### Monte Carlo Dropout
- Enables dropout at test time
- Runs 30 stochastic forward passes per sample
- Mean prediction = calibrated confidence
- Variance = predictive uncertainty
- Better uncertainty estimation, especially under distribution shift

## 📐 Metrics

| Metric | Description |
|--------|-------------|
| **ECE** (Expected Calibration Error) | Weighted average of |accuracy - confidence| across bins |
| **Brier Score** | Mean squared error of probability vectors vs one-hot labels |
| **Reliability Diagram** | Visual plot of accuracy vs confidence per bin |

## 🔬 Noise Experiment

Tests robustness under distribution shift with:
- **Gaussian noise** (σ = 0.15)
- **Gaussian blur** (kernel=7, σ=3.0)
- **Brightness variation** (factor ∈ [0.4, 1.6])

## 📋 Expected Results

- **Baseline**: High accuracy but overconfident (high ECE)
- **Temperature Scaling**: Same accuracy, lower ECE, better calibrated
- **MC Dropout**: Slightly lower accuracy, lowest ECE under noise, meaningful uncertainty estimates
