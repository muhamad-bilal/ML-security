# Geometry-Aware Analysis and Adaptive Defense for Zero-Shot Adversarial Robustness
## Based on: AOM (CVPR 2025) + Project Proposal Extensions

---

## File Structure

```
aom_project/
├── aom_defense.py       # Core AOM re-implementation (paper Section 3.2)
├── geometry_analysis.py # Phase 1: kNN / PCA geometry → vulnerability correlation
├── adaptive_aom.py      # Phase 2: MLP-predicted adaptive alpha
├── run_experiment.py    # Master runner — all 3 experiments, saves final_results.png
├── requirements.txt
└── README.md
```

---

## Setup (once)

```bash
# 1. Create environment
conda create -n aom_env python=3.9 -y
conda activate aom_env

# 2. Install PyTorch (CPU-only)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu

# 3. Install CLIP  (OpenAI's official repo)
pip install git+https://github.com/openai/CLIP.git

# 4. Install remaining deps
pip install scikit-learn scipy matplotlib numpy
```

> **GPU users:** replace the torch install line with the CUDA variant from pytorch.org

---

## How to Run

### Quick smoke-test (~5 min on CPU, fewer batches)
```bash
cd aom_project
python run_experiment.py --fast
```

### Full experiment (~20-40 min on CPU)
```bash
python run_experiment.py
```

### GPU (if available)
```bash
python run_experiment.py --device cuda
```

### Run individual scripts
```bash
# Only Phase 1 geometry analysis
python geometry_analysis.py

# Only Phase 2 adaptive alpha
python adaptive_aom.py
```

---

## What Gets Produced

| File | Description |
|------|-------------|
| `final_results.png` | **Main presentation figure** — 6-panel combined results |
| `geometry_analysis.png` | Phase 1 detailed geometry plots |
| `adaptive_aom_results.png` | Phase 2 MLP training + bar chart |

---

## Experiment Summary

### E1 — Alpha Sweep (reproduces paper Fig 5b)
Sweeps α ∈ {0.0, 0.4, 0.6, ..., 2.4} and plots clean vs robust accuracy.
Confirms the paper's finding that α ≈ 1.2 is optimal, and our
adaptive method can improve further.

### E2 — Geometric Analysis of Vulnerability (Phase 1)
For each CIFAR-10 test image:
- Extracts CLIP ViT-B/32 embedding
- Computes **kNN distance** (local density) and **local PCA variance** (curvature)
- Labels each sample as "vulnerable" (correct clean → wrong under PGD-10)
- Computes **Spearman/Pearson correlation** between geometry metrics and vulnerability

**Hypothesis tested:** Sparse / high-curvature regions → more adversarially vulnerable.

### E3 — Adaptive Alpha Defense (Phase 2)
- Trains a tiny MLP (3 inputs → 32 hidden → scalar α) on a calibration set
- Input features: [knn_dist, pca_var, local_sensitivity]
- Target: the alpha value that gives correct classification for that sample
- At test time: predict α per sample, apply AOM with that α
- Compares fixed α=1.2 vs geometry-aware adaptive α

---

## Key Hyperparameters (from paper)

| Parameter | Value | Meaning |
|-----------|-------|---------|
| σ (sigma) | 0.18  | Gaussian noise std for anchor construction |
| α (alpha) | 1.2   | Linear interpolation weight (>1 overshoots anchor) |
| n         | 10    | Number of noisy copies averaged into anchor |
| ε (PGD)   | 1/255 | PGD attack perturbation bound |
| steps     | 10    | PGD iterations |

---

## Code Sources

| Component | Source |
|-----------|--------|
| AOM algorithm | Re-implemented from paper (CVPR 2025, Tong et al.) — official code not yet released |
| CLIP model | OpenAI CLIP: https://github.com/openai/CLIP |
| PGD attack | Re-implemented from Madry et al. 2017 |
| CIFAR-10 dataset | PyTorch torchvision (auto-downloaded) |
| kNN / PCA geometry | scikit-learn NearestNeighbors, PCA |
| Spearman correlation | scipy.stats.spearmanr |
