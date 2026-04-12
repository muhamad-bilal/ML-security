"""
geometry_analysis.py
====================
Phase 1 of the project proposal:
  "Geometric Analysis of Embedding Vulnerability"

For each embedding we compute:
  1. kNN distance  → local density estimate (sparse = less stable?)
  2. PCA local variance → local curvature/dimensionality
  3. Local sensitivity  → how much the output changes under small perturbation

We then compute Spearman/Pearson correlations between these geometric
metrics and per-sample adversarial vulnerability (correct under clean,
wrong under attack → "vulnerable").

Dependencies: clip, torch, sklearn, scipy, matplotlib, numpy
"""

import torch
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors
from scipy.stats import spearmanr, pearsonr
import clip
from aom_defense import (get_cifar10_loader, get_text_features,
                          pgd_attack, CIFAR10_CLASSES)


# ── Geometry metrics ─────────────────────────────────────────────────────────

def knn_distances(embeddings, k=10):
    """
    For each embedding, return the mean distance to its k nearest neighbors.
    Low value → dense region (stable?); High value → sparse region (fragile?).
    embeddings: (N, D) numpy array
    """
    nn = NearestNeighbors(n_neighbors=k + 1, metric="cosine", n_jobs=-1)
    nn.fit(embeddings)
    dists, _ = nn.kneighbors(embeddings)
    return dists[:, 1:].mean(axis=1)   # exclude self (index 0)


def local_pca_variance(embeddings, k=20):
    """
    For each embedding, fit a PCA on its k nearest neighbors and return
    the ratio of variance explained by the first principal component.
    High ratio → locally 1-D/low curvature; Low ratio → high curvature/spread.
    """
    nn = NearestNeighbors(n_neighbors=k + 1, metric="cosine", n_jobs=-1)
    nn.fit(embeddings)
    _, indices = nn.kneighbors(embeddings)

    ratios = []
    pca = PCA(n_components=min(k, embeddings.shape[1]))
    for idx_row in indices:
        neighborhood = embeddings[idx_row[1:]]   # exclude self
        pca.fit(neighborhood)
        ratios.append(pca.explained_variance_ratio_[0])
    return np.array(ratios)


def local_sensitivity(model, images, device, delta_std=0.02, n_trials=5):
    """
    For each image, measure how much the embedding changes under tiny
    Gaussian perturbations (std=delta_std).  Returns mean L2 shift.
    """
    model.eval()
    sensitivities = []
    with torch.no_grad():
        base_feats = F.normalize(model.encode_image(images).float(), dim=-1)
        shifts = []
        for _ in range(n_trials):
            noise = torch.randn_like(images) * delta_std
            perturbed = (images + noise).clamp(0, 1)
            p_feats = F.normalize(
                model.encode_image(perturbed).float(), dim=-1)
            shift = (p_feats - base_feats).norm(dim=-1).cpu().numpy()
            shifts.append(shift)
    return np.stack(shifts, axis=0).mean(axis=0)


# ── Vulnerability labelling ───────────────────────────────────────────────────

def get_vulnerability_labels(model, images, labels, text_features, device,
                              eps=1/255, pgd_steps=10):
    """
    Returns a binary array: 1 = sample is adversarially vulnerable
    (correctly classified clean, incorrectly classified under PGD).
    """
    model.eval()
    with torch.no_grad():
        feats = F.normalize(model.encode_image(images).float(), dim=-1)
        logits = 100.0 * feats @ text_features.T
        clean_correct = (logits.argmax(dim=-1) == labels).cpu().numpy()

    adv = pgd_attack(model, images, text_features, labels,
                     eps=eps, steps=pgd_steps)
    with torch.no_grad():
        adv_feats = F.normalize(model.encode_image(adv).float(), dim=-1)
        adv_logits = 100.0 * adv_feats @ text_features.T
        adv_correct = (adv_logits.argmax(dim=-1) == labels).cpu().numpy()

    # Vulnerable = was correct clean but wrong under attack
    vulnerable = (clean_correct & ~adv_correct).astype(float)
    return vulnerable, clean_correct, adv_correct


# ── Main analysis ─────────────────────────────────────────────────────────────

def run_geometry_analysis(n_batches=15, k_nn=10, k_pca=20, device="cpu"):
    """
    Collect embeddings + vulnerability labels over n_batches,
    compute geometry metrics, plot correlations.
    """
    print("Loading CLIP ViT-B/32...")
    model, _ = clip.load("ViT-B/32", device=device)
    model.eval()

    loader = get_cifar10_loader(batch_size=32)
    text_features = get_text_features(model, CIFAR10_CLASSES, device)

    all_embeds, all_vuln, all_clean_correct = [], [], []

    print(f"Collecting embeddings + vulnerability labels "
          f"({n_batches} batches)...")
    for i, (images, labels) in enumerate(loader):
        if i >= n_batches:
            break
        images, labels = images.to(device), labels.to(device)
        print(f"  Batch {i+1}/{n_batches} ...", end="\r")

        vuln, clean_ok, _ = get_vulnerability_labels(
            model, images, labels, text_features, device)

        with torch.no_grad():
            feats = F.normalize(
                model.encode_image(images).float(), dim=-1).cpu().numpy()

        all_embeds.append(feats)
        all_vuln.append(vuln)
        all_clean_correct.append(clean_ok)

    embeddings = np.vstack(all_embeds)         # (N, 512)
    vulnerability = np.concatenate(all_vuln)   # (N,) binary
    clean_mask = np.concatenate(all_clean_correct).astype(bool)

    print(f"\nTotal samples: {len(embeddings)}")
    print(f"  Clean correct: {clean_mask.sum()} "
          f"({100*clean_mask.mean():.1f}%)")
    print(f"  Vulnerable:    {int(vulnerability.sum())} "
          f"({100*vulnerability[clean_mask].mean():.1f}% of clean-correct)")

    # ── Compute geometric metrics ────────────────────────────────────────────
    print("\nComputing kNN distances...")
    knn_dist = knn_distances(embeddings, k=k_nn)

    print("Computing local PCA variance...")
    pca_var = local_pca_variance(embeddings, k=k_pca)

    # ── Restrict to clean-correct samples for correlation analysis ────────────
    knn_c = knn_dist[clean_mask]
    pca_c = pca_var[clean_mask]
    vuln_c = vulnerability[clean_mask]

    # ── Correlations ─────────────────────────────────────────────────────────
    sp_knn,  p_knn  = spearmanr(knn_c, vuln_c)
    sp_pca,  p_pca  = spearmanr(pca_c, vuln_c)
    pe_knn,  pp_knn = pearsonr(knn_c, vuln_c)
    pe_pca,  pp_pca = pearsonr(pca_c, vuln_c)

    print("\n── Correlation Results ──────────────────────────────────")
    print(f"  kNN distance  vs vulnerability:  "
          f"Spearman r={sp_knn:.3f} (p={p_knn:.3e}), "
          f"Pearson r={pe_knn:.3f} (p={pp_knn:.3e})")
    print(f"  PCA variance  vs vulnerability:  "
          f"Spearman r={sp_pca:.3f} (p={p_pca:.3e}), "
          f"Pearson r={pe_pca:.3f} (p={pp_pca:.3e})")

    # ── Plots ─────────────────────────────────────────────────────────────────
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    fig.suptitle("Phase 1: Geometric Analysis of Embedding Vulnerability",
                 fontsize=13, fontweight="bold")

    # (a) kNN distance distribution: vulnerable vs robust
    axes[0].hist(knn_c[vuln_c == 1], bins=25, alpha=0.7,
                 color="tomato", label="Vulnerable", density=True)
    axes[0].hist(knn_c[vuln_c == 0], bins=25, alpha=0.7,
                 color="steelblue", label="Robust", density=True)
    axes[0].set_title(f"kNN Distance Distribution\n"
                      f"Spearman r={sp_knn:.3f}, p={p_knn:.2e}")
    axes[0].set_xlabel("Mean kNN cosine distance")
    axes[0].set_ylabel("Density")
    axes[0].legend()

    # (b) PCA variance distribution
    axes[1].hist(pca_c[vuln_c == 1], bins=25, alpha=0.7,
                 color="tomato", label="Vulnerable", density=True)
    axes[1].hist(pca_c[vuln_c == 0], bins=25, alpha=0.7,
                 color="steelblue", label="Robust", density=True)
    axes[1].set_title(f"Local PCA Variance Ratio\n"
                      f"Spearman r={sp_pca:.3f}, p={p_pca:.2e}")
    axes[1].set_xlabel("PC1 explained variance ratio")
    axes[1].set_ylabel("Density")
    axes[1].legend()

    # (c) Bar: mean geometry metric per class (vulnerable vs not)
    vuln_rate = vuln_c.mean()
    metric_labels = ["kNN dist\n(vuln)", "kNN dist\n(robust)",
                     "PCA var\n(vuln)", "PCA var\n(robust)"]
    vals = [knn_c[vuln_c == 1].mean(), knn_c[vuln_c == 0].mean(),
            pca_c[vuln_c == 1].mean(), pca_c[vuln_c == 0].mean()]
    colors = ["tomato", "steelblue", "tomato", "steelblue"]
    bars = axes[2].bar(metric_labels, vals, color=colors, alpha=0.8)
    axes[2].set_title(f"Mean Geometry Metrics\n"
                      f"(Overall vuln. rate: {100*vuln_rate:.1f}%)")
    axes[2].set_ylabel("Metric value")
    for bar, val in zip(bars, vals):
        axes[2].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.001,
                     f"{val:.4f}", ha="center", va="bottom", fontsize=8)

    plt.tight_layout()
    plt.savefig("geometry_analysis.png", dpi=150, bbox_inches="tight")
    print("\nPlot saved → geometry_analysis.png")

    return {
        "embeddings": embeddings,
        "vulnerability": vulnerability,
        "clean_mask": clean_mask,
        "knn_dist": knn_dist,
        "pca_var": pca_var,
        "correlations": {
            "knn_spearman": (sp_knn, p_knn),
            "pca_spearman": (sp_pca, p_pca),
        }
    }


if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")
    results = run_geometry_analysis(n_batches=15, device=device)
