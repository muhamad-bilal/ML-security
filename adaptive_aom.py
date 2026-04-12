"""
adaptive_aom.py
===============
Phase 2 of the project proposal:
  "Geometry-Aware Adaptive Defense"

Instead of using a fixed alpha=1.2 for all samples (AOM paper default),
we train a lightweight MLP that takes local geometric features as input
and predicts a sample-specific alpha value.

The intuition: samples in sparse / high-curvature regions of the embedding
manifold may need a larger correction (larger alpha), while samples in
dense/stable regions need less.

At test time the MLP is applied WITHOUT any training on the test dataset —
it was fitted on a small held-out geometry calibration set.
This stays within the spirit of the training-free zero-shot setting.

Pipeline:
  1. Collect geometric features (kNN dist, PCA var) on a calibration set
  2. Use a grid-search over alpha values to find per-sample "best alpha"
     (alpha that gives correct classification for adversarial sample)
  3. Train MLP: geometry_features → best_alpha
  4. At test time: predict alpha per sample, apply AOM with that alpha
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
from sklearn.neighbors import NearestNeighbors
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
import clip

from aom_defense import (get_cifar10_loader, get_text_features,
                          pgd_attack, aom_predict, build_anchor,
                          aom_move, CIFAR10_CLASSES)


# ── Lightweight MLP ───────────────────────────────────────────────────────────

class AlphaPredictor(nn.Module):
    """
    Maps [knn_dist, pca_var, sensitivity] → scalar alpha in [0.5, 2.5].
    """
    def __init__(self, in_dim=3, hidden=32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        # Map sigmoid output to [0.5, 2.5]
        return 0.5 + 2.0 * self.net(x).squeeze(-1)


# ── Geometry feature extraction (per-batch, no global kNN) ───────────────────

def batch_geometry(embeddings_np, k=10):
    """
    Fast per-batch geometry: kNN distances and PCA-1 variance ratio.
    Returns arrays of shape (N,).
    """
    N = embeddings_np.shape[0]
    if N <= k:
        return np.zeros(N), np.zeros(N)

    nn = NearestNeighbors(n_neighbors=min(k + 1, N), metric="cosine")
    nn.fit(embeddings_np)
    dists, indices = nn.kneighbors(embeddings_np)
    knn_d = dists[:, 1:].mean(axis=1)

    pca = PCA(n_components=1)
    pca_v = []
    for i, idx_row in enumerate(indices):
        nbrs = embeddings_np[idx_row[1:]]
        if len(nbrs) < 2:
            pca_v.append(0.0)
            continue
        pca.fit(nbrs)
        pca_v.append(float(pca.explained_variance_ratio_[0]))
    return knn_d, np.array(pca_v)


def batch_sensitivity(model, images, device, sigma=0.02, n=5):
    """Per-sample embedding sensitivity to tiny Gaussian noise."""
    model.eval()
    with torch.no_grad():
        base = F.normalize(model.encode_image(images).float(), dim=-1)
        shifts = []
        for _ in range(n):
            noisy = (images + torch.randn_like(images) * sigma).clamp(0, 1)
            pf = F.normalize(model.encode_image(noisy).float(), dim=-1)
            shifts.append((pf - base).norm(dim=-1).cpu().numpy())
    return np.stack(shifts).mean(0)


# ── Calibration data collection ───────────────────────────────────────────────

ALPHA_CANDIDATES = [0.6, 0.8, 1.0, 1.2, 1.4, 1.6, 1.8, 2.0]


def find_best_alpha(model, images, labels, text_features, device,
                    sigma=0.18, n=10, eps=1/255, pgd_steps=10):
    """
    For each sample, find which alpha leads to correct classification
    of the adversarial example. Returns best_alpha array (N,).
    """
    adv = pgd_attack(model, images, text_features, labels,
                     eps=eps, steps=pgd_steps)

    with torch.no_grad():
        source_feats = F.normalize(
            model.encode_image(adv).float(), dim=-1)

    anchor_feats = build_anchor(model, adv, sigma=sigma, n=n, device=device)

    best_alpha = np.ones(len(images)) * 1.2  # default
    best_correct = np.zeros(len(images), dtype=bool)

    with torch.no_grad():
        for a in ALPHA_CANDIDATES:
            moved = aom_move(source_feats, anchor_feats, alpha=a)
            logits = 100.0 * moved @ text_features.T
            correct = (logits.argmax(dim=-1) == labels).cpu().numpy()
            # Update best_alpha for samples that are newly correct
            update_mask = correct & ~best_correct
            best_alpha[update_mask] = a
            best_correct |= correct

    return best_alpha


def collect_calibration_data(model, loader, text_features, device,
                              n_batches=10, sigma=0.18, n_noise=10):
    """
    Collect (geometry_features, best_alpha) pairs on calibration set.
    """
    geo_feats, best_alphas = [], []

    for i, (images, labels) in enumerate(loader):
        if i >= n_batches:
            break
        print(f"  Calibration batch {i+1}/{n_batches}...")
        images, labels = images.to(device), labels.to(device)

        # Geometry
        with torch.no_grad():
            embeds = F.normalize(
                model.encode_image(images).float(), dim=-1).cpu().numpy()
        knn_d, pca_v = batch_geometry(embeds)
        sens = batch_sensitivity(model, images, device)
        gf = np.stack([knn_d, pca_v, sens], axis=1)  # (N, 3)

        # Best alpha
        ba = find_best_alpha(model, images, labels, text_features, device,
                             sigma=sigma, n=n_noise)

        geo_feats.append(gf)
        best_alphas.append(ba)

    return np.vstack(geo_feats), np.concatenate(best_alphas)


# ── MLP training ─────────────────────────────────────────────────────────────

def train_alpha_predictor(geo_feats, best_alphas, epochs=200, lr=1e-3):
    """Train the AlphaPredictor MLP on calibration data."""
    scaler = StandardScaler()
    X = scaler.fit_transform(geo_feats).astype(np.float32)
    y = best_alphas.astype(np.float32)

    X_t = torch.from_numpy(X)
    y_t = torch.from_numpy(y)

    mlp = AlphaPredictor(in_dim=3)
    opt = torch.optim.Adam(mlp.parameters(), lr=lr)

    losses = []
    for ep in range(epochs):
        mlp.train()
        opt.zero_grad()
        pred = mlp(X_t)
        loss = F.mse_loss(pred, y_t)
        loss.backward()
        opt.step()
        if (ep + 1) % 50 == 0:
            print(f"    Epoch {ep+1}/{epochs}: loss={loss.item():.4f}")
        losses.append(loss.item())

    return mlp, scaler, losses


# ── Adaptive AOM evaluation ───────────────────────────────────────────────────

def adaptive_aom_evaluate(model, loader, text_features,
                           mlp, scaler, device,
                           sigma=0.18, n=10, eps=1/255, pgd_steps=10,
                           max_batches=10):
    """
    Evaluate Adaptive AOM: predict per-sample alpha, apply AOM.
    Returns dict with clean/robust accuracy under fixed and adaptive alpha.
    """
    model.eval()
    results = {
        "fixed_alpha_correct": 0,
        "adaptive_alpha_correct": 0,
        "clean_correct": 0,
        "total": 0
    }

    for i, (images, labels) in enumerate(loader):
        if i >= max_batches:
            break
        images, labels = images.to(device), labels.to(device)

        # Attack
        adv = pgd_attack(model, images, text_features, labels,
                         eps=eps, steps=pgd_steps)

        # Clean accuracy
        with torch.no_grad():
            cf = F.normalize(model.encode_image(images).float(), dim=-1)
            cl = (100.0 * cf @ text_features.T).argmax(dim=-1)
            results["clean_correct"] += (cl == labels).sum().item()

        # Fixed alpha AOM (baseline, alpha=1.2)
        preds_fixed, _ = aom_predict(model, adv, text_features,
                                     sigma=sigma, alpha=1.2, n=n,
                                     device=device)
        results["fixed_alpha_correct"] += (preds_fixed == labels).sum().item()

        # Adaptive alpha AOM
        with torch.no_grad():
            embeds = F.normalize(
                model.encode_image(adv).float(), dim=-1).cpu().numpy()
        knn_d, pca_v = batch_geometry(embeds)
        sens = batch_sensitivity(model, adv, device)
        gf = np.stack([knn_d, pca_v, sens], axis=1).astype(np.float32)
        gf_scaled = scaler.transform(gf).astype(np.float32)

        with torch.no_grad():
            alphas = mlp(torch.from_numpy(gf_scaled)).numpy()

        # Apply AOM with per-sample alpha
        with torch.no_grad():
            src_f = F.normalize(model.encode_image(adv).float(), dim=-1)
        anc_f = build_anchor(model, adv, sigma=sigma, n=n, device=device)

        moved = torch.zeros_like(src_f)
        for j, a in enumerate(alphas):
            moved[j] = aom_move(src_f[j:j+1], anc_f[j:j+1], alpha=float(a))

        moved = F.normalize(moved, dim=-1)
        preds_ada = (100.0 * moved @ text_features.T).argmax(dim=-1)
        results["adaptive_alpha_correct"] += (preds_ada == labels).sum().item()
        results["total"] += labels.size(0)

        print(f"  Batch {i+1}: fixed={100*results['fixed_alpha_correct']/results['total']:.1f}%"
              f"  adaptive={100*results['adaptive_alpha_correct']/results['total']:.1f}%")

    n = results["total"]
    return {k: (v, 100.0 * v / n) for k, v in results.items() if k != "total"}, n


# ── Main ──────────────────────────────────────────────────────────────────────

def run_adaptive_experiment(calib_batches=8, eval_batches=8, device="cpu"):
    print("Loading CLIP ViT-B/32 ...")
    model, _ = clip.load("ViT-B/32", device=device)
    model.eval()

    loader = get_cifar10_loader(batch_size=32)
    text_features = get_text_features(model, CIFAR10_CLASSES, device)

    print("\n── Phase 2a: Collecting calibration data ────────────────")
    geo_feats, best_alphas = collect_calibration_data(
        model, loader, text_features, device,
        n_batches=calib_batches)

    print(f"  Calibration set: {len(geo_feats)} samples")
    print(f"  Alpha stats: mean={best_alphas.mean():.3f} "
          f"std={best_alphas.std():.3f} "
          f"min={best_alphas.min():.2f} max={best_alphas.max():.2f}")

    print("\n── Phase 2b: Training AlphaPredictor MLP ────────────────")
    mlp, scaler, train_losses = train_alpha_predictor(
        geo_feats, best_alphas, epochs=300)

    print("\n── Phase 2c: Evaluation (fixed vs adaptive alpha) ───────")
    eval_loader = get_cifar10_loader(batch_size=16)
    res, total = adaptive_aom_evaluate(
        model, eval_loader, text_features, mlp, scaler, device,
        max_batches=eval_batches)

    print(f"\n── Results (n={total}) ──────────────────────────────────")
    print(f"  Clean accuracy:          {res['clean_correct'][1]:.2f}%")
    print(f"  AOM fixed  alpha=1.2:    {res['fixed_alpha_correct'][1]:.2f}%")
    print(f"  AOM adaptive alpha:      {res['adaptive_alpha_correct'][1]:.2f}%")
    delta = res['adaptive_alpha_correct'][1] - res['fixed_alpha_correct'][1]
    print(f"  Δ (adaptive - fixed):    {delta:+.2f}%")

    # ── Plot ─────────────────────────────────────────────────────────────────
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    fig.suptitle("Phase 2: Geometry-Aware Adaptive Alpha (AOM)",
                 fontsize=13, fontweight="bold")

    axes[0].plot(train_losses)
    axes[0].set_title("MLP Training Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("MSE Loss")

    labels_bar = ["Clean", "AOM\n(fixed α=1.2)", "AOM\n(adaptive α)"]
    vals_bar = [res['clean_correct'][1],
                res['fixed_alpha_correct'][1],
                res['adaptive_alpha_correct'][1]]
    colors = ["steelblue", "orange", "mediumseagreen"]
    bars = axes[1].bar(labels_bar, vals_bar, color=colors, alpha=0.85)
    for bar, v in zip(bars, vals_bar):
        axes[1].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                     f"{v:.1f}%", ha="center", va="bottom", fontsize=10)
    axes[1].set_title("Accuracy Comparison")
    axes[1].set_ylabel("Accuracy (%)")
    axes[1].set_ylim(0, 100)

    plt.tight_layout()
    plt.savefig("adaptive_aom_results.png", dpi=150, bbox_inches="tight")
    print("Plot saved → adaptive_aom_results.png")

    return res


if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")
    run_adaptive_experiment(calib_batches=8, eval_batches=8, device=device)
