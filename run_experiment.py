"""
run_experiment.py
=================
Master script — runs all three experiments and saves a combined figure
suitable for a presentation.

Experiments:
  E1. Alpha sweep (reproduce Fig 5b from AOM paper on CIFAR-10)
  E2. Phase 1 — geometry correlation analysis
  E3. Phase 2 — adaptive alpha vs fixed alpha accuracy

Usage:
  python run_experiment.py [--device cpu|cuda] [--fast]

  --fast  uses fewer batches for a quick smoke-test (~5 min on CPU)
"""

import argparse
import torch
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import clip

from aom_defense import (get_cifar10_loader, get_text_features,
                          pgd_attack, aom_predict, evaluate,
                          CIFAR10_CLASSES)
from geometry_analysis import run_geometry_analysis
from adaptive_aom import run_adaptive_experiment


# ── E1: Alpha sweep ───────────────────────────────────────────────────────────

def alpha_sweep(model, loader, text_features, device,
                alphas=None, sigma=0.18, n=10,
                max_batches=8, eps=1/255, pgd_steps=10):
    """
    Evaluate robust and clean accuracy for different alpha values.
    Reproduces the ablation in Fig 5(b) of the paper.
    """
    if alphas is None:
        alphas = [0.0, 0.4, 0.8, 1.0, 1.2, 1.4, 1.6, 2.0, 2.4]

    robust_accs, clean_accs = [], []

    for alpha in alphas:
        rob_c = rob_t = cln_c = cln_t = 0
        for i, (images, labels) in enumerate(loader):
            if i >= max_batches:
                break
            images, labels = images.to(device), labels.to(device)

            # Clean accuracy with AOM
            preds_c, _ = aom_predict(model, images, text_features,
                                     sigma=sigma, alpha=alpha, n=n,
                                     device=device)
            cln_c += (preds_c == labels).sum().item()
            cln_t += labels.size(0)

            # Robust accuracy with AOM
            adv = pgd_attack(model, images, text_features, labels,
                             eps=eps, steps=pgd_steps)
            preds_r, _ = aom_predict(model, adv, text_features,
                                     sigma=sigma, alpha=alpha, n=n,
                                     device=device)
            rob_c += (preds_r == labels).sum().item()
            rob_t += labels.size(0)

        robust_accs.append(100.0 * rob_c / rob_t)
        clean_accs.append(100.0 * cln_c / cln_t)
        print(f"  alpha={alpha:.1f}: clean={clean_accs[-1]:.1f}%  "
              f"robust={robust_accs[-1]:.1f}%")

    return alphas, clean_accs, robust_accs


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--fast", action="store_true",
                        help="Use fewer batches for quick test")
    args = parser.parse_args()

    device = args.device
    if device == "cuda" and not torch.cuda.is_available():
        print("CUDA not available, falling back to CPU")
        device = "cpu"

    # Batch counts
    if args.fast:
        n_sweep = 4
        n_geo   = 6
        n_calib = 5
        n_eval  = 5
    else:
        n_sweep = 10
        n_geo   = 15
        n_calib = 10
        n_eval  = 10

    print("=" * 60)
    print("Loading CLIP ViT-B/32 ...")
    print("=" * 60)
    model, _ = clip.load("ViT-B/32", device=device)
    model.eval()
    loader = get_cifar10_loader(batch_size=32)
    text_features = get_text_features(model, CIFAR10_CLASSES, device)

    # ── E1: Alpha sweep ───────────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("E1: Alpha Sweep (reproducing paper Fig 5b on CIFAR-10)")
    print("=" * 60)
    alphas = [0.0, 0.4, 0.6, 0.8, 1.0, 1.2, 1.4, 1.6, 1.8, 2.0, 2.4]
    alpha_vals, clean_a, robust_a = alpha_sweep(
        model, loader, text_features, device,
        alphas=alphas, max_batches=n_sweep)

    # Baseline (no AOM)
    print("\nComputing baseline (no AOM) ...")
    base_clean = base_rob = b_tot = 0
    for i, (images, labels) in enumerate(loader):
        if i >= n_sweep:
            break
        images, labels = images.to(device), labels.to(device)
        with torch.no_grad():
            f = F.normalize(model.encode_image(images).float(), dim=-1)
            base_clean += (f @ text_features.T * 100).argmax(-1).eq(labels).sum().item()
        adv = pgd_attack(model, images, text_features, labels)
        with torch.no_grad():
            fa = F.normalize(model.encode_image(adv).float(), dim=-1)
            base_rob += (fa @ text_features.T * 100).argmax(-1).eq(labels).sum().item()
        b_tot += labels.size(0)
    base_clean_acc = 100.0 * base_clean / b_tot
    base_rob_acc   = 100.0 * base_rob   / b_tot
    print(f"Baseline: clean={base_clean_acc:.1f}%  robust={base_rob_acc:.1f}%")

    # ── E2: Geometry analysis ─────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("E2: Geometry Analysis of Embedding Vulnerability")
    print("=" * 60)
    geo_results = run_geometry_analysis(n_batches=n_geo, device=device)

    # ── E3: Adaptive alpha ────────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("E3: Adaptive Alpha Experiment")
    print("=" * 60)
    ada_results = run_adaptive_experiment(
        calib_batches=n_calib, eval_batches=n_eval, device=device)

    # ── Combined presentation figure ──────────────────────────────────────────
    fig = plt.figure(figsize=(18, 10))
    fig.suptitle(
        "Geometry-Aware Analysis and Adaptive Defense for Zero-Shot "
        "Adversarial Robustness in Vision-Language Models",
        fontsize=14, fontweight="bold", y=1.01)

    gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.45, wspace=0.35)

    # Row 0, Col 0-1: Alpha sweep
    ax0 = fig.add_subplot(gs[0, 0:2])
    ax0.plot(alpha_vals, robust_a, "o-", color="tomato",
             label="Robust (AOM)", linewidth=2)
    ax0.plot(alpha_vals, clean_a,  "s--", color="steelblue",
             label="Clean (AOM)", linewidth=2)
    ax0.axhline(base_rob_acc,   color="tomato",   linestyle=":", alpha=0.6,
                label=f"Baseline robust ({base_rob_acc:.1f}%)")
    ax0.axhline(base_clean_acc, color="steelblue", linestyle=":", alpha=0.6,
                label=f"Baseline clean ({base_clean_acc:.1f}%)")
    best_idx = int(np.argmax(robust_a))
    ax0.axvline(alpha_vals[best_idx], color="gray", linestyle="--", alpha=0.7,
                label=f"Best α={alpha_vals[best_idx]}")
    ax0.set_title("E1: AOM Alpha Sweep (CIFAR-10, PGD-10)", fontweight="bold")
    ax0.set_xlabel("Alpha (α)")
    ax0.set_ylabel("Accuracy (%)")
    ax0.legend(fontsize=8)
    ax0.grid(alpha=0.3)

    # Row 0, Col 2: Adaptive vs Fixed bar chart
    ax1 = fig.add_subplot(gs[0, 2])
    bar_labels = ["CLIP\n(no defense)", "AOM\n(fixed α=1.2)",
                  "AOM\n(adaptive α)"]
    bar_vals = [base_rob_acc,
                ada_results['fixed_alpha_correct'][1],
                ada_results['adaptive_alpha_correct'][1]]
    bar_cols = ["salmon", "orange", "mediumseagreen"]
    b = ax1.bar(bar_labels, bar_vals, color=bar_cols, alpha=0.85)
    for bar, v in zip(b, bar_vals):
        ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                 f"{v:.1f}%", ha="center", va="bottom", fontsize=9)
    ax1.set_title("E3: Fixed vs Adaptive α\n(Robust Accuracy)", fontweight="bold")
    ax1.set_ylabel("Robust Accuracy (%)")
    ax1.set_ylim(0, max(bar_vals) * 1.25)
    ax1.grid(axis="y", alpha=0.3)

    # Row 1: Geometry plots
    geo_emb   = geo_results["embeddings"]
    geo_vuln  = geo_results["vulnerability"]
    geo_mask  = geo_results["clean_mask"]
    knn_dist  = geo_results["knn_dist"]
    pca_var   = geo_results["pca_var"]

    knn_c = knn_dist[geo_mask]
    pca_c = pca_var[geo_mask]
    vuln_c = geo_vuln[geo_mask]

    ax2 = fig.add_subplot(gs[1, 0])
    ax2.hist(knn_c[vuln_c == 1], bins=25, alpha=0.7,
             color="tomato", label="Vulnerable", density=True)
    ax2.hist(knn_c[vuln_c == 0], bins=25, alpha=0.7,
             color="steelblue", label="Robust", density=True)
    sp_knn = geo_results["correlations"]["knn_spearman"]
    ax2.set_title(f"E2: kNN Distance vs Vulnerability\n"
                  f"Spearman r={sp_knn[0]:.3f}", fontweight="bold")
    ax2.set_xlabel("Mean kNN cosine distance")
    ax2.set_ylabel("Density")
    ax2.legend(fontsize=8)

    ax3 = fig.add_subplot(gs[1, 1])
    ax3.hist(pca_c[vuln_c == 1], bins=25, alpha=0.7,
             color="tomato", label="Vulnerable", density=True)
    ax3.hist(pca_c[vuln_c == 0], bins=25, alpha=0.7,
             color="steelblue", label="Robust", density=True)
    sp_pca = geo_results["correlations"]["pca_spearman"]
    ax3.set_title(f"E2: PCA Variance vs Vulnerability\n"
                  f"Spearman r={sp_pca[0]:.3f}", fontweight="bold")
    ax3.set_xlabel("PC1 explained variance ratio")
    ax3.set_ylabel("Density")
    ax3.legend(fontsize=8)

    ax4 = fig.add_subplot(gs[1, 2])
    ax4.bar(["kNN dist", "PCA var"],
            [abs(sp_knn[0]), abs(sp_pca[0])],
            color=["coral", "cornflowerblue"], alpha=0.85)
    ax4.set_title("E2: |Spearman Correlation|\nGeometry ↔ Vulnerability",
                  fontweight="bold")
    ax4.set_ylabel("|Spearman r|")
    ax4.set_ylim(0, 0.5)
    ax4.grid(axis="y", alpha=0.3)

    plt.savefig("final_results.png", dpi=150, bbox_inches="tight")
    print("\n" + "=" * 60)
    print("DONE — combined figure saved to:  final_results.png")
    print("Individual figures:")
    print("  geometry_analysis.png")
    print("  adaptive_aom_results.png")
    print("=" * 60)


if __name__ == "__main__":
    main()
