"""
aom_defense.py
==============
Implements the Anchor-guided One-step linear Movement (AOM) defense from:
  "On the Zero-shot Adversarial Robustness of Vision-Language Models:
   A Truly Zero-shot and Training-free Approach" (CVPR 2025)
   Tong et al., Sun Yat-sen University

Since the official code is not yet released, this is a faithful
re-implementation based on the paper's method (Section 3.2).

Key hyperparameters (from paper, Section 4.1):
  sigma = 0.18   (Gaussian noise std)
  alpha = 1.2    (interpolation weight; >1 overshoots past anchor)
  n     = 10     (number of noisy copies to average into anchor)
"""

import torch
import torch.nn.functional as F
import clip
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import numpy as np


# ── PGD Attack ──────────────────────────────────────────────────────────────

def pgd_attack(model, images, text_features, labels,
               eps=1/255, alpha_pgd=0.5/255, steps=10):
    """
    Standard PGD-10 attack targeting CLIP's cosine-similarity classifier.
    Maximises cross-entropy loss in the image-feature space.
    """
    images = images.clone().detach()
    adv = images.clone().detach()
    adv = adv + torch.zeros_like(adv).uniform_(-eps, eps)
    adv = adv.clamp(0, 1)

    for _ in range(steps):
        adv.requires_grad_(True)
        img_feats = model.encode_image(adv)
        img_feats = F.normalize(img_feats.float(), dim=-1)
        logits = 100.0 * img_feats @ text_features.T
        loss = F.cross_entropy(logits, labels)
        grad = torch.autograd.grad(loss, adv)[0]
        adv = adv.detach() + alpha_pgd * grad.sign()
        delta = (adv - images).clamp(-eps, eps)
        adv = (images + delta).clamp(0, 1).detach()

    return adv


# ── AOM Core ─────────────────────────────────────────────────────────────────

def build_anchor(model, source_imgs, sigma=0.18, n=10, device="cpu"):
    """
    Construct anchor features by averaging n noisy copies of source_imgs.
    Equation (4) and (5) from the paper.
    """
    model.eval()
    accumulated = None
    with torch.no_grad():
        for _ in range(n):
            noise = torch.randn_like(source_imgs) * sigma
            noisy = (source_imgs + noise).clamp(0, 1)
            feats = model.encode_image(noisy).float()
            feats = F.normalize(feats, dim=-1)
            if accumulated is None:
                accumulated = feats
            else:
                accumulated = accumulated + feats
    return F.normalize(accumulated / n, dim=-1)


def aom_move(source_feats, anchor_feats, alpha=1.2):
    """
    One-step linear interpolation in embedding space.
    Equation (6) from the paper.
      f_moved = (1 - alpha) * f_source + alpha * f_anchor
    alpha > 1 overshoots the anchor (paper finds 1.2 is optimal).
    """
    moved = (1 - alpha) * source_feats + alpha * anchor_feats
    return F.normalize(moved, dim=-1)


def aom_predict(model, images, text_features,
                sigma=0.18, alpha=1.2, n=10, device="cpu"):
    """
    Full AOM pipeline:
      1. Encode source (possibly adversarial) image → source_feats
      2. Build anchor via Gaussian noise averaging
      3. Move source_feats toward anchor
      4. Classify with cosine similarity against text_features
    """
    model.eval()
    with torch.no_grad():
        source_feats = F.normalize(model.encode_image(images).float(), dim=-1)

    anchor_feats = build_anchor(model, images, sigma=sigma, n=n, device=device)

    moved_feats = aom_move(source_feats, anchor_feats, alpha=alpha)

    logits = 100.0 * moved_feats @ text_features.T
    preds = logits.argmax(dim=-1)
    return preds, moved_feats


# ── Dataset + text features ──────────────────────────────────────────────────

CIFAR10_CLASSES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck"
]


def get_text_features(model, class_names, device):
    """Encode class-name text prompts (CLIP zero-shot style)."""
    prompts = [f"a photo of a {c}" for c in class_names]
    tokens = clip.tokenize(prompts).to(device)
    with torch.no_grad():
        text_feats = model.encode_text(tokens).float()
    return F.normalize(text_feats, dim=-1)


def get_cifar10_loader(batch_size=64, split="test"):
    """Return a CIFAR-10 DataLoader with CLIP-compatible preprocessing."""
    transform = transforms.Compose([
        transforms.Resize(224),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
    ])
    train = (split == "train")
    dataset = datasets.CIFAR10(root="./data", train=train,
                               download=True, transform=transform)
    return DataLoader(dataset, batch_size=batch_size,
                      shuffle=False, num_workers=2)


# ── Evaluation loop ───────────────────────────────────────────────────────────

def evaluate(model, loader, text_features, device,
             attack=False, eps=1/255, pgd_steps=10,
             use_aom=False, sigma=0.18, alpha=1.2, n=10,
             max_batches=None):
    """
    Evaluate accuracy.  Returns (correct, total, accuracy_pct).
    attack=True  → run PGD first
    use_aom=True → apply AOM defense before classification
    """
    model.eval()
    correct = total = 0

    for batch_idx, (images, labels) in enumerate(loader):
        if max_batches and batch_idx >= max_batches:
            break
        images, labels = images.to(device), labels.to(device)

        if attack:
            images = pgd_attack(model, images, text_features,
                                labels, eps=eps, steps=pgd_steps)

        if use_aom:
            preds, _ = aom_predict(model, images, text_features,
                                   sigma=sigma, alpha=alpha, n=n, device=device)
        else:
            with torch.no_grad():
                feats = F.normalize(model.encode_image(images).float(), dim=-1)
                logits = 100.0 * feats @ text_features.T
                preds = logits.argmax(dim=-1)

        correct += (preds == labels).sum().item()
        total += labels.size(0)
        if batch_idx % 5 == 0:
            print(f"  Batch {batch_idx+1}: running acc = "
                  f"{100*correct/total:.1f}%")

    acc = 100.0 * correct / total
    return correct, total, acc
