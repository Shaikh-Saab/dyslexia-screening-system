"""
Fusion model: combines handwriting (CNN) and text (BERT) analysis into a
single binary classifier — Dyslexic Risk vs Non-Dyslexic.

Two fusion strategies are provided:

1. `LateFusion` (default, simple and robust):
   Weighted average of the probability outputs of the two branches.
   Works even when only one modality is provided (handwriting-only or
   text-only submissions), which matches real classroom usage.

2. `FeatureFusion` (learned):
   Concatenates the CNN embedding (128-d) and BERT [CLS] embedding (768-d)
   and trains a small MLP head. Requires paired image+text training data.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

CLASS_NAMES = ["Non-Dyslexic", "Dyslexic Risk"]


class LateFusion:
    """Probability-level fusion. No training required beyond the branches."""

    def __init__(self, image_weight: float = 0.6, text_weight: float = 0.4):
        total = image_weight + text_weight
        self.image_weight = image_weight / total
        self.text_weight = text_weight / total

    def combine(self,
                image_probs: torch.Tensor | None,
                text_probs: torch.Tensor | None) -> torch.Tensor:
        """
        Each input is a (batch, 2) probability tensor or None if that
        modality was not submitted. At least one must be provided.
        """
        if image_probs is None and text_probs is None:
            raise ValueError("At least one modality (image or text) is required.")
        if image_probs is None:
            return text_probs
        if text_probs is None:
            return image_probs
        return self.image_weight * image_probs + self.text_weight * text_probs

    @staticmethod
    def decide(probs: torch.Tensor, threshold: float = 0.5) -> list[dict]:
        """Turn fused probabilities into labelled results."""
        results = []
        for row in probs:
            risk = float(row[1])
            results.append({
                "label": CLASS_NAMES[1] if risk >= threshold else CLASS_NAMES[0],
                "risk_probability": round(risk, 4),
            })
        return results


class FeatureFusion(nn.Module):
    """Learned fusion head over concatenated CNN + BERT embeddings."""

    def __init__(self, image_dim: int = 128, text_dim: int = 768,
                 hidden: int = 128, num_classes: int = 2, dropout: float = 0.3):
        super().__init__()
        self.head = nn.Sequential(
            nn.Linear(image_dim + text_dim, hidden),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden, num_classes),
        )

    def forward(self, image_emb: torch.Tensor, text_emb: torch.Tensor) -> torch.Tensor:
        return self.head(torch.cat([image_emb, text_emb], dim=1))

    @torch.no_grad()
    def predict_proba(self, image_emb, text_emb) -> torch.Tensor:
        self.eval()
        return F.softmax(self.forward(image_emb, text_emb), dim=1)
