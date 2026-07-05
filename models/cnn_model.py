"""
CNN model for dyslexia-related handwriting pattern analysis.

Detects visual indicators associated with dyslexia in handwriting images:
  - letter reversals (b/d, p/q)
  - inconsistent letter spacing
  - irregular baseline alignment
  - distorted letter formation

The network takes a greyscale handwriting image (1 x 64 x 64 by default)
and outputs class logits. It can be used in two modes:
  1. Character-level classification (e.g. Normal / Reversal / Corrected,
     as in the Kaggle dyslexia handwriting dataset used by Isa et al., 2019)
  2. Binary risk classification (Dyslexic Risk / Non-Dyslexic)

It also exposes `extract_features()` so the fusion model can consume the
penultimate embedding instead of the final logits.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class HandwritingCNN(nn.Module):
    """Lightweight CNN suitable for CPU / Google Colab training."""

    def __init__(self, num_classes: int = 2, in_channels: int = 1, dropout: float = 0.3):
        super().__init__()

        self.features = nn.Sequential(
            # Block 1: 64x64 -> 32x32
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            # Block 2: 32x32 -> 16x16
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            # Block 3: 16x16 -> 8x8
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
        )

        self.embedding_dim = 128
        self.global_pool = nn.AdaptiveAvgPool2d(1)  # -> 128 x 1 x 1

        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(self.embedding_dim, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(64, num_classes),
        )

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        """Return the 128-d embedding used by the fusion model."""
        x = self.features(x)
        x = self.global_pool(x)
        return torch.flatten(x, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        emb = self.extract_features(x)
        return self.classifier(emb)

    @torch.no_grad()
    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        self.eval()
        return F.softmax(self.forward(x), dim=1)


if __name__ == "__main__":
    # Quick sanity check
    model = HandwritingCNN(num_classes=2)
    dummy = torch.randn(4, 1, 64, 64)
    out = model(dummy)
    print("Logits shape:", out.shape)           # (4, 2)
    print("Embedding shape:", model.extract_features(dummy).shape)  # (4, 128)
