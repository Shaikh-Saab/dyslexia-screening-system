"""
Dataset utilities.

Handwriting images are expected in an ImageFolder layout:

    data/handwriting/
        train/
            normal/      *.png|*.jpg   (Non-Dyslexic indicators)
            reversal/    *.png|*.jpg   (Dyslexic-risk indicators)
        test/
            normal/
            reversal/

A popular public source matching this project is the Kaggle
"Dyslexia Handwriting Dataset" (based on NIST Special Database 19 +
dyslexic samples, as used by Isa et al., 2019). See data/README.md.

Text samples are expected as a CSV with columns: text,label
(label: 0 = Non-Dyslexic, 1 = Dyslexic Risk).
"""

from __future__ import annotations

import csv
from pathlib import Path

import torch
from torch.utils.data import Dataset
from torchvision import datasets

from preprocessing.image_preprocess import build_transform
from preprocessing.text_preprocess import clean_text


def load_image_dataset(root: str, train: bool = True):
    """ImageFolder dataset with the project's preprocessing pipeline."""
    split = "train" if train else "test"
    path = Path(root) / split
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. See data/README.md for how to download/arrange the dataset."
        )
    return datasets.ImageFolder(str(path), transform=build_transform(train=train))


class TextRiskDataset(Dataset):
    """CSV-backed text dataset for the BERT branch."""

    def __init__(self, csv_path: str, tokenizer, max_length: int = 256):
        self.samples: list[tuple[str, int]] = []
        with open(csv_path, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                self.samples.append((clean_text(row["text"]), int(row["label"])))
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        text, label = self.samples[idx]
        enc = self.tokenizer(
            text,
            truncation=True,
            padding="max_length",
            max_length=self.max_length,
            return_tensors="pt",
        )
        return {
            "input_ids": enc["input_ids"].squeeze(0),
            "attention_mask": enc["attention_mask"].squeeze(0),
            "label": torch.tensor(label, dtype=torch.long),
        }
