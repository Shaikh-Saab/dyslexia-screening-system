"""
Evaluation utilities — accuracy, precision, recall, F1-score, and confusion
matrix, exactly as specified in the report's final objective.
"""

from __future__ import annotations

import torch
from sklearn.metrics import (accuracy_score, confusion_matrix,
                             precision_recall_fscore_support)


def _compute(all_labels, all_preds, class_names=None) -> dict:
    precision, recall, f1, _ = precision_recall_fscore_support(
        all_labels, all_preds, average="weighted", zero_division=0
    )
    return {
        "accuracy": accuracy_score(all_labels, all_preds),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "confusion_matrix": confusion_matrix(all_labels, all_preds).tolist(),
        "classes": class_names,
    }


@torch.no_grad()
def evaluate_classifier(model, dataloader, device, class_names=None) -> dict:
    """Evaluate an image classifier (batches of (images, labels))."""
    model.eval()
    all_preds, all_labels = [], []
    for images, labels in dataloader:
        logits = model(images.to(device))
        all_preds.extend(logits.argmax(dim=1).cpu().tolist())
        all_labels.extend(labels.tolist())
    return _compute(all_labels, all_preds, class_names)


@torch.no_grad()
def evaluate_text_classifier(model, dataloader, device) -> dict:
    """Evaluate the BERT classifier (dict batches)."""
    model.eval()
    all_preds, all_labels = [], []
    for batch in dataloader:
        logits = model(batch["input_ids"].to(device),
                       batch["attention_mask"].to(device))
        all_preds.extend(logits.argmax(dim=1).cpu().tolist())
        all_labels.extend(batch["label"].tolist())
    return _compute(all_labels, all_preds, ["Non-Dyslexic", "Dyslexic Risk"])


def print_report(metrics: dict) -> None:
    print(f"Accuracy : {metrics['accuracy']:.4f}")
    print(f"Precision: {metrics['precision']:.4f}")
    print(f"Recall   : {metrics['recall']:.4f}")
    print(f"F1-score : {metrics['f1']:.4f}")
    print("Confusion matrix:")
    for row in metrics["confusion_matrix"]:
        print("  ", row)
