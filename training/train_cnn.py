"""
Train the HandwritingCNN on the handwriting image dataset.

Usage:
    python -m training.train_cnn --data-root data/handwriting --epochs 15

Outputs:
    checkpoints/cnn_best.pt   (best validation accuracy)
    Prints accuracy / precision / recall / F1 and the confusion matrix.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from torch import nn, optim
from torch.utils.data import DataLoader

from models.cnn_model import HandwritingCNN
from training.dataset import load_image_dataset
from training.evaluate import evaluate_classifier


def main():
    parser = argparse.ArgumentParser(description="Train handwriting CNN")
    parser.add_argument("--data-root", default="data/handwriting")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--out", default="checkpoints/cnn_best.pt")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    train_ds = load_image_dataset(args.data_root, train=True)
    test_ds = load_image_dataset(args.data_root, train=False)
    print(f"Classes: {train_ds.classes} | train={len(train_ds)} test={len(test_ds)}")

    train_dl = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=2)
    test_dl = DataLoader(test_ds, batch_size=args.batch_size, num_workers=2)

    model = HandwritingCNN(num_classes=len(train_ds.classes)).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=2)

    best_acc = 0.0
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        for images, labels in train_dl:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            loss = criterion(model(images), labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * images.size(0)

        metrics = evaluate_classifier(model, test_dl, device, class_names=train_ds.classes)
        scheduler.step(metrics["accuracy"])
        print(f"Epoch {epoch:02d} | loss={running_loss/len(train_ds):.4f} | "
              f"acc={metrics['accuracy']:.4f} f1={metrics['f1']:.4f}")

        if metrics["accuracy"] > best_acc:
            best_acc = metrics["accuracy"]
            torch.save({
                "state_dict": model.state_dict(),
                "classes": train_ds.classes,
                "metrics": metrics,
            }, args.out)
            print(f"  ↳ saved new best checkpoint to {args.out}")

    print(f"Best test accuracy: {best_acc:.4f}")


if __name__ == "__main__":
    main()
