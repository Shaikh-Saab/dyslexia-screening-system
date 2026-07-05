"""
Fine-tune the BERT text classifier on labelled writing samples.

Usage:
    python -m training.train_text --train-csv data/text/train.csv \
                                  --test-csv data/text/test.csv --epochs 3

CSV format: text,label   (0 = Non-Dyslexic, 1 = Dyslexic Risk)

Tip: on limited hardware, pass --freeze-encoder to train only the head,
or run this on Google Colab with a GPU runtime (as noted in the report's
constraints section).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from torch import nn, optim
from torch.utils.data import DataLoader

from models.text_model import TextRiskClassifier, get_tokenizer
from training.dataset import TextRiskDataset
from training.evaluate import evaluate_text_classifier


def main():
    parser = argparse.ArgumentParser(description="Fine-tune BERT text classifier")
    parser.add_argument("--train-csv", default="data/text/train.csv")
    parser.add_argument("--test-csv", default="data/text/test.csv")
    parser.add_argument("--model-name", default="bert-base-uncased")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--freeze-encoder", action="store_true")
    parser.add_argument("--out", default="checkpoints/text_best.pt")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    tokenizer = get_tokenizer(args.model_name)
    train_ds = TextRiskDataset(args.train_csv, tokenizer)
    test_ds = TextRiskDataset(args.test_csv, tokenizer)
    train_dl = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    test_dl = DataLoader(test_ds, batch_size=args.batch_size)

    model = TextRiskClassifier(args.model_name, freeze_encoder=args.freeze_encoder).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=args.lr)

    best_f1 = 0.0
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        for batch in train_dl:
            input_ids = batch["input_ids"].to(device)
            mask = batch["attention_mask"].to(device)
            labels = batch["label"].to(device)

            optimizer.zero_grad()
            loss = criterion(model(input_ids, mask), labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * labels.size(0)

        metrics = evaluate_text_classifier(model, test_dl, device)
        print(f"Epoch {epoch} | loss={running_loss/len(train_ds):.4f} | "
              f"acc={metrics['accuracy']:.4f} f1={metrics['f1']:.4f}")

        if metrics["f1"] > best_f1:
            best_f1 = metrics["f1"]
            torch.save({"state_dict": model.state_dict(),
                        "model_name": args.model_name,
                        "metrics": metrics}, args.out)
            print(f"  ↳ saved new best checkpoint to {args.out}")

    print(f"Best test F1: {best_f1:.4f}")


if __name__ == "__main__":
    main()
