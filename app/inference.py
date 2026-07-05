"""
Inference service: loads trained checkpoints (if available) and produces
a screening result from a handwriting image and/or written text.

Graceful degradation:
  - If a checkpoint is missing, that branch runs in "untrained" mode and
    the API reports it, so the web app still works end-to-end during
    development before training is complete.
  - Text analysis always includes interpretable linguistic features
    (spelling error rate, reversal substitutions, transpositions) so the
    result is explainable to teachers/parents even without the BERT model.
"""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn.functional as F

from models.cnn_model import HandwritingCNN
from models.fusion import LateFusion, CLASS_NAMES
from models.text_model import LinguisticFeatureExtractor
from preprocessing.image_preprocess import preprocess_image_bytes
from preprocessing.text_preprocess import clean_text

CHECKPOINT_DIR = Path("checkpoints")
CNN_CKPT = CHECKPOINT_DIR / "cnn_best.pt"
TEXT_CKPT = CHECKPOINT_DIR / "text_best.pt"

DISCLAIMER = (
    "This result is a preliminary screening indicator only. It is NOT a "
    "medical or clinical diagnosis. Only a qualified professional can "
    "formally diagnose dyslexia. If risk indicators are shown, please "
    "consult an educational psychologist for a formal assessment."
)


class ScreeningService:
    def __init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.fusion = LateFusion(image_weight=0.6, text_weight=0.4)
        self.feature_extractor = LinguisticFeatureExtractor()

        # ---- CNN branch ----
        self.cnn = None
        self.cnn_classes = None
        if CNN_CKPT.exists():
            ckpt = torch.load(CNN_CKPT, map_location=self.device)
            self.cnn_classes = ckpt.get("classes", CLASS_NAMES)
            self.cnn = HandwritingCNN(num_classes=len(self.cnn_classes))
            self.cnn.load_state_dict(ckpt["state_dict"])
            self.cnn.to(self.device).eval()

        # ---- Text (BERT) branch — loaded lazily because it's heavy ----
        self.text_model = None
        self.tokenizer = None
        if TEXT_CKPT.exists():
            try:
                from models.text_model import TextRiskClassifier, get_tokenizer
                ckpt = torch.load(TEXT_CKPT, map_location=self.device)
                name = ckpt.get("model_name", "bert-base-uncased")
                self.text_model = TextRiskClassifier(name)
                self.text_model.load_state_dict(ckpt["state_dict"])
                self.text_model.to(self.device).eval()
                self.tokenizer = get_tokenizer(name)
            except Exception as exc:  # pragma: no cover
                print(f"[warn] Could not load text model: {exc}")

    # ------------------------------------------------------------------
    @torch.no_grad()
    def _image_probs(self, image_bytes: bytes):
        if self.cnn is None:
            return None, {"status": "untrained", "note": "Train the CNN (training/train_cnn.py) to enable handwriting analysis."}
        tensor = preprocess_image_bytes(image_bytes).to(self.device)
        probs = F.softmax(self.cnn(tensor), dim=1)
        # Map multi-class checkpoints (e.g. normal/reversal/corrected) to binary risk
        if probs.shape[1] != 2:
            risk_idx = [i for i, c in enumerate(self.cnn_classes)
                        if "reversal" in c.lower() or "dyslex" in c.lower()]
            risk = probs[:, risk_idx].sum(dim=1, keepdim=True) if risk_idx else probs[:, :1]
            probs = torch.cat([1 - risk, risk], dim=1)
        detail = {"status": "ok",
                  "risk_probability": round(float(probs[0, 1]), 4)}
        return probs, detail

    @torch.no_grad()
    def _text_probs(self, text: str):
        features = self.feature_extractor.extract(clean_text(text)).to_dict()
        if self.text_model is None or self.tokenizer is None:
            # Heuristic fallback so the pipeline works before BERT training:
            # scale spelling error rate + reversal/transposition counts.
            rate = features["spelling_error_rate"]
            bonus = 0.1 * (features["reversal_substitutions"] + features["transposition_count"])
            risk = max(0.0, min(1.0, rate * 2.5 + bonus))
            probs = torch.tensor([[1 - risk, risk]])
            features["status"] = "heuristic (BERT model not trained yet)"
            return probs, features

        enc = self.tokenizer(clean_text(text), truncation=True, padding="max_length",
                             max_length=256, return_tensors="pt")
        logits = self.text_model(enc["input_ids"].to(self.device),
                                 enc["attention_mask"].to(self.device))
        probs = F.softmax(logits, dim=1).cpu()
        features["status"] = "ok"
        features["risk_probability"] = round(float(probs[0, 1]), 4)
        return probs, features

    # ------------------------------------------------------------------
    def screen(self, image_bytes: bytes | None = None, text: str | None = None) -> dict:
        if not image_bytes and not (text and text.strip()):
            raise ValueError("Provide a handwriting image, a text sample, or both.")

        image_probs, image_detail = (None, None)
        text_probs, text_detail = (None, None)

        if image_bytes:
            image_probs, image_detail = self._image_probs(image_bytes)
        if text and text.strip():
            text_probs, text_detail = self._text_probs(text)

        fused = self.fusion.combine(image_probs, text_probs)
        decision = self.fusion.decide(fused)[0]

        return {
            "label": decision["label"],
            "risk_probability": decision["risk_probability"],
            "handwriting_analysis": image_detail,
            "text_analysis": text_detail,
            "disclaimer": DISCLAIMER,
        }
