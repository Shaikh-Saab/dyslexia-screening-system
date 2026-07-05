"""
Transformer-based (BERT) text analysis model for dyslexia risk screening.

Analyses written text for linguistic indicators associated with dyslexia:
  - phonological spelling errors (e.g. "becos" for "because")
  - letter transpositions within words ("form" vs "from")
  - b/d, p/q substitutions in typed transcriptions of handwriting
  - atypical sentence structure

Two components:
  1. `TextRiskClassifier`  — fine-tunable BERT with a classification head.
  2. `LinguisticFeatureExtractor` — hand-crafted, interpretable features
     (spelling error rate, reversal-pair substitutions, transpositions)
     that supplement BERT and make the system's output explainable to
     teachers and parents.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, asdict

import torch
import torch.nn as nn

try:
    from transformers import AutoModel, AutoTokenizer
    _HAS_TRANSFORMERS = True
except ImportError:  # allow the rest of the package to work without transformers
    _HAS_TRANSFORMERS = False

try:
    from spellchecker import SpellChecker
    _HAS_SPELLCHECKER = True
except ImportError:
    _HAS_SPELLCHECKER = False


DEFAULT_BERT = "bert-base-uncased"

# Letter pairs commonly reversed/confused by dyslexic writers
REVERSAL_PAIRS = [("b", "d"), ("p", "q"), ("m", "w"), ("n", "u")]


class TextRiskClassifier(nn.Module):
    """BERT encoder + linear head for binary dyslexia-risk classification."""

    def __init__(self, model_name: str = DEFAULT_BERT, num_classes: int = 2,
                 dropout: float = 0.2, freeze_encoder: bool = False):
        super().__init__()
        if not _HAS_TRANSFORMERS:
            raise ImportError("Install transformers: pip install transformers")

        self.encoder = AutoModel.from_pretrained(model_name)
        hidden = self.encoder.config.hidden_size  # 768 for bert-base
        self.embedding_dim = hidden

        if freeze_encoder:
            for p in self.encoder.parameters():
                p.requires_grad = False

        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden, num_classes)

    def extract_features(self, input_ids, attention_mask) -> torch.Tensor:
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        return out.last_hidden_state[:, 0]  # [CLS] token embedding

    def forward(self, input_ids, attention_mask) -> torch.Tensor:
        cls = self.extract_features(input_ids, attention_mask)
        return self.classifier(self.dropout(cls))


def get_tokenizer(model_name: str = DEFAULT_BERT):
    if not _HAS_TRANSFORMERS:
        raise ImportError("Install transformers: pip install transformers")
    return AutoTokenizer.from_pretrained(model_name)


@dataclass
class LinguisticFeatures:
    """Interpretable text statistics reported alongside the model output."""
    word_count: int
    misspelled_count: int
    spelling_error_rate: float
    reversal_substitutions: int
    transposition_count: int
    avg_word_length: float
    flagged_words: list

    def to_dict(self) -> dict:
        return asdict(self)


class LinguisticFeatureExtractor:
    """Rule-based features that make the screening result explainable."""

    def __init__(self):
        self.spell = SpellChecker() if _HAS_SPELLCHECKER else None

    @staticmethod
    def _tokenize(text: str) -> list[str]:
        return re.findall(r"[a-zA-Z']+", text.lower())

    @staticmethod
    def _is_transposition(word: str, candidate: str) -> bool:
        """True if `word` equals `candidate` with two adjacent letters swapped."""
        if len(word) != len(candidate):
            return False
        diffs = [i for i in range(len(word)) if word[i] != candidate[i]]
        return (len(diffs) == 2 and diffs[1] == diffs[0] + 1
                and word[diffs[0]] == candidate[diffs[1]]
                and word[diffs[1]] == candidate[diffs[0]])

    def _is_reversal_substitution(self, word: str, candidate: str) -> bool:
        """True if `word` equals `candidate` after swapping a reversal pair (b/d, p/q...)."""
        if len(word) != len(candidate):
            return False
        for a, b in REVERSAL_PAIRS:
            fixed = word.replace(a, "\0").replace(b, a).replace("\0", b)
            if fixed == candidate:
                return True
        return False

    def extract(self, text: str) -> LinguisticFeatures:
        words = self._tokenize(text)
        n = len(words)
        if n == 0:
            return LinguisticFeatures(0, 0, 0.0, 0, 0, 0.0, [])

        misspelled, reversals, transpositions, flagged = 0, 0, 0, []

        if self.spell is not None:
            unknown = self.spell.unknown(words)
            for w in words:
                if w in unknown:
                    misspelled += 1
                    correction = self.spell.correction(w)
                    if correction and correction != w:
                        flagged.append({"word": w, "suggestion": correction})
                        if self._is_reversal_substitution(w, correction):
                            reversals += 1
                        elif self._is_transposition(w, correction):
                            transpositions += 1

        return LinguisticFeatures(
            word_count=n,
            misspelled_count=misspelled,
            spelling_error_rate=round(misspelled / n, 4),
            reversal_substitutions=reversals,
            transposition_count=transpositions,
            avg_word_length=round(sum(len(w) for w in words) / n, 2),
            flagged_words=flagged[:20],
        )


if __name__ == "__main__":
    extractor = LinguisticFeatureExtractor()
    sample = "The bog ran to the park. I like to play with my freind and my bady sister."
    print(extractor.extract(sample).to_dict())
