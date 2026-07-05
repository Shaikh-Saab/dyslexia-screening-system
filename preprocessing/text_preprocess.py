"""
Text preprocessing: cleaning and tokenization for the NLP branch.

Important design note: we deliberately do NOT autocorrect spelling before
analysis — spelling errors ARE the signal for dyslexia screening. Cleaning
is limited to whitespace/encoding normalisation.
"""

from __future__ import annotations

import re
import unicodedata

MAX_TOKENS = 256  # BERT input cap for this application


def clean_text(text: str) -> str:
    """Normalise unicode, collapse whitespace, strip control characters.

    Preserves the writer's original spelling, casing and punctuation,
    since those carry the dyslexia-related signal.
    """
    text = unicodedata.normalize("NFKC", text)
    text = "".join(ch for ch in text if unicodedata.category(ch)[0] != "C" or ch in "\n\t ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def encode_text(text: str, tokenizer, max_length: int = MAX_TOKENS):
    """Tokenize cleaned text for the BERT classifier."""
    return tokenizer(
        clean_text(text),
        truncation=True,
        padding="max_length",
        max_length=max_length,
        return_tensors="pt",
    )
