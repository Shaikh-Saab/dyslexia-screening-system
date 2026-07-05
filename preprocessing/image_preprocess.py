"""
Image preprocessing for handwriting samples, as specified in the report:
  1. Resize to a uniform size (default 64x64)
  2. Convert to greyscale (colour adds no diagnostic value)
  3. Normalise pixel intensities to a consistent range
Reference: Shorten & Khoshgoftaar (2019) on preprocessing/augmentation.
"""

from __future__ import annotations

import io

import torch
from PIL import Image
from torchvision import transforms

IMAGE_SIZE = 64

# Statistics computed for greyscale handwriting; standard normalisation.
NORM_MEAN = [0.5]
NORM_STD = [0.5]


def build_transform(train: bool = False, image_size: int = IMAGE_SIZE):
    """Return a torchvision transform pipeline.

    Training adds light augmentation (small rotations / translations) to
    improve robustness to handwriting variability. NOTE: horizontal flips
    are intentionally EXCLUDED — flipping would turn a 'b' into a 'd' and
    corrupt the very labels (letter reversals) the model must learn.
    """
    steps = [
        transforms.Grayscale(num_output_channels=1),
        transforms.Resize((image_size, image_size)),
    ]
    if train:
        steps.append(transforms.RandomAffine(degrees=5, translate=(0.05, 0.05)))
    steps += [
        transforms.ToTensor(),
        transforms.Normalize(NORM_MEAN, NORM_STD),
    ]
    return transforms.Compose(steps)


def preprocess_image_bytes(data: bytes, image_size: int = IMAGE_SIZE) -> torch.Tensor:
    """Preprocess raw uploaded image bytes -> (1, 1, H, W) tensor for inference."""
    img = Image.open(io.BytesIO(data)).convert("RGB")
    tensor = build_transform(train=False, image_size=image_size)(img)
    return tensor.unsqueeze(0)


def preprocess_image_file(path: str, image_size: int = IMAGE_SIZE) -> torch.Tensor:
    with open(path, "rb") as f:
        return preprocess_image_bytes(f.read(), image_size)
