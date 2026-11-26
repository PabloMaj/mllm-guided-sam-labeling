"""
Core-Set active learning sampler.

Implements the greedy k-center approach for diverse sample selection:
  Sener & Savarese (2018) "Active Learning for Convolutional Neural
  Networks: A Core-Set Approach", ICLR 2018.

The greedy k-center algorithm incrementally selects the point that is
farthest from the already-selected set, minimising the largest gap in
embedding space (i.e. it tries to build a coreset that covers the full
data distribution).
"""

from __future__ import annotations

from pathlib import Path
from typing import List

import numpy as np
import torch
import torchvision.models as models
import torchvision.transforms as T
from PIL import Image


class EmbeddingExtractor:
    """
    Extracts image embeddings using the penultimate layer of a pretrained
    ResNet-18 (512-dimensional output before the classification head).
    """

    def __init__(self, device: str | None = None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        backbone = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        # Drop the final FC layer → (N, 512) features after global avg-pool
        self._model = torch.nn.Sequential(*list(backbone.children())[:-1])
        self._model.eval()
        self._model.to(self.device)

        self._transform = T.Compose(
            [
                T.Resize(256),
                T.CenterCrop(224),
                T.ToTensor(),
                T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ]
        )

    def extract(self, image_paths: List[Path]) -> np.ndarray:
        """
        Extract L2-normalised embeddings for a list of images.

        Returns:
            np.ndarray of shape (N, 512), float32
        """
        embeddings: list[np.ndarray] = []
        with torch.no_grad():
            for path in image_paths:
                img = Image.open(path).convert("RGB")
                x = self._transform(img).unsqueeze(0).to(self.device)
                feat = self._model(x).squeeze().cpu().numpy()  # (512,)
                norm = np.linalg.norm(feat)
                if norm > 0:
                    feat = feat / norm
                embeddings.append(feat)

        return np.stack(embeddings).astype(np.float32)


class CoreSetSampler:
    """
    Greedy k-center Core-Set sampler (Sener & Savarese, ICLR 2018).

    Given a matrix of embeddings, the algorithm returns an ordered list of
    indices that progressively maximise the coverage of the embedding space.
    The first element is a random seed; each subsequent element is the point
    that is farthest from all previously selected points.

    Usage::

        sampler = CoreSetSampler(seed=42)
        ordered = sampler.select(embeddings, n_select=len(embeddings))
        # ordered[0] is a random seed point, each next index is the farthest from those before it
    """

    def __init__(self, seed: int = 42):
        self.seed = seed

    def select(
        self,
        embeddings: np.ndarray,
        n_select: int,
    ) -> List[int]:
        """
        Greedily select up to n_select points ordered by diversity.

        Args:
            embeddings: (N, D) float array
            n_select:   how many indices to return; clamped to N

        Returns:
            List[int] of length min(n_select, N), diversity-ordered.
            The first element is the random seed; each subsequent element
            is the one that maximises the minimum distance to the current set.
        """
        n = len(embeddings)
        n_select = min(n_select, n)

        rng = np.random.default_rng(self.seed)
        seed_idx = int(rng.integers(n))

        selected: list[int] = [seed_idx]

        if n_select <= 1:
            return selected

        # min_dists[i] = smallest distance from point i to any selected point
        min_dists = np.linalg.norm(embeddings - embeddings[seed_idx], axis=1).astype(np.float64)
        min_dists[seed_idx] = 0.0

        while len(selected) < n_select:
            idx = int(np.argmax(min_dists))
            selected.append(idx)
            min_dists[idx] = 0.0

            new_dists = np.linalg.norm(embeddings - embeddings[idx], axis=1)
            min_dists = np.minimum(min_dists, new_dists)

        return selected
