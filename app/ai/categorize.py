# Copyright (c) 2026 Aditya Gupta. All rights reserved.
# Shared for academic evaluation only - see LICENSE for terms.

"""Zero-shot photo categorisation using CLIP.

For each category we have a short text description (see CATEGORY_PROMPTS in config).
We embed those descriptions once, then classify a photo by picking the category
whose description is closest to the photo's own embedding. If nothing is close
enough, the photo is labelled "other".
"""

import numpy as np

from app.ai import embeddings
from app.config import CATEGORY_PROMPTS, get_settings

# Cache of (category names, category description vectors). Built on first use.
_cache: tuple[list[str], np.ndarray] | None = None


def _normalize(v: np.ndarray) -> np.ndarray:
    return v / (np.linalg.norm(v) + 1e-9)


def _category_matrix() -> tuple[list[str], np.ndarray]:
    global _cache
    if _cache is None:
        embedder = embeddings.get_embedder()
        names = list(CATEGORY_PROMPTS.keys())
        vecs = np.stack([embedder.encode_text(CATEGORY_PROMPTS[n]) for n in names])
        # Normalise rows so a dot product gives cosine similarity directly.
        vecs = vecs / (np.linalg.norm(vecs, axis=1, keepdims=True) + 1e-9)
        _cache = (names, vecs)
    return _cache


def reset_cache() -> None:
    """Drop the cached category vectors (used by tests after swapping the model)."""
    global _cache
    _cache = None


def categorize(image_embedding) -> tuple[str, float]:
    """Return (category, confidence) for a single image embedding."""
    names, matrix = _category_matrix()
    v = _normalize(np.asarray(image_embedding, dtype=float))
    similarities = matrix @ v  # cosine similarity to each category
    best = int(np.argmax(similarities))
    score = float(similarities[best])

    if score < get_settings().category_min_score:
        return "other", score
    return names[best], score
