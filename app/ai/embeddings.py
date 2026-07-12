# Copyright (c) 2026 Aditya Gupta. All rights reserved.
# Shared for academic evaluation only - see LICENSE for terms.

"""CLIP embeddings.

CLIP maps images and text into the same vector space, so the *same* model powers
two features:
  - categorisation  (compare an image vector to category description vectors)
  - text search     (compare an image vector to a search-query vector)

The model is loaded lazily and cached, because loading it is expensive and we
don't want to pay that cost just to import the module (e.g. during tests).
"""

from functools import lru_cache

import numpy as np


class ClipEmbedder:
    """Thin wrapper around a sentence-transformers CLIP model."""

    def __init__(self, model_name: str):
        # Imported here (not at module top) so the heavy dependency only loads
        # when we actually need the real model.
        from sentence_transformers import SentenceTransformer

        self._model = SentenceTransformer(model_name)

    def encode_image(self, pil_image) -> np.ndarray:
        vec = self._model.encode(pil_image, normalize_embeddings=True)
        return np.asarray(vec, dtype=float)

    def encode_text(self, text: str) -> np.ndarray:
        vec = self._model.encode(text, normalize_embeddings=True)
        return np.asarray(vec, dtype=float)


@lru_cache
def get_embedder() -> ClipEmbedder:
    """Return the shared CLIP embedder, loading it on first use."""
    from app.config import get_settings

    return ClipEmbedder(get_settings().clip_model_name)
