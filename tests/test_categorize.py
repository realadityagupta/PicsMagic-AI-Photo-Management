# Copyright (c) 2026 Aditya Gupta. All rights reserved.
# Shared for academic evaluation only - see LICENSE for terms.

"""Tests for zero-shot categorisation logic.

We use a controllable embedder where each category prompt maps to its own
one-hot vector, so we know exactly which category a given image vector should
match. This tests the selection + threshold logic without the real CLIP model.
"""

import numpy as np
import pytest

from app.ai import categorize, embeddings
from app.config import CATEGORY_PROMPTS


class OneHotEmbedder:
    """Maps each category prompt to a distinct one-hot vector."""

    def __init__(self):
        self._prompts = list(CATEGORY_PROMPTS.values())

    def encode_text(self, text: str) -> np.ndarray:
        vec = np.zeros(512)
        vec[self._prompts.index(text)] = 1.0
        return vec

    def encode_image(self, pil_image):  # not used here
        raise NotImplementedError


@pytest.fixture(autouse=True)
def use_onehot_embedder(monkeypatch):
    monkeypatch.setattr(embeddings, "get_embedder", lambda: OneHotEmbedder())
    categorize.reset_cache()
    yield
    categorize.reset_cache()


def _prompt_vector(category: str) -> np.ndarray:
    vec = np.zeros(512)
    vec[list(CATEGORY_PROMPTS).index(category)] = 1.0
    return vec


def test_matching_vector_picks_the_right_category():
    category, score = categorize.categorize(_prompt_vector("pets"))
    assert category == "pets"
    assert score == pytest.approx(1.0)


def test_low_confidence_falls_back_to_other():
    # A vector that matches nothing well should land in "other".
    weak = np.zeros(512)
    weak[500] = 1.0  # aligns with no category prompt
    category, score = categorize.categorize(weak)
    assert category == "other"
