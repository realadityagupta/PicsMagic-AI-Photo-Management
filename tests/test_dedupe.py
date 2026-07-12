# Copyright (c) 2026 Aditya Gupta. All rights reserved.
# Shared for academic evaluation only - see LICENSE for terms.

"""Tests for the hashing helpers used in duplicate detection."""

import numpy as np
from PIL import Image as PILImage

from app.ai import dedupe
from tests.conftest import gradient


def _image(arr):
    return PILImage.fromarray(arr.astype(np.uint8))


def test_sha256_detects_identical_bytes():
    data = b"hello world"
    assert dedupe.sha256_bytes(data) == dedupe.sha256_bytes(data)
    assert dedupe.sha256_bytes(data) != dedupe.sha256_bytes(b"something else")


def test_perceptual_hash_is_zero_distance_for_identical_images():
    arr = gradient((200, 30, 30), (10, 10, 120))
    h1 = dedupe.perceptual_hash(_image(arr))
    h2 = dedupe.perceptual_hash(_image(arr))
    assert dedupe.hamming_distance(h1, h2) == 0


def test_perceptual_hash_small_distance_for_near_duplicate():
    arr = gradient((200, 30, 30), (10, 10, 120))
    brighter = np.clip(arr.astype(int) + 8, 0, 255)

    h1 = dedupe.perceptual_hash(_image(arr))
    h2 = dedupe.perceptual_hash(_image(brighter))
    # A small brightness change should barely move the perceptual hash.
    assert dedupe.hamming_distance(h1, h2) <= 5


def test_perceptual_hash_large_distance_for_different_images():
    # A vertical gradient vs a horizontal one look clearly different.
    a = _image(gradient((255, 255, 255), (0, 0, 0), direction="vertical"))
    b = _image(gradient((255, 255, 255), (0, 0, 0), direction="horizontal"))
    assert dedupe.hamming_distance(
        dedupe.perceptual_hash(a), dedupe.perceptual_hash(b)
    ) > 5
