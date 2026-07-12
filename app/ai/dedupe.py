# Copyright (c) 2026 Aditya Gupta. All rights reserved.
# Shared for academic evaluation only - see LICENSE for terms.

"""Duplicate detection.

Two levels:
  - Exact duplicates: identical file bytes, detected with a SHA-256 hash.
  - Near duplicates: visually similar images (resized, re-compressed, small
    edits). Detected with a perceptual hash (pHash) and Hamming distance.

pHash produces the same (or a very close) hash for images that *look* the same,
even if the files differ byte-for-byte.
"""

import hashlib

import imagehash


def sha256_bytes(data: bytes) -> str:
    """Exact content hash of the raw file bytes."""
    return hashlib.sha256(data).hexdigest()


def perceptual_hash(pil_image) -> str:
    """Perceptual hash (pHash) of an image, as a hex string."""
    return str(imagehash.phash(pil_image))


def hamming_distance(hash_a: str, hash_b: str) -> int:
    """Number of differing bits between two perceptual hashes."""
    return imagehash.hex_to_hash(hash_a) - imagehash.hex_to_hash(hash_b)
