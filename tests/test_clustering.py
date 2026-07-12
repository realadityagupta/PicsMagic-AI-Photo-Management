# Copyright (c) 2026 Aditya Gupta. All rights reserved.
# Shared for academic evaluation only - see LICENSE for terms.

"""Tests for grouping face embeddings into people with DBSCAN."""

import numpy as np

from app.ai.clustering import cluster_faces


def test_two_distinct_groups_are_found():
    # Two tight clusters pointing in different directions.
    person_a = np.array([1.0, 0.0, 0.0])
    person_b = np.array([0.0, 1.0, 0.0])

    embeddings = [
        person_a,
        person_a + np.array([0.02, 0.0, 0.0]),
        person_b,
        person_b + np.array([0.0, 0.02, 0.0]),
    ]

    labels = cluster_faces(embeddings, eps=0.2, min_samples=2)

    # The two "a" faces share a label, the two "b" faces share another, and the
    # two labels differ.
    assert labels[0] == labels[1]
    assert labels[2] == labels[3]
    assert labels[0] != labels[2]
    assert len({label for label in labels if label != -1}) == 2


def test_single_face_is_left_as_noise():
    labels = cluster_faces([np.array([1.0, 0.0, 0.0])], eps=0.2, min_samples=2)
    assert labels == [-1]


def test_empty_input():
    assert cluster_faces([], eps=0.2, min_samples=2) == []
