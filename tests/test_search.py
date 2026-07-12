# Copyright (c) 2026 Aditya Gupta. All rights reserved.
# Shared for academic evaluation only - see LICENSE for terms.

"""Tests for vector similarity search (the SQLite/Python code path)."""

from app.ai.search import search_images
from app.models import Image


def _add_image(db, filename, embedding, category="other"):
    image = Image(
        source="test",
        path=f"/tmp/{filename}",
        filename=filename,
        status="done",
        category=category,
        embedding=embedding,
    )
    db.add(image)
    db.commit()
    return image


def test_search_ranks_closest_image_first(db):
    _add_image(db, "left.png", [1.0, 0.0, 0.0])
    _add_image(db, "up.png", [0.0, 1.0, 0.0])
    _add_image(db, "diag.png", [0.9, 0.1, 0.0])

    results = search_images(db, [1.0, 0.0, 0.0], k=3)

    filenames = [image.filename for image, _score in results]
    assert filenames[0] == "left.png"  # exact direction match ranks first
    # Scores are sorted descending.
    scores = [score for _image, score in results]
    assert scores == sorted(scores, reverse=True)


def test_search_respects_category_filter(db):
    _add_image(db, "a.png", [1.0, 0.0, 0.0], category="pets")
    _add_image(db, "b.png", [1.0, 0.0, 0.0], category="travel")

    results = search_images(db, [1.0, 0.0, 0.0], k=10, category="pets")

    assert len(results) == 1
    assert results[0][0].filename == "a.png"
