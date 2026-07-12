# Copyright (c) 2026 Aditya Gupta. All rights reserved.
# Shared for academic evaluation only - see LICENSE for terms.

"""Shared test fixtures.

The tests run against a throwaway SQLite database and replace the two heavy AI
models (CLIP and InsightFace) with fast, deterministic fakes. That keeps the
suite quick and self-contained while still exercising all of the real plumbing:
ingestion, the worker pipeline, duplicate grouping, face clustering, the API and
search.
"""

import hashlib

import numpy as np
import pytest
from PIL import Image as PILImage
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app import database
from app.ai import categorize, embeddings, faces


class FakeEmbedder:
    """Returns a deterministic 512-d unit vector for any image or text.

    Identical inputs produce identical vectors, which is enough to exercise
    duplicate grouping and search without loading CLIP.
    """

    def _vector(self, key: bytes) -> np.ndarray:
        raw = b""
        counter = 0
        while len(raw) < 512:
            raw += hashlib.sha256(key + counter.to_bytes(4, "little")).digest()
            counter += 1
        arr = np.frombuffer(raw[:512], dtype=np.uint8).astype(float)
        return arr / (np.linalg.norm(arr) + 1e-9)

    def encode_image(self, pil_image) -> np.ndarray:
        return self._vector(pil_image.tobytes())

    def encode_text(self, text: str) -> np.ndarray:
        return self._vector(text.encode())


@pytest.fixture
def fake_embedder():
    return FakeEmbedder()


@pytest.fixture(autouse=True)
def stub_ai(monkeypatch, fake_embedder):
    """Swap the real models for the fakes for every test."""
    monkeypatch.setattr(embeddings, "get_embedder", lambda: fake_embedder)
    categorize.reset_cache()  # rebuild category vectors using the fake embedder

    # Pretend every image contains exactly one face, whose "embedding" is the
    # image's own vector. So byte-identical images share a face and get grouped.
    def fake_detect_faces(pil_image):
        return [
            {
                "embedding": fake_embedder.encode_image(pil_image),
                "bbox": [0, 0, 10, 10],
                "det_score": 0.99,
            }
        ]

    monkeypatch.setattr(faces, "detect_faces", fake_detect_faces)
    yield
    categorize.reset_cache()


@pytest.fixture
def session_factory(tmp_path, monkeypatch):
    """A SQLite-backed session factory wired into the app in place of Postgres."""
    engine = create_engine(
        f"sqlite:///{tmp_path / 'test.db'}",
        connect_args={"check_same_thread": False},
        future=True,
    )
    TestSession = sessionmaker(
        bind=engine, autoflush=False, expire_on_commit=False, future=True
    )

    # Point every place that grabs a session at the test database.
    monkeypatch.setattr(database, "engine", engine)
    monkeypatch.setattr(database, "SessionLocal", TestSession)
    monkeypatch.setattr("app.routers.ingest.SessionLocal", TestSession, raising=False)
    monkeypatch.setattr("app.worker.runner.SessionLocal", TestSession, raising=False)

    import app.models  # noqa: F401  (register tables on Base)

    database.Base.metadata.create_all(engine)
    return TestSession


@pytest.fixture
def db(session_factory):
    session = session_factory()
    try:
        yield session
    finally:
        session.close()


def gradient(color_a, color_b, direction="vertical", size=64):
    """A smooth two-colour gradient.

    Gradients have strong low-frequency structure, so their perceptual hashes are
    stable and predictable - exactly what we want for reliable dedup tests
    (random noise would give flaky hashes).
    """
    top = np.array(color_a, dtype=float)
    bottom = np.array(color_b, dtype=float)
    ramp = np.linspace(0, 1, size)
    if direction == "vertical":
        weights = ramp[:, None, None]
        arr = top * (1 - weights) + bottom * weights
        arr = np.repeat(arr, size, axis=1)
    else:  # horizontal
        weights = ramp[None, :, None]
        arr = top * (1 - weights) + bottom * weights
        arr = np.repeat(arr, size, axis=0)
    return arr.astype(np.uint8)


@pytest.fixture
def sample_dir(tmp_path):
    """Create a small set of test images on disk.

    Includes an exact duplicate and a near-duplicate so the dedup features have
    something to find.
    """
    folder = tmp_path / "photos"
    folder.mkdir()

    base = gradient((255, 140, 0), (60, 0, 90))  # orange -> purple, vertical
    near = np.clip(base.astype(int) + 8, 0, 255).astype(np.uint8)  # slightly brighter
    other1 = gradient((0, 120, 200), (0, 40, 90), direction="horizontal")
    other2 = gradient((30, 120, 40), (10, 60, 20))

    def save(name, arr):
        PILImage.fromarray(arr).save(folder / name)

    save("base.png", base)
    save("base_copy.png", base)  # byte-identical -> exact duplicate
    save("base_near.png", near)  # visually similar -> near duplicate
    save("other1.png", other1)
    save("other2.png", other2)

    return str(folder)
