# Copyright (c) 2026 Aditya Gupta. All rights reserved.
# Shared for academic evaluation only - see LICENSE for terms.

"""Vector similarity search over image embeddings.

On Postgres we push the search into the database using pgvector's `<=>` (cosine
distance) operator, so it can use the vector index and scale to large libraries.
On SQLite (tests) we fall back to computing cosine similarity in Python, which is
fine for the small data sets used there.
"""

import numpy as np
from sqlalchemy import select, text

from app.models import Image


def _as_pg_vector(vec: list[float]) -> str:
    # pgvector accepts a literal like "[0.1,0.2,...]".
    return "[" + ",".join(f"{x:.6f}" for x in vec) + "]"


def search_images(session, query_vec, k: int = 20, category: str | None = None):
    """Return a list of (Image, similarity) ordered by closeness to query_vec."""
    query_vec = [float(x) for x in query_vec]
    dialect = session.bind.dialect.name

    if dialect == "postgresql":
        sql = (
            "SELECT id, (embedding <=> CAST(:q AS vector)) AS distance "
            "FROM images WHERE status = 'done' AND embedding IS NOT NULL"
        )
        params: dict = {"q": _as_pg_vector(query_vec)}
        if category:
            sql += " AND category = :cat"
            params["cat"] = category
        sql += " ORDER BY distance ASC LIMIT :k"
        params["k"] = k

        rows = session.execute(text(sql), params).all()
        # cosine distance = 1 - cosine similarity
        return [(session.get(Image, row.id), 1.0 - float(row.distance)) for row in rows]

    # ---- Python fallback (SQLite / tests) ----
    stmt = select(Image).where(Image.status == "done", Image.embedding.isnot(None))
    if category:
        stmt = stmt.where(Image.category == category)
    images = session.execute(stmt).scalars().all()

    q = np.asarray(query_vec, dtype=float)
    q = q / (np.linalg.norm(q) + 1e-9)

    scored = []
    for img in images:
        v = np.asarray(img.embedding, dtype=float)
        v = v / (np.linalg.norm(v) + 1e-9)
        scored.append((img, float(q @ v)))

    scored.sort(key=lambda pair: pair[1], reverse=True)
    return scored[:k]
