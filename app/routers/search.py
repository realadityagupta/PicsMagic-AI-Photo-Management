# Copyright (c) 2026 Aditya Gupta. All rights reserved.
# Shared for academic evaluation only - see LICENSE for terms.

"""Natural-language search endpoint.

The query text is embedded with the same CLIP model used for images, then we find
the images whose vectors are closest to it. So "a dog playing on the beach" finds
matching photos even if none of them have that text anywhere.
"""

from fastapi import APIRouter, Depends, Query

from app.ai import embeddings
from app.ai.search import search_images
from app.database import get_db
from app.schemas import ImageOut, SearchResponse, SearchResult

router = APIRouter(tags=["search"])


@router.get("/search", response_model=SearchResponse)
def search(
    q: str = Query(..., min_length=1, description="Natural-language search query"),
    category: str | None = None,
    k: int = Query(20, ge=1, le=100),
    db=Depends(get_db),
):
    query_vec = embeddings.get_embedder().encode_text(q)
    matches = search_images(db, query_vec, k=k, category=category)

    results = [
        SearchResult(image=ImageOut.model_validate(image), score=round(score, 4))
        for image, score in matches
    ]
    return SearchResponse(query=q, results=results)
