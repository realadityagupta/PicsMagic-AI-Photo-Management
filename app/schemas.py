# Copyright (c) 2026 Aditya Gupta. All rights reserved.
# Shared for academic evaluation only - see LICENSE for terms.

"""Pydantic models describing the API request/response shapes.

These are kept separate from the ORM models so the public API doesn't leak
internal columns (like raw embedding vectors).
"""

from datetime import datetime

from pydantic import BaseModel, ConfigDict


class LocalIngestRequest(BaseModel):
    path: str  # folder to scan, as seen inside the container (e.g. /data/samples)


class JobStatus(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    source: str
    total: int
    processed: int
    status: str


class ImageOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    filename: str
    source: str
    category: str | None
    category_score: float | None
    width: int | None
    height: int | None
    status: str
    created_at: datetime


class ImageList(BaseModel):
    total: int
    page: int
    page_size: int
    items: list[ImageOut]


class CategoryCount(BaseModel):
    category: str
    count: int


class DuplicateMember(BaseModel):
    id: int
    filename: str
    is_exact: bool  # True if it's a byte-identical copy of the group's first image


class DuplicateGroup(BaseModel):
    group_id: int
    members: list[DuplicateMember]


class PersonOut(BaseModel):
    id: int
    name: str
    photo_count: int
    sample_image_id: int | None


class PersonDetail(BaseModel):
    id: int
    name: str
    images: list[ImageOut]


class RenamePersonRequest(BaseModel):
    name: str


class SearchResult(BaseModel):
    image: ImageOut
    score: float  # cosine similarity, higher is closer


class SearchResponse(BaseModel):
    query: str
    results: list[SearchResult]
