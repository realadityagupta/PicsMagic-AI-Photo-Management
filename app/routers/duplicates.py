# Copyright (c) 2026 Aditya Gupta. All rights reserved.
# Shared for academic evaluation only - see LICENSE for terms.

"""Endpoint returning groups of duplicate / near-duplicate images.

Only groups with more than one member are interesting, so single-image groups
are filtered out. Within a group, the first image is the reference and any image
with the same SHA-256 is flagged as an exact (byte-identical) copy.
"""

from fastapi import APIRouter, Depends
from sqlalchemy import select

from app.database import get_db
from app.models import Image
from app.schemas import DuplicateGroup, DuplicateMember

router = APIRouter(tags=["duplicates"])


@router.get("/duplicates", response_model=list[DuplicateGroup])
def list_duplicates(db=Depends(get_db)):
    rows = (
        db.execute(
            select(Image)
            .where(Image.duplicate_group_id.isnot(None))
            .order_by(Image.duplicate_group_id, Image.id)
        )
        .scalars()
        .all()
    )

    # Bucket images by their group id.
    buckets: dict[int, list[Image]] = {}
    for image in rows:
        buckets.setdefault(image.duplicate_group_id, []).append(image)

    groups = []
    for group_id, images in buckets.items():
        if len(images) < 2:
            continue  # not actually a duplicate
        reference_hash = images[0].sha256
        members = [
            DuplicateMember(
                id=img.id,
                filename=img.filename,
                is_exact=(img.sha256 is not None and img.sha256 == reference_hash),
            )
            for img in images
        ]
        groups.append(DuplicateGroup(group_id=group_id, members=members))
    return groups
