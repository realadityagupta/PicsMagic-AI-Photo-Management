# Copyright (c) 2026 Aditya Gupta. All rights reserved.
# Shared for academic evaluation only - see LICENSE for terms.

"""Endpoints for listing individual images and serving thumbnails."""

import io

from fastapi import APIRouter, Depends, HTTPException, Query
from fastapi.responses import StreamingResponse
from PIL import Image as PILImage
from sqlalchemy import func, select

from app.database import get_db
from app.models import Image
from app.schemas import ImageList, ImageOut

router = APIRouter(tags=["images"])

THUMBNAIL_SIZE = (256, 256)


@router.get("/images", response_model=ImageList)
def list_images(
    category: str | None = None,
    page: int = Query(1, ge=1),
    page_size: int = Query(50, ge=1, le=200),
    db=Depends(get_db),
):
    """List processed images, newest first, optionally filtered by category.

    Always paginated - important when the library holds 100k+ photos.
    """
    filters = [Image.status == "done"]
    if category:
        filters.append(Image.category == category)

    total = db.execute(select(func.count()).select_from(Image).where(*filters)).scalar_one()

    rows = (
        db.execute(
            select(Image)
            .where(*filters)
            .order_by(Image.id.desc())
            .offset((page - 1) * page_size)
            .limit(page_size)
        )
        .scalars()
        .all()
    )
    return ImageList(
        total=total,
        page=page,
        page_size=page_size,
        items=[ImageOut.model_validate(r) for r in rows],
    )


@router.get("/images/{image_id}", response_model=ImageOut)
def get_image(image_id: int, db=Depends(get_db)):
    image = db.get(Image, image_id)
    if image is None:
        raise HTTPException(status_code=404, detail="Image not found")
    return image


@router.get("/images/{image_id}/thumbnail")
def get_thumbnail(image_id: int, db=Depends(get_db)):
    """Return a small JPEG preview generated on the fly from the original file."""
    image = db.get(Image, image_id)
    if image is None:
        raise HTTPException(status_code=404, detail="Image not found")

    try:
        pil = PILImage.open(image.path).convert("RGB")
    except (FileNotFoundError, OSError):
        raise HTTPException(status_code=404, detail="Image file is not available")

    pil.thumbnail(THUMBNAIL_SIZE)
    buffer = io.BytesIO()
    pil.save(buffer, format="JPEG")
    buffer.seek(0)
    return StreamingResponse(buffer, media_type="image/jpeg")
