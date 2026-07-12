# Copyright (c) 2026 Aditya Gupta. All rights reserved.
# Shared for academic evaluation only - see LICENSE for terms.

"""Endpoint listing the categories and how many photos are in each."""

from fastapi import APIRouter, Depends
from sqlalchemy import func, select

from app.database import get_db
from app.models import Image
from app.schemas import CategoryCount

router = APIRouter(tags=["categories"])


@router.get("/categories", response_model=list[CategoryCount])
def list_categories(db=Depends(get_db)):
    rows = db.execute(
        select(Image.category, func.count())
        .where(Image.status == "done", Image.category.isnot(None))
        .group_by(Image.category)
        .order_by(func.count().desc())
    ).all()
    return [CategoryCount(category=cat, count=count) for cat, count in rows]
