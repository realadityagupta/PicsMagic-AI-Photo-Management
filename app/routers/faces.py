# Copyright (c) 2026 Aditya Gupta. All rights reserved.
# Shared for academic evaluation only - see LICENSE for terms.

"""Endpoints for browsing and renaming the people found by face grouping."""

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import select

from app.database import get_db
from app.models import Face, Image, Person
from app.schemas import ImageOut, PersonDetail, PersonOut, RenamePersonRequest

router = APIRouter(tags=["people"])


@router.get("/people", response_model=list[PersonOut])
def list_people(db=Depends(get_db)):
    """List each detected person with a photo count and one sample image."""
    people = db.execute(select(Person).order_by(Person.id)).scalars().all()

    result = []
    for person in people:
        image_ids = {face.image_id for face in person.faces}
        if not image_ids:
            continue
        result.append(
            PersonOut(
                id=person.id,
                name=person.name,
                photo_count=len(image_ids),
                sample_image_id=min(image_ids),
            )
        )
    return result


@router.get("/people/{person_id}", response_model=PersonDetail)
def get_person(person_id: int, db=Depends(get_db)):
    person = db.get(Person, person_id)
    if person is None:
        raise HTTPException(status_code=404, detail="Person not found")

    image_ids = {face.image_id for face in person.faces}
    images = (
        db.execute(select(Image).where(Image.id.in_(image_ids)).order_by(Image.id))
        .scalars()
        .all()
    )
    return PersonDetail(
        id=person.id,
        name=person.name,
        images=[ImageOut.model_validate(img) for img in images],
    )


@router.patch("/people/{person_id}", response_model=PersonOut)
def rename_person(person_id: int, request: RenamePersonRequest, db=Depends(get_db)):
    person = db.get(Person, person_id)
    if person is None:
        raise HTTPException(status_code=404, detail="Person not found")

    person.name = request.name
    db.commit()

    image_ids = {face.image_id for face in person.faces}
    return PersonOut(
        id=person.id,
        name=person.name,
        photo_count=len(image_ids),
        sample_image_id=min(image_ids) if image_ids else None,
    )
