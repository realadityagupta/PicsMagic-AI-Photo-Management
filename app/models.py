# Copyright (c) 2026 Aditya Gupta. All rights reserved.
# Shared for academic evaluation only - see LICENSE for terms.

"""SQLAlchemy ORM models.

The schema is deliberately small:
  - Image  : one row per photo, plus everything the AI pipeline works out about it.
  - Face   : one row per face found in an image, linked to a Person once grouped.
  - Person : a group of faces that belong to the same individual.
  - IngestJob : tracks the progress of a single ingest request.
"""

from datetime import datetime, timezone

from sqlalchemy import DateTime, Float, ForeignKey, Integer, String
from sqlalchemy.orm import Mapped, mapped_column, relationship
from sqlalchemy.types import JSON

from app.config import get_settings
from app.database import Base, Embedding

DIM = get_settings().embedding_dim


def _now() -> datetime:
    return datetime.now(timezone.utc)


class IngestJob(Base):
    __tablename__ = "ingest_jobs"

    id: Mapped[int] = mapped_column(primary_key=True)
    source: Mapped[str] = mapped_column(String(20))  # "local" or "google"
    total: Mapped[int] = mapped_column(Integer, default=0)
    processed: Mapped[int] = mapped_column(Integer, default=0)
    # scanning -> processing -> done  (or "error" if scanning failed)
    status: Mapped[str] = mapped_column(String(20), default="scanning")
    error: Mapped[str | None] = mapped_column(String(500), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=_now)


class Image(Base):
    __tablename__ = "images"

    id: Mapped[int] = mapped_column(primary_key=True)
    job_id: Mapped[int | None] = mapped_column(ForeignKey("ingest_jobs.id"), nullable=True)

    source: Mapped[str] = mapped_column(String(20))
    path: Mapped[str] = mapped_column(String(1024))  # filesystem path both containers can read
    filename: Mapped[str] = mapped_column(String(255))

    # Filled in by the worker's AI pipeline
    sha256: Mapped[str | None] = mapped_column(String(64), index=True, nullable=True)
    phash: Mapped[str | None] = mapped_column(String(64), nullable=True)
    category: Mapped[str | None] = mapped_column(String(40), index=True, nullable=True)
    category_score: Mapped[float | None] = mapped_column(Float, nullable=True)
    embedding: Mapped[list[float] | None] = mapped_column(Embedding(DIM), nullable=True)
    width: Mapped[int | None] = mapped_column(Integer, nullable=True)
    height: Mapped[int | None] = mapped_column(Integer, nullable=True)

    # Images that look alike share a duplicate_group_id (exact copies too).
    duplicate_group_id: Mapped[int | None] = mapped_column(Integer, index=True, nullable=True)

    # pending -> processing -> done  (or "error")
    status: Mapped[str] = mapped_column(String(20), default="pending", index=True)
    error: Mapped[str | None] = mapped_column(String(500), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=_now)

    faces: Mapped[list["Face"]] = relationship(
        back_populates="image", cascade="all, delete-orphan"
    )


class Person(Base):
    __tablename__ = "people"

    id: Mapped[int] = mapped_column(primary_key=True)
    # Defaults to "Person <id>"; the user can rename it via the API.
    name: Mapped[str] = mapped_column(String(120))
    created_at: Mapped[datetime] = mapped_column(DateTime, default=_now)

    faces: Mapped[list["Face"]] = relationship(back_populates="person")


class Face(Base):
    __tablename__ = "faces"

    id: Mapped[int] = mapped_column(primary_key=True)
    image_id: Mapped[int] = mapped_column(ForeignKey("images.id"))
    person_id: Mapped[int | None] = mapped_column(ForeignKey("people.id"), nullable=True)

    embedding: Mapped[list[float] | None] = mapped_column(Embedding(DIM), nullable=True)
    bbox: Mapped[list] = mapped_column(JSON)  # [x1, y1, x2, y2]
    det_score: Mapped[float | None] = mapped_column(Float, nullable=True)

    image: Mapped["Image"] = relationship(back_populates="faces")
    person: Mapped["Person | None"] = relationship(back_populates="faces")
