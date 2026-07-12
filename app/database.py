# Copyright (c) 2026 Aditya Gupta. All rights reserved.
# Shared for academic evaluation only - see LICENSE for terms.

"""Database engine, session factory and the custom vector column type.

We store image/face embeddings as vectors. On Postgres we use the real `pgvector`
column so similarity search is done in the database (and can use an index). The
test suite, however, runs on SQLite where pgvector isn't available, so the column
falls back to storing the vector as a JSON string there. This keeps the tests fast
and dependency-free while production still gets proper vector search.
"""

import json

from sqlalchemy import create_engine, text
from sqlalchemy.orm import declarative_base, sessionmaker
from sqlalchemy.types import Text, TypeDecorator

from app.config import get_settings

settings = get_settings()

engine = create_engine(settings.database_url, pool_pre_ping=True, future=True)
SessionLocal = sessionmaker(
    bind=engine, autoflush=False, expire_on_commit=False, future=True
)
Base = declarative_base()


class Embedding(TypeDecorator):
    """A fixed-length float vector.

    Uses pgvector's `Vector` type on Postgres and a plain JSON text column
    everywhere else.
    """

    impl = Text
    cache_ok = True

    def __init__(self, dim: int, **kwargs):
        self.dim = dim
        super().__init__(**kwargs)

    def load_dialect_impl(self, dialect):
        if dialect.name == "postgresql":
            # Imported lazily so SQLite-only environments don't need pgvector.
            from pgvector.sqlalchemy import Vector

            return dialect.type_descriptor(Vector(self.dim))
        return dialect.type_descriptor(Text())

    def process_bind_param(self, value, dialect):
        if value is None:
            return None
        value = [float(x) for x in value]
        if dialect.name == "postgresql":
            return value  # pgvector accepts a plain list
        return json.dumps(value)

    def process_result_value(self, value, dialect):
        if value is None:
            return None
        if dialect.name == "postgresql":
            return list(value)
        return json.loads(value)


def init_db() -> None:
    """Create the pgvector extension (Postgres only) and all tables."""
    # Import here so the models are registered on Base before create_all runs.
    from app import models  # noqa: F401

    if engine.dialect.name == "postgresql":
        with engine.begin() as conn:
            conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
    Base.metadata.create_all(engine)


def get_db():
    """FastAPI dependency that yields a session and always closes it."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
