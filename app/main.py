# Copyright (c) 2026 Aditya Gupta. All rights reserved.
# Shared for academic evaluation only - see LICENSE for terms.

"""FastAPI application entry point.

Wires the routers together, creates the database tables on startup, and serves
the small web UI at the root URL.
"""

import os

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

from app.database import init_db
from app.routers import categories, duplicates, faces, images, ingest, search

app = FastAPI(
    title="PicsMagic",
    description="AI-powered photo management: de-duplication, categorisation, "
    "face grouping and natural-language search.",
    version="1.0.0",
)


@app.on_event("startup")
def _startup() -> None:
    # Create the pgvector extension and tables if they don't exist yet.
    init_db()


@app.get("/health", tags=["system"])
def health():
    return {"status": "ok"}


# API routers
app.include_router(ingest.router)
app.include_router(images.router)
app.include_router(categories.router)
app.include_router(duplicates.router)
app.include_router(faces.router)
app.include_router(search.router)

# Serve the static web UI at "/". Mounted last so it doesn't shadow the API routes.
_STATIC_DIR = os.path.join(os.path.dirname(__file__), "web", "static")
app.mount("/", StaticFiles(directory=_STATIC_DIR, html=True), name="web")
