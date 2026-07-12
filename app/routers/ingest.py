# Copyright (c) 2026 Aditya Gupta. All rights reserved.
# Shared for academic evaluation only - see LICENSE for terms.

"""Ingestion endpoints.

Ingesting is split in two so the request returns quickly:
  1. This endpoint just registers a job and kicks off a background scan that
     inserts one 'pending' Image row per file.
  2. The separate worker process then does the slow AI work.

Scanning happens in a FastAPI BackgroundTask so that listing a large folder (or
downloading from Google Photos) doesn't block the HTTP response.
"""

import os

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException

from app.config import get_settings
from app.database import SessionLocal, get_db
from app.models import Image, IngestJob
from app.schemas import JobStatus, LocalIngestRequest
from app.sources.local_folder import LocalFolderSource

router = APIRouter(tags=["ingest"])

# Commit Image rows in batches while scanning, so a huge folder doesn't build up
# one giant transaction.
_SCAN_COMMIT_EVERY = 500


@router.post("/ingest/local", response_model=JobStatus)
def ingest_local(
    request: LocalIngestRequest, background: BackgroundTasks, db=Depends(get_db)
):
    if not os.path.isdir(request.path):
        raise HTTPException(status_code=400, detail=f"Not a folder: {request.path}")

    job = IngestJob(source="local", status="scanning")
    db.add(job)
    db.commit()
    db.refresh(job)

    background.add_task(_scan_local, job.id, request.path)
    return job


@router.post("/ingest/google", response_model=JobStatus)
def ingest_google(background: BackgroundTasks, db=Depends(get_db)):
    job = IngestJob(source="google", status="scanning")
    db.add(job)
    db.commit()
    db.refresh(job)

    background.add_task(_scan_google, job.id)
    return job


@router.get("/jobs/{job_id}", response_model=JobStatus)
def get_job(job_id: int, db=Depends(get_db)):
    job = db.get(IngestJob, job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found")
    return job


def _scan_local(job_id: int, path: str) -> None:
    """Background task: register every image file under `path`."""
    db = SessionLocal()
    try:
        count = 0
        for item in LocalFolderSource(path).iter_items():
            db.add(
                Image(
                    job_id=job_id,
                    source="local",
                    path=item.ref,
                    filename=item.filename,
                    status="pending",
                )
            )
            count += 1
            if count % _SCAN_COMMIT_EVERY == 0:
                db.commit()
        db.commit()
        _finish_scan(db, job_id, count)
    except Exception as exc:
        _fail_scan(db, job_id, str(exc))
    finally:
        db.close()


def _scan_google(job_id: int) -> None:
    """Background task: download Google Photos into the cache and register them."""
    from app.sources.google_photos import GooglePhotosSource

    settings = get_settings()
    cache_dir = os.path.join(settings.data_dir, "google_cache")
    os.makedirs(cache_dir, exist_ok=True)

    db = SessionLocal()
    try:
        source = GooglePhotosSource(
            settings.google_credentials_file, settings.google_token_file
        )
        count = 0
        for item in source.iter_items():
            dest = os.path.join(cache_dir, f"{count}_{item.filename}")
            with open(dest, "wb") as fh:
                fh.write(item.read_bytes())
            db.add(
                Image(
                    job_id=job_id,
                    source="google",
                    path=dest,
                    filename=item.filename,
                    status="pending",
                )
            )
            count += 1
            if count % _SCAN_COMMIT_EVERY == 0:
                db.commit()
        db.commit()
        _finish_scan(db, job_id, count)
    except Exception as exc:
        _fail_scan(db, job_id, str(exc))
    finally:
        db.close()


def _finish_scan(db, job_id: int, count: int) -> None:
    job = db.get(IngestJob, job_id)
    job.total = count
    # If nothing was found there's nothing for the worker to do.
    job.status = "processing" if count else "done"
    db.commit()


def _fail_scan(db, job_id: int, message: str) -> None:
    job = db.get(IngestJob, job_id)
    if job is not None:
        job.status = "error"
        job.error = message[:500]
        db.commit()
