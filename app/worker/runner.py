# Copyright (c) 2026 Aditya Gupta. All rights reserved.
# Shared for academic evaluation only - see LICENSE for terms.

"""The worker loop.

It repeatedly claims a batch of pending images, runs the AI pipeline on each,
then updates duplicate groups and people. When there's nothing to do it sleeps
briefly and checks again.

Run it with:  python -m app.worker.runner
"""

import time

from sqlalchemy import select

from app.config import get_settings
from app.database import SessionLocal, init_db
from app.models import Image, IngestJob
from app.worker import pipeline


def _claim_pending(session, batch_size: int) -> list[Image]:
    """Grab up to batch_size pending images and mark them 'processing'.

    Marking them first means a second worker (if you scale out) won't pick up the
    same rows.
    """
    images = (
        session.execute(
            select(Image).where(Image.status == "pending").limit(batch_size)
        )
        .scalars()
        .all()
    )
    for image in images:
        image.status = "processing"
    session.commit()
    return images


def _update_job(session, job_id: int | None) -> None:
    if job_id is None:
        return
    job = session.get(IngestJob, job_id)
    if job is None:
        return
    job.processed = session.query(Image).filter(
        Image.job_id == job_id, Image.status.in_(("done", "error"))
    ).count()
    if job.total and job.processed >= job.total:
        job.status = "done"
    session.commit()


def run_once(session) -> int:
    """Process one batch. Returns the number of images processed (0 if idle)."""
    settings = get_settings()
    images = _claim_pending(session, settings.worker_batch_size)
    if not images:
        return 0

    for image in images:
        try:
            pipeline.process_image(session, image)
            image.status = "done"
        except Exception as exc:  # keep going even if one image is broken
            image.status = "error"
            image.error = str(exc)[:500]
        session.commit()
        _update_job(session, image.job_id)

    # Grouping steps run once per batch, over everything processed so far.
    pipeline.assign_duplicate_groups(session, settings.phash_max_distance)
    pipeline.assign_faces_to_people(
        session, settings.dbscan_eps, settings.dbscan_min_samples
    )
    return len(images)


def main() -> None:
    settings = get_settings()
    init_db()
    print("PicsMagic worker started, waiting for images...", flush=True)
    while True:
        session = SessionLocal()
        try:
            count = run_once(session)
        finally:
            session.close()
        if count:
            print(f"Processed {count} image(s).", flush=True)
        else:
            time.sleep(settings.worker_poll_seconds)


if __name__ == "__main__":
    main()
