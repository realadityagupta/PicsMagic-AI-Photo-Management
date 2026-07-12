# Copyright (c) 2026 Aditya Gupta. All rights reserved.
# Shared for academic evaluation only - see LICENSE for terms.

"""The per-image AI pipeline and the post-batch grouping steps.

process_image() is the heart of it: given one Image row, it reads the file and
fills in the hash, perceptual hash, embedding, category and any faces.

The grouping functions run after a batch of images has been processed, because
duplicate detection and face grouping only make sense across many images.
"""

import io

import numpy as np
from PIL import Image as PILImage
from sqlalchemy import select

from app.ai import categorize, dedupe, embeddings, faces
from app.ai.clustering import cluster_faces
from app.models import Face, Image, Person


def process_image(session, image: Image) -> None:
    """Run the full AI pipeline on a single image and update its row."""
    with open(image.path, "rb") as fh:
        data = fh.read()

    image.sha256 = dedupe.sha256_bytes(data)

    pil = PILImage.open(io.BytesIO(data)).convert("RGB")
    image.width, image.height = pil.size
    image.phash = dedupe.perceptual_hash(pil)

    vector = embeddings.get_embedder().encode_image(pil)
    image.embedding = [float(x) for x in vector]

    image.category, image.category_score = categorize.categorize(vector)

    for det in faces.detect_faces(pil):
        session.add(
            Face(
                image_id=image.id,
                embedding=[float(x) for x in det["embedding"]],
                bbox=det["bbox"],
                det_score=det["det_score"],
            )
        )


def assign_duplicate_groups(session, max_distance: int) -> None:
    """Give every processed image a duplicate_group_id.

    Images within `max_distance` bits of each other (perceptual hash) share a
    group. We only look at images that don't yet have a group and compare them
    against one representative per existing group, which keeps this cheap when
    most images are already grouped.

    Note: at very large scale you'd replace the linear scan below with a
    hash-bucket / LSH index; for this project the simpler version is clearer.
    """
    existing = session.execute(
        select(Image.duplicate_group_id, Image.phash)
        .where(Image.duplicate_group_id.isnot(None), Image.phash.isnot(None))
        .order_by(Image.id)
    ).all()

    # One representative pHash per existing group.
    reps: dict[int, str] = {}
    for group_id, phash in existing:
        reps.setdefault(group_id, phash)
    representatives = list(reps.items())
    max_group = max(reps.keys(), default=0)

    ungrouped = (
        session.execute(
            select(Image)
            .where(
                Image.status == "done",
                Image.phash.isnot(None),
                Image.duplicate_group_id.is_(None),
            )
            .order_by(Image.id)
        )
        .scalars()
        .all()
    )

    for image in ungrouped:
        placed = False
        for group_id, phash in representatives:
            if dedupe.hamming_distance(image.phash, phash) <= max_distance:
                image.duplicate_group_id = group_id
                placed = True
                break
        if not placed:
            max_group += 1
            image.duplicate_group_id = max_group
            representatives.append((max_group, image.phash))

    session.commit()


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    return float(a @ b / ((np.linalg.norm(a) + 1e-9) * (np.linalg.norm(b) + 1e-9)))


def assign_faces_to_people(session, eps: float, min_samples: int) -> None:
    """Group unassigned faces into Person records.

    Done in two steps so that renaming a person survives new photos being added:
      1. Attach each new face to an existing person if it's close to that
         person's average face.
      2. Cluster whatever is left among themselves and create new people.
    """
    # Step 1: try to attach to existing people.
    people = session.execute(select(Person)).scalars().all()
    centroids = []
    for person in people:
        vecs = [f.embedding for f in person.faces if f.embedding is not None]
        if vecs:
            centroids.append((person, np.mean(np.asarray(vecs, dtype=float), axis=0)))

    unassigned = (
        session.execute(
            select(Face).where(Face.person_id.is_(None), Face.embedding.isnot(None))
        )
        .scalars()
        .all()
    )

    leftover = []
    for face in unassigned:
        vec = np.asarray(face.embedding, dtype=float)
        best_person, best_sim = None, -1.0
        for person, centroid in centroids:
            sim = _cosine(vec, centroid)
            if sim > best_sim:
                best_sim, best_person = sim, person
        # Convert the cosine-distance threshold (eps) into a similarity threshold.
        if best_person is not None and best_sim >= (1.0 - eps):
            face.person_id = best_person.id
        else:
            leftover.append(face)

    # Step 2: cluster the leftovers into brand-new people.
    if leftover:
        labels = cluster_faces([f.embedding for f in leftover], eps, min_samples)
        groups: dict[int, list[Face]] = {}
        for face, label in zip(leftover, labels):
            if label == -1:
                continue  # a one-off face; leave it ungrouped until more appear
            groups.setdefault(label, []).append(face)

        for group_faces in groups.values():
            person = Person(name="")  # real name set once we have the id
            session.add(person)
            session.flush()
            person.name = f"Person {person.id}"
            for face in group_faces:
                face.person_id = person.id

    session.commit()
