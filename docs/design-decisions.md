# Design decisions

This document explains *why* the project is built the way it is, and the trade-offs behind the
main choices.

## 1. One CLIP model for both categories and search

CLIP embeds images and text into the same vector space. That single property lets one model do
two jobs:

- **Categorisation** is zero-shot: we write a short description of each category
  ("a shopping receipt", "a photo of a pet", ...) and pick whichever description is closest to
  the image. No training data or labelling is needed, and adding a category is just adding a
  sentence in `config.py`.
- **Search** embeds the user's query text and finds the nearest image vectors.

The alternative &mdash; a supervised image classifier plus a separate text-search model &mdash;
would mean collecting a labelled dataset and running two models. CLIP keeps the system small and
avoids any training step, at the cost of some accuracy on unusual images (which fall back to
"other").

## 2. Postgres + pgvector instead of a separate vector database

Embeddings are stored in the same Postgres database as the metadata, using the `pgvector`
extension. Similarity search is then a normal SQL query (`ORDER BY embedding <=> :query`) that can
use an index.

Keeping everything in one database is simpler to run and reason about than adding a dedicated
vector store (Qdrant, Milvus, etc.). For 100k images pgvector is more than fast enough; if the
library grew into the millions, the same queries would be sped up with an HNSW index without any
application changes.

## 3. Separate worker, talking through a job table

Ingestion is deliberately split from processing:

- The API only registers work (inserts `pending` image rows) and returns immediately, so a
  request never blocks on AI work.
- The worker polls for `pending` rows, processes them in batches, and marks them `done`.

The `status` column *is* the queue. This avoids pulling in Redis + Celery, which would be more
moving parts to deploy and explain. The trade-off is that polling is slightly less efficient than
a push-based queue, but at this scale it's negligible. Because the worker claims rows by flipping
their status first, you can run more than one worker for extra throughput.

## 4. InsightFace over face_recognition/dlib

The popular `face_recognition` library depends on dlib, which needs a C++ toolchain to compile and
frequently breaks Docker builds. InsightFace installs from a pip wheel with `onnxruntime`, downloads
its model at runtime, and is at least as accurate. Since "ease of deployment" is a goal, the
library that reliably `pip install`s wins.

## 5. Face grouping: DBSCAN + incremental attachment

We cluster face embeddings with **DBSCAN** (cosine distance) rather than k-means because we don't
know how many people there are, and DBSCAN can leave a one-off face ungrouped as "noise" instead of
forcing it into a cluster.

To keep person groups (and any names the user set) stable as new photos arrive, grouping happens in
two steps: first attach each new face to an existing person if it's close to that person's average
face, then cluster whatever is left into new people. A full re-cluster every time would be simpler
but would reshuffle IDs and lose names.

## 6. Scaling to 100,000+ images

The design targets large libraries in a few concrete ways:

- **Streamed ingestion** &mdash; folders are walked lazily and image rows are inserted in batches,
  so memory use stays flat regardless of library size.
- **Background, batched processing** &mdash; the API never does AI work inline; the worker handles
  it in configurable batches and can be scaled horizontally.
- **Indexed vector search** &mdash; search runs in Postgres via pgvector and benefits from a vector
  index rather than scanning every row in Python.
- **Pagination everywhere** &mdash; list endpoints always page, so responses stay small.

The one component that is intentionally simple is near-duplicate grouping: it compares new images
against one representative per existing group. That's fine for typical libraries; at extreme scale
you'd swap in a locality-sensitive-hash / BK-tree index over the perceptual hashes. This is called
out in the code so it's an obvious, isolated upgrade rather than a rewrite.

## 7. Portable vector column for testing

The vector column uses real `pgvector` on Postgres but falls back to storing the vector as JSON on
SQLite. This lets the whole test suite run on an in-memory-style SQLite database with the heavy AI
models stubbed out, so tests finish in seconds and need no GPU, Postgres, or downloaded models.
Production still gets proper, indexable vector search.

## Known limitations

- Zero-shot categories are convenient but not perfectly accurate; the confidence threshold and the
  category prompts in `config.py` are the knobs for tuning this.
- The models are CPU-only here, so the first run downloads them and processing throughput is modest.
  A GPU build would speed processing up substantially.
- Google Photos access is read-only ingestion; the app never modifies the user's library.
