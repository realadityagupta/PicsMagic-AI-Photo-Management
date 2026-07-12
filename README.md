# PicsMagic

An AI-powered photo management platform. Point it at a local folder (or your Google Photos
library) and it will de-duplicate your images, sort them into categories, group photos by the
people in them, and let you search everything in plain English &mdash; e.g. *"receipts"* or
*"my dog at the beach"*.

Everything runs locally with open-source models. No API keys, no cloud costs &mdash; just
`docker-compose up`.

> **&copy; 2026 Aditya Gupta. All rights reserved.** This project is shared for academic evaluation
> only. It may not be used, copied, modified, distributed, or sold without the author's written
> permission. See [LICENSE](LICENSE).

## What it does

- **Connects to local folders and Google Photos** through a common source interface.
- **Finds duplicates** &mdash; exact copies (byte hash) and near-duplicates (perceptual hash, so it
  catches resized / re-compressed versions of the same picture).
- **Auto-categorizes** each photo into: documents, prescriptions, receipts, people, travel,
  pets, or other.
- **Groups faces** &mdash; clusters photos by the individual people that appear in them.
- **Natural-language search** &mdash; describe what you want and get the closest matching photos.
- **Scales** &mdash; designed to handle 100,000+ images (see the design notes).

## How it works (short version)

A single AI model (CLIP) turns every image into a vector. That one vector powers both the
category guess and text search. A perceptual hash handles near-duplicates, and a face model
(InsightFace) plus clustering handles the people grouping. Results live in Postgres with the
`pgvector` extension, so similarity search is a normal SQL query.

The API accepts photos and returns immediately; a separate **worker** process does the heavy AI
work in the background. That split is what lets it stay responsive at large scale.

For the full picture see [`docs/architecture.md`](docs/architecture.md) and
[`docs/design-decisions.md`](docs/design-decisions.md).

## Tech stack

| Area | Tool |
|------|------|
| API | FastAPI (Python 3.11) |
| Database | PostgreSQL 16 + pgvector |
| Image + text embeddings | CLIP (`clip-ViT-B-32` via sentence-transformers) |
| Near-duplicate detection | Perceptual hash (imagehash) |
| Face detection / recognition | InsightFace (buffalo_l) + DBSCAN clustering |
| Background processing | Standalone worker polling a job table |
| Containerisation | Docker + docker-compose |
| Tests | pytest |

## Getting started

### Prerequisites
- Docker and Docker Compose.
- ~3 GB free disk (the AI models are downloaded on first run).

### Run it
```bash
git clone <your-repo-url> picsmagic
cd picsmagic
cp .env.example .env          # defaults work out of the box
docker-compose up --build
```

When it's ready:
- API docs (Swagger):  http://localhost:8000/docs
- Web UI:              http://localhost:8000/

> The first build/run is slow because it downloads the CLIP and face models. Later starts are fast.

### Try it with sample photos
```bash
# create a small demo set inside the container
docker-compose run --rm api python scripts/seed_sample_images.py

# then ingest them
curl -X POST http://localhost:8000/ingest/local \
     -H "Content-Type: application/json" \
     -d '{"path": "/data/samples"}'
```

To use your own photos, drop them into the `./data` folder (which is mounted at `/data` in the
container) and ingest that path.

## API usage

| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | `/ingest/local` | Ingest all images under a folder path |
| POST | `/ingest/google` | Ingest from Google Photos (needs OAuth setup &mdash; see below) |
| GET  | `/jobs/{id}` | Check ingestion / processing progress |
| GET  | `/images?category=receipts&page=1` | List images, filterable by category |
| GET  | `/images/{id}` | Image details |
| GET  | `/images/{id}/thumbnail` | JPEG thumbnail |
| GET  | `/categories` | All categories with photo counts |
| GET  | `/duplicates` | Groups of exact and near-duplicate images |
| GET  | `/people` | Face groups (people) |
| GET  | `/people/{id}` | Photos of one person |
| PATCH| `/people/{id}` | Rename a person |
| GET  | `/search?q=dog on the beach` | Natural-language search |

Full request/response schemas are in Swagger (`/docs`) and the Postman collection under
[`postman/`](postman/).

Example search:
```bash
curl "http://localhost:8000/search?q=medical%20prescription"
```

## Connecting Google Photos (optional)

Google Photos needs a one-time OAuth setup, so it's optional &mdash; the local-folder path
demonstrates every feature without it.

1. In the Google Cloud Console, create a project and enable the **Photos Library API**.
2. Create an **OAuth 2.0 Client ID** (Desktop app) and download it as `credentials.json`.
3. Put it at the path set by `GOOGLE_CREDENTIALS_FILE` in your `.env` (default `/data/google_credentials.json`).
4. Call `POST /ingest/google` and follow the printed link once to authorise.

## Running the tests
```bash
# inside Docker
docker-compose run --rm api pytest

# or locally (only needs the light dependencies, not torch/insightface)
pip install -r requirements.txt
pytest
```
The tests stub the heavy AI models and run against SQLite, so the suite finishes in seconds and
needs no GPU, Postgres or model downloads.

## Project layout
```
app/
  main.py           FastAPI app + startup
  config.py         all tunable settings and category prompts
  database.py       engine, session, portable vector column
  models.py         ORM models (Image, Face, Person, IngestJob)
  schemas.py        API request/response models
  routers/          one module per endpoint group
  sources/          local folder + Google Photos connectors
  ai/               embeddings, categorize, dedupe, faces, clustering, search
  worker/           background processing pipeline + loop
  web/static/       minimal web UI
tests/              pytest suite (+ generated fixtures)
docs/               architecture diagram + design decisions
postman/            Postman collection
scripts/            sample-data helper
LICENSE             usage terms (all rights reserved)
```

## Limitations
- Category accuracy depends on CLIP's zero-shot guesses; unusual images may land in "other".
- The first run is heavy (model downloads, CPU-only torch).
- Google Photos is read-only ingestion (no write-back).

## License &amp; usage

&copy; 2026 Aditya Gupta. **All rights reserved.**

This repository is shared **solely for academic evaluation**. You may view, clone, and run it to
review and grade the submission. You may **not** use it (in whole or in part) in any product or
service, copy, republish, modify, distribute, or use it commercially without the author's prior
written permission. Full terms are in [LICENSE](LICENSE).

If you'd like to reuse any part of this work, please get in touch first.
