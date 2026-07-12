# Copyright (c) 2026 Aditya Gupta. All rights reserved.
# Shared for academic evaluation only - see LICENSE for terms.

"""Application settings, read from environment variables (or a .env file).

Keeping all the tunable knobs in one place makes it easy to change behaviour
without touching the logic, and makes the defaults easy to review.
"""

from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


# The text prompts CLIP compares each photo against for categorisation.
# CLIP is a zero-shot model: we describe each category in plain English and pick
# whichever description matches the image best. Editing these prompts is the main
# way to tune category accuracy, which is why they live next to the settings.
CATEGORY_PROMPTS: dict[str, str] = {
    "documents": "a scanned text document or a page of a form",
    "prescriptions": "a medical prescription or doctor's note",
    "receipts": "a shopping receipt or an invoice",
    "people": "a photo of one or more people",
    "travel": "a travel photo of scenery, a landmark or a city",
    "pets": "a photo of a pet animal such as a cat or a dog",
    "other": "a random everyday photo",
}


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # Database
    database_url: str = "postgresql+psycopg2://picsmagic:picsmagic@db:5432/picsmagic"

    # Filesystem location shared by the api and worker containers
    data_dir: str = "/data"

    # AI models
    clip_model_name: str = "clip-ViT-B-32"
    embedding_dim: int = 512  # both CLIP and the InsightFace model output 512-d vectors

    # Duplicate detection
    phash_max_distance: int = 5

    # Categorisation
    category_min_score: float = 0.20

    # Face clustering (DBSCAN)
    dbscan_eps: float = 0.35
    dbscan_min_samples: int = 2
    face_det_size: int = 640

    # Worker
    worker_batch_size: int = 32
    worker_poll_seconds: float = 2.0

    # Google Photos (optional)
    google_credentials_file: str = "/data/google_credentials.json"
    google_token_file: str = "/data/google_token.json"


@lru_cache
def get_settings() -> Settings:
    """Return a cached Settings instance (read once per process)."""
    return Settings()
