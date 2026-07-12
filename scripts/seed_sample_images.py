# Copyright (c) 2026 Aditya Gupta. All rights reserved.
# Shared for academic evaluation only - see LICENSE for terms.

"""Create a small set of sample images to try PicsMagic without your own photos.

It writes a handful of generated pictures - including an exact copy and a
near-duplicate - into DATA_DIR/samples, then prints the folder to ingest.

Run inside the container:
    docker-compose run --rm api python scripts/seed_sample_images.py
"""

import os

import numpy as np
from PIL import Image, ImageDraw

from app.config import get_settings


def _gradient(color_a, color_b, size=256):
    """A simple two-colour gradient - gives each image a distinct look."""
    top = np.array(color_a, dtype=float)
    bottom = np.array(color_b, dtype=float)
    rows = np.linspace(0, 1, size)[:, None, None]
    arr = (top * (1 - rows) + bottom * rows).astype(np.uint8)
    arr = np.repeat(arr, size, axis=1)
    return Image.fromarray(arr)


def _document(text, size=256):
    """A white 'page' with some text, to exercise the document category."""
    img = Image.new("RGB", (size, size), "white")
    draw = ImageDraw.Draw(img)
    for i, line in enumerate(text.split("\n")):
        draw.text((15, 20 + i * 25), line, fill="black")
    return img


def main() -> None:
    out_dir = os.path.join(get_settings().data_dir, "samples")
    os.makedirs(out_dir, exist_ok=True)

    images = {
        "sunset.png": _gradient((255, 140, 0), (60, 0, 90)),
        "sunset_copy.png": _gradient((255, 140, 0), (60, 0, 90)),  # exact duplicate
        "ocean.png": _gradient((0, 120, 200), (0, 40, 90)),
        "forest.png": _gradient((30, 120, 40), (10, 60, 20)),
        "receipt.png": _document("STORE RECEIPT\nItem A   $4.00\nItem B   $2.50\nTOTAL   $6.50"),
        "prescription.png": _document("Rx\nPatient: John Doe\nTake 1 tablet daily\nDr. Smith"),
    }

    for name, img in images.items():
        img.save(os.path.join(out_dir, name))

    print(f"Wrote {len(images)} sample images to {out_dir}")
    print("Ingest them with:")
    print(f'  curl -X POST http://localhost:8000/ingest/local -H "Content-Type: application/json" -d \'{{"path": "{out_dir}"}}\'')


if __name__ == "__main__":
    main()
