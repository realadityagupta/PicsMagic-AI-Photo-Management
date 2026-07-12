# Copyright (c) 2026 Aditya Gupta. All rights reserved.
# Shared for academic evaluation only - see LICENSE for terms.

"""Ingest images from a local directory tree.

We walk the folder lazily (yielding one file at a time) so that pointing this at
a directory with 100k+ images doesn't load them all into memory at once.
"""

import os
from collections.abc import Iterator

from app.sources.base import PhotoItem, PhotoSource

# File extensions we treat as images.
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".gif", ".bmp", ".webp", ".tiff"}


class LocalFolderSource(PhotoSource):
    def __init__(self, root: str):
        self.root = root

    def iter_items(self) -> Iterator[PhotoItem]:
        for dirpath, _dirnames, filenames in os.walk(self.root):
            for name in filenames:
                if os.path.splitext(name)[1].lower() in IMAGE_EXTENSIONS:
                    full_path = os.path.join(dirpath, name)
                    # ref is the path itself, so the worker can read it directly.
                    yield PhotoItem(ref=full_path, filename=name)
