# Copyright (c) 2026 Aditya Gupta. All rights reserved.
# Shared for academic evaluation only - see LICENSE for terms.

"""Common interface for every photo source.

A source just needs to yield PhotoItems. This lets the ingest code treat local
folders and Google Photos identically - add a new source by implementing this
one method.
"""

from abc import ABC, abstractmethod
from collections.abc import Callable, Iterator
from dataclasses import dataclass


@dataclass
class PhotoItem:
    ref: str  # local file path, or the Google media item id
    filename: str
    # Optional custom byte loader (used by remote sources). If not set, `ref` is
    # assumed to be a readable local file path.
    loader: Callable[[], bytes] | None = None

    def read_bytes(self) -> bytes:
        if self.loader is not None:
            return self.loader()
        with open(self.ref, "rb") as fh:
            return fh.read()


class PhotoSource(ABC):
    @abstractmethod
    def iter_items(self) -> Iterator[PhotoItem]:
        """Yield every photo available from this source."""
        raise NotImplementedError
