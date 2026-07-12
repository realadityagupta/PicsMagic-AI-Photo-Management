# Copyright (c) 2026 Aditya Gupta. All rights reserved.
# Shared for academic evaluation only - see LICENSE for terms.

"""Face detection and recognition using InsightFace.

InsightFace gives us, for every face in an image, a bounding box and a 512-d
embedding. Faces of the same person produce similar embeddings, which is what
lets us group them later (see clustering.py).

We chose InsightFace over the popular `face_recognition`/dlib combo because it
installs cleanly with pip (no C++ build step), which keeps the Docker build
reliable. Like the CLIP model, it is loaded lazily.
"""

from functools import lru_cache

import numpy as np


class FaceDetector:
    def __init__(self, det_size: int):
        from insightface.app import FaceAnalysis

        # buffalo_l is a good general-purpose detection + recognition bundle.
        self._app = FaceAnalysis(name="buffalo_l", providers=["CPUExecutionProvider"])
        self._app.prepare(ctx_id=0, det_size=(det_size, det_size))

    def detect(self, pil_image) -> list[dict]:
        # InsightFace expects a BGR numpy array; PIL gives us RGB, so flip channels.
        rgb = np.asarray(pil_image.convert("RGB"))
        bgr = rgb[:, :, ::-1]

        results = []
        for face in self._app.get(bgr):
            results.append(
                {
                    # normed_embedding is already unit-length, ideal for cosine distance.
                    "embedding": np.asarray(face.normed_embedding, dtype=float),
                    "bbox": [int(x) for x in face.bbox],
                    "det_score": float(face.det_score),
                }
            )
        return results


@lru_cache
def get_detector() -> FaceDetector:
    from app.config import get_settings

    return FaceDetector(get_settings().face_det_size)


def detect_faces(pil_image) -> list[dict]:
    """Return a list of {embedding, bbox, det_score} for each face found."""
    return get_detector().detect(pil_image)
