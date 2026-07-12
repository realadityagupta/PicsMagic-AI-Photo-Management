# Copyright (c) 2026 Aditya Gupta. All rights reserved.
# Shared for academic evaluation only - see LICENSE for terms.

"""Group face embeddings into people using DBSCAN.

DBSCAN suits this problem well because we don't know in advance how many people
there are, and it can leave one-off faces ungrouped (as "noise") instead of
forcing them into a cluster. We use cosine distance since the embeddings are
unit-length.
"""

import numpy as np
from sklearn.cluster import DBSCAN


def cluster_faces(embeddings, eps: float, min_samples: int) -> list[int]:
    """Return a cluster label per embedding. Label -1 means "not grouped".

    Faces with the same label belong to the same person.
    """
    if not embeddings:
        return []
    matrix = np.asarray(embeddings, dtype=float)
    labels = DBSCAN(eps=eps, min_samples=min_samples, metric="cosine").fit_predict(matrix)
    return labels.tolist()
