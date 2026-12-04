"""Scene clustering (stretch goal, owner: Evaluation). Not implemented yet.

Goal: group clips that show the same place, so the edit keeps only the best
one or two per group and stays varied. The embeddings can be reused as the
composition similarity for match cuts.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np


def embed_clip(path: Path) -> np.ndarray:
    """Return one embedding vector for a clip.

    Plan: sample a few frames, run a pretrained image encoder (CLIP or DINO),
    average and L2-normalise the features. Cache the result next to the scores.
    """
    raise NotImplementedError("clip embeddings are not implemented yet")


def cluster_clips(embeddings: dict[str, np.ndarray]) -> dict[str, int]:
    """Return {clip id: cluster id}.

    Plan: agglomerative clustering on cosine distance with a distance
    threshold, so the number of clusters does not have to be known in advance.
    """
    raise NotImplementedError("clustering is not implemented yet")
