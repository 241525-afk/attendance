
"""Quality-weighted multi-frame embedding fusion."""
from collections import deque

import numpy as np

from app.quality import MIN_QUALITY

WINDOW = 5
MIN_FRAMES = 3
POWER = 1.0
MAX_MISSED = 5
SAME_PERSON_MIN = 0.2


def _unit(v):
    n = float(np.linalg.norm(v))
    return None if n < 1e-8 else (v / n).astype(np.float32)


def fuse_mean(embeddings):
    """Plain average of embeddings (no quality), re-normalized."""
    if len(embeddings) == 0:
        return None
    return _unit(np.mean(np.asarray(embeddings, dtype=np.float32), axis=0))


def fuse_weighted(embeddings, qualities, min_quality=MIN_QUALITY, power=POWER):
    """Quality-weighted average. Frames below min_quality are ignored."""
    if len(embeddings) == 0:
        return None

    E = np.asarray(embeddings, dtype=np.float32).reshape(len(embeddings), -1)
    q = np.asarray(qualities, dtype=np.float32)

    keep = q >= min_quality

    if not keep.any():
        return None

    w = q[keep] ** power

    return _unit((w[:, None] * E[keep]).sum(axis=0))


class FusionBuffer:
    """Sliding window of the most recent frames of ONE face."""

    def __init__(self, window=WINDOW, min_frames=MIN_FRAMES):
        self.embs = deque(maxlen=window)
        self.quals = deque(maxlen=window)
        self.min_frames = min_frames
        self.missed = 0

    def reset(self):
        self.embs.clear()
        self.quals.clear()
        self.missed = 0

    def add(self, emb, quality):
        current = self.fused()

        if current is not None and float(np.dot(current, emb)) < SAME_PERSON_MIN:
            self.reset()

        self.embs.append(emb)
        self.quals.append(float(quality))
        self.missed = 0

    def miss(self):
        self.missed += 1

        if self.missed > MAX_MISSED:
            self.reset()

    def n_good(self):
        return sum(q >= MIN_QUALITY for q in self.quals)

    def ready(self):
        return self.n_good() >= self.min_frames

    def fused(self):
        return fuse_weighted(list(self.embs), list(self.quals))
