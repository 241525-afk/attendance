"""Collect a window of frames: detect -> quality -> liveness margin -> embedding."""

import time

import numpy as np

from app import liveness, quality
from app.face_utils import detect_faces, largest_face, align_face, embed_face

DET_SCORE_MIN = 0.85


def collect_window(cap, n_frames=12, timeout=10.0):
    """Read frames until n_frames usable ones are collected (or timeout).

    Returns dict with lists: embs, quals, margins, and counts.
    Frames with no single face, low detector score, or quality < MIN_QUALITY are skipped.
    """
    embs, quals, margins = [], [], []
    seen = skipped = 0
    t0 = time.time()

    while len(embs) < n_frames and time.time() - t0 < timeout:
        ok, frame = cap.read()
        if not ok:
            break
        seen += 1

        faces = detect_faces(frame)
        face = largest_face(faces)
        if face is None or float(face[14]) < DET_SCORE_MIN:
            skipped += 1
            continue

        aligned = align_face(frame, face)
        q = quality.quality_score(frame, face, aligned)
        if q < quality.MIN_QUALITY:
            skipped += 1
            continue

        e = np.asarray(embed_face(frame, face), dtype=np.float32).reshape(-1)
        n = np.linalg.norm(e)
        if n > 0:
            e = e / n

        embs.append(e)
        quals.append(q)
        margins.append(liveness.liveness_margin(frame, face))

    return {"embs": embs, "quals": quals, "margins": margins,
            "seen": seen, "skipped": skipped}