
"""Shared face utilities: YuNet detection, alignment and SFace recognition."""

import os
import cv2
import numpy as np


# --------------------------------------------------
# Project paths
# --------------------------------------------------

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

YUNET_PATH = os.path.join(
    ROOT,
    "models",
    "face_detection_yunet_2023mar.onnx"
)

SFACE_PATH = os.path.join(
    ROOT,
    "models",
    "face_recognition_sface_2021dec.onnx"
)


# --------------------------------------------------
# Detection configuration
# --------------------------------------------------

SCORE_THRESHOLD = 0.8
NMS_THRESHOLD = 0.3
TOP_K = 5000

MIN_FACE_WIDTH = 60


# --------------------------------------------------
# Model initialization
# --------------------------------------------------

if not os.path.exists(YUNET_PATH):
    raise FileNotFoundError(
        f"YuNet model not found: {YUNET_PATH}"
    )

if not os.path.exists(SFACE_PATH):
    raise FileNotFoundError(
        f"SFace model not found: {SFACE_PATH}"
    )


# Load YuNet detector
detector = cv2.FaceDetectorYN.create(
    YUNET_PATH,
    "",
    (320, 320),
    SCORE_THRESHOLD,
    NMS_THRESHOLD,
    TOP_K
)


# Load SFace recognizer
recognizer = cv2.FaceRecognizerSF.create(
    SFACE_PATH,
    ""
)


# --------------------------------------------------
# Standard 112x112 reference landmarks
# --------------------------------------------------

REF_POINTS = np.array(
    [
        [38.2946, 51.6963],
        [73.5318, 51.5014],
        [56.0252, 71.7366],
        [41.5493, 92.3655],
        [70.7299, 92.2041],
    ],
    dtype=np.float32,
)


# --------------------------------------------------
# Phase 4-5: Face Detection
# --------------------------------------------------

def detect_faces(frame):
    """Detect faces using YuNet."""

    if frame is None or frame.size == 0:
        return []

    h, w = frame.shape[:2]

    detector.setInputSize((w, h))

    _, faces = detector.detect(frame)

    if faces is None:
        return []

    return [
        face
        for face in faces
        if face[2] >= MIN_FACE_WIDTH
    ]


def largest_face(faces):
    """Return the largest detected face."""

    if len(faces) == 0:
        return None

    return max(
        faces,
        key=lambda face: face[2] * face[3]
    )


# --------------------------------------------------
# Phase 6: Face Alignment
# --------------------------------------------------

def align_face(frame, face):
    """Align face using OpenCV built-in alignCrop."""

    if frame is None or face is None:
        return None

    try:
        return recognizer.alignCrop(frame, face)

    except cv2.error:
        return None


def align_face_manual(frame, face):
    """Align face using a manual similarity transform."""

    if frame is None or face is None:
        return None

    landmarks = np.array(
        face[4:14],
        dtype=np.float32
    ).reshape(5, 2)

    M, _ = cv2.estimateAffinePartial2D(
        landmarks,
        REF_POINTS,
        method=cv2.LMEDS
    )

    if M is None:
        return None

    return cv2.warpAffine(
        frame,
        M,
        (112, 112)
    )


# --------------------------------------------------
# Phase 7: Face Embedding
# --------------------------------------------------

def embed_raw(frame, face):
    """
    Align face and extract raw SFace feature.

    Returns:
        float32 numpy array of shape (1, 128)
        or None if extraction fails.
    """

    aligned = align_face(frame, face)

    if aligned is None:
        return None

    try:
        feature = recognizer.feature(aligned)

        if feature is None:
            return None

        return feature.astype(np.float32).copy()

    except cv2.error:
        return None


def embed_face(frame, face):
    """
    Align -> embed -> L2 normalize.

    Returns:
        float32 vector of shape (128,)
        or None if extraction fails.
    """

    feat = embed_raw(frame, face)

    if feat is None:
        return None

    feat = feat.ravel().astype(np.float32)

    norm = np.linalg.norm(feat)

    if norm <= 0 or not np.isfinite(norm):
        return None

    return feat / norm


# --------------------------------------------------
# Face Matching
# --------------------------------------------------

def cosine_score(f1, f2):
    """Calculate cosine similarity between normalized embeddings."""

    if f1 is None or f2 is None:
        return 0.0

    f1 = np.asarray(f1, dtype=np.float32).ravel()
    f2 = np.asarray(f2, dtype=np.float32).ravel()

    if f1.shape != f2.shape:
        raise ValueError("Embedding dimensions do not match.")

    n1 = np.linalg.norm(f1)
    n2 = np.linalg.norm(f2)

    if n1 <= 0 or n2 <= 0:
        return 0.0

    return float(np.dot(f1, f2) / (n1 * n2))


print("Face utilities created successfully!")
