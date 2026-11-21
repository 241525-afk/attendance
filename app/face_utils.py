"""Shared face utilities: detection (YuNet), alignment, and SFace recognizer."""

import os
import cv2
import numpy as np

# Project root
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

YUNET_PATH = os.path.join(
    ROOT, "models", "face_detection_yunet_2023mar.onnx"
)

SFACE_PATH = os.path.join(
    ROOT, "models", "face_recognition_sface_2021dec.onnx"
)

SCORE_THRESHOLD = 0.8
NMS_THRESHOLD = 0.3
TOP_K = 5000
MIN_FACE_WIDTH = 60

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
recognizer = cv2.FaceRecognizerSF.create(SFACE_PATH, "")

# Standard 112x112 reference landmarks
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


def detect_faces(frame):
    """Detect faces using YuNet."""

    h, w = frame.shape[:2]

    detector.setInputSize((w, h))

    _, faces = detector.detect(frame)

    if faces is None:
        return []

    return [
        face for face in faces
        if face[2] >= MIN_FACE_WIDTH
    ]


def largest_face(faces):
    """Return largest detected face."""

    if len(faces) == 0:
        return None

    return max(
        faces,
        key=lambda face: face[2] * face[3]
    )


def align_face(frame, face):
    """Align face using OpenCV built-in alignCrop."""

    return recognizer.alignCrop(frame, face)


def align_face_manual(frame, face):
    """Align face using a manual similarity transform."""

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
# Phase 7: Embedding and Matching
# --------------------------------------------------

def embed_raw(frame, face):
    """Detect-aligned face -> raw SFace feature, shape (1, 128)."""

    aligned = recognizer.alignCrop(frame, face)
    return recognizer.feature(aligned).copy()


def embed_face(frame, face):
    """Align -> embed -> L2 normalize. Returns a float32 vector of shape (128,)."""

    feat = embed_raw(frame, face).astype(np.float32).ravel()
    norm = np.linalg.norm(feat)

    return feat / norm if norm > 0 else feat


def cosine_score(f1, f2):
    """Cosine similarity of two L2-normalized embeddings."""

    return float(
        np.dot(
            np.asarray(f1).ravel(),
            np.asarray(f2).ravel()
        )
    )


print("Face utilities created successfully!")