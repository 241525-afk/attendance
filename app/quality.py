
"""Simple face quality score in [0, 1] from blur, lighting, size and pose."""

import cv2
import numpy as np


# ============================================================
# 1. NORMALIZATION CONSTANTS
# ============================================================

# Blur: Laplacian variance
BLUR_MAX = 300.0

# Lighting: ideal grayscale mean range
LIGHT_OK_LOW = 90.0
LIGHT_OK_HIGH = 170.0

# Lighting: completely unacceptable boundaries
LIGHT_ZERO_LOW = 30.0
LIGHT_ZERO_HIGH = 230.0

# Face width in pixels
SIZE_MIN = 60.0
SIZE_MAX = 200.0

# Pose: nose offset / distance between eyes
POSE_MAX_OFFSET = 0.5


# ============================================================
# 2. QUALITY WEIGHTS
# ============================================================

W_BLUR = 0.35
W_LIGHT = 0.20
W_SIZE = 0.25
W_POSE = 0.20


# Frames below this score will be ignored
MIN_QUALITY = 0.3


# ============================================================
# 3. HELPER FUNCTION
# ============================================================

def _clip01(x):
    """Keep a value between 0 and 1."""
    return float(min(1.0, max(0.0, x)))


# ============================================================
# 4. RAW QUALITY MEASUREMENTS
# ============================================================

def measure(frame, face, aligned):
    """
    Measure raw blur, lighting, face size and pose.

    Returns:
        Dictionary containing raw measurements.
    """

    # Convert aligned face to grayscale
    gray = cv2.cvtColor(aligned, cv2.COLOR_BGR2GRAY)

    # Blur measurement
    blur = float(cv2.Laplacian(
        gray, cv2.CV_64F
    ).var())

    # Lighting measurement
    light = float(gray.mean())

    # Face bounding box width
    width = float(face[2])

    # Extract five facial landmarks
    lm = np.array(
        face[4:14],
        dtype=np.float32
    ).reshape(5, 2)

    # Midpoint between both eyes
    eye_mid_x = (lm[0][0] + lm[1][0]) / 2.0

    # Distance between eyes
    eye_dist = max(
        abs(lm[1][0] - lm[0][0]),
        1e-6
    )

    # Nose displacement from eye midpoint
    offset = float(
        abs(lm[2][0] - eye_mid_x) / eye_dist
    )

    return {
        "blur": blur,
        "light": light,
        "width": width,
        "offset": offset
    }


# ============================================================
# 5. LIGHTING SCORE
# ============================================================

def _light_score(mean):

    if LIGHT_OK_LOW <= mean <= LIGHT_OK_HIGH:
        return 1.0

    if mean < LIGHT_OK_LOW:
        return _clip01(
            (mean - LIGHT_ZERO_LOW) /
            (LIGHT_OK_LOW - LIGHT_ZERO_LOW)
        )

    return _clip01(
        (LIGHT_ZERO_HIGH - mean) /
        (LIGHT_ZERO_HIGH - LIGHT_OK_HIGH)
    )


# ============================================================
# 6. NORMALIZE ALL MEASUREMENTS
# ============================================================

def score_parts(raw):
    """
    Convert raw measurements into scores between 0 and 1.
    """

    return {
        "blur": _clip01(
            raw["blur"] / BLUR_MAX
        ),

        "light": _light_score(
            raw["light"]
        ),

        "size": _clip01(
            (raw["width"] - SIZE_MIN) /
            (SIZE_MAX - SIZE_MIN)
        ),

        "pose": _clip01(
            1.0 - raw["offset"] /
            POSE_MAX_OFFSET
        )
    }


# ============================================================
# 7. COMBINE QUALITY SCORES
# ============================================================

def combine(parts):
    """
    Calculate final weighted quality score.
    """

    return (
        W_BLUR * parts["blur"]
        + W_LIGHT * parts["light"]
        + W_SIZE * parts["size"]
        + W_POSE * parts["pose"]
    )


# ============================================================
# 8. COMPLETE QUALITY DETAILS
# ============================================================

def quality_details(frame, face, aligned):
    """
    Returns:
        quality: final quality score
        parts: normalized individual scores
        raw: original measurements
    """

    raw = measure(frame, face, aligned)

    parts = score_parts(raw)

    quality = combine(parts)

    return quality, parts, raw


# ============================================================
# 9. SIMPLE QUALITY SCORE
# ============================================================

def quality_score(frame, face, aligned):
    """
    Return only the final quality score.
    """

    return quality_details(
        frame, face, aligned
    )[0]
