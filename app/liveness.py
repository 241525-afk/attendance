"""Pretrained liveness (anti-spoofing): MiniFASNetV2-SE ONNX model.

Decision uses the logit margin (logit_real - logit_spoof), NOT p_real,
because softmax saturates near 1.0 and hides the difference between
live and spoof. Verified on 451 live vs 809 screen-photo frames (one
person, one phone): div255 separated best.
"""

import os

import cv2
import numpy as np
import onnxruntime as ort


ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(ROOT, "models", "best_model.onnx")

INPUT_SIZE = 128
BBOX_EXPANSION = 1.5

# Verified experimentally in Phase 13 (div255 best; half/imagenet/raw failed).
NORM_MODE = "div255"
REAL_INDEX = 0

# Old probability threshold. Do NOT use in the pipeline (kept only for old scripts).
LIVENESS_THRESHOLD = 0.5

# Phase 13: margin-based decision. Tuned on the same data (optimistic),
# so re-check on new data before trusting it.
LIVENESS_MARGIN_THRESHOLD = 0.5

NORM_MODES = ["div255", "half", "imagenet", "raw"]

_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

_session = None
_input_name = None


def _get_session():
    global _session, _input_name

    if _session is None:
        _session = ort.InferenceSession(
            MODEL_PATH,
            providers=["CPUExecutionProvider"]
        )
        _input_name = _session.get_inputs()[0].name

    return _session, _input_name


def crop_face(frame, face, expansion=BBOX_EXPANSION, size=INPUT_SIZE):
    """Square crop around face with reflect padding."""

    h_img, w_img = frame.shape[:2]

    x, y, w, h = [float(v) for v in face[:4]]

    side = max(w, h) * expansion

    cx = x + w / 2.0
    cy = y + h / 2.0

    s = max(int(round(side)), 1)

    x1 = int(round(cx - side / 2.0))
    y1 = int(round(cy - side / 2.0))

    x2 = x1 + s
    y2 = y1 + s

    pad_l = max(0, -x1)
    pad_t = max(0, -y1)
    pad_r = max(0, x2 - w_img)
    pad_b = max(0, y2 - h_img)

    if pad_l or pad_t or pad_r or pad_b:
        frame = cv2.copyMakeBorder(
            frame,
            pad_t,
            pad_b,
            pad_l,
            pad_r,
            cv2.BORDER_REFLECT_101
        )

        x1 += pad_l
        x2 += pad_l
        y1 += pad_t
        y2 += pad_t

    crop = frame[y1:y2, x1:x2]

    interp = cv2.INTER_LANCZOS4 if s < size else cv2.INTER_AREA

    return cv2.resize(
        crop,
        (size, size),
        interpolation=interp
    )


def _preprocess(crop_bgr, norm_mode):
    rgb = cv2.cvtColor(
        crop_bgr,
        cv2.COLOR_BGR2RGB
    ).astype(np.float32)

    if norm_mode == "div255":
        x = rgb / 255.0

    elif norm_mode == "half":
        x = (rgb / 255.0 - 0.5) / 0.5

    elif norm_mode == "imagenet":
        x = (rgb / 255.0 - _MEAN) / _STD

    elif norm_mode == "raw":
        x = rgb

    else:
        raise ValueError(f"unknown norm mode {norm_mode}")

    return np.transpose(x, (2, 0, 1))[None].astype(np.float32)


def softmax(v):
    e = np.exp(v - np.max(v))
    return e / e.sum()


def liveness_logits(frame, face, norm_mode=None):
    """Raw model outputs (2 logits) for one face."""

    session, input_name = _get_session()

    x = _preprocess(
        crop_face(frame, face),
        norm_mode or NORM_MODE
    )

    out = session.run(None, {input_name: x})[0]

    return np.asarray(out).reshape(-1)[:2]


def liveness_score(frame, face):
    """Probability that the face is real, in [0, 1].

    WARNING: saturates (screen photos also give ~0.99). Do not use for the
    attendance decision; use liveness_margin() / is_live() instead.
    """

    return float(
        softmax(liveness_logits(frame, face))[REAL_INDEX]
    )


def liveness_margin(frame, face):
    """logit(real) - logit(spoof). Higher = more likely real."""

    lg = liveness_logits(frame, face)

    return float(lg[REAL_INDEX] - lg[1 - REAL_INDEX])


def is_live(margins, thr=LIVENESS_MARGIN_THRESHOLD):
    """Decide from the median margin of 10-15 frames (less noisy than 1 frame)."""

    if len(margins) == 0:
        return False

    return float(np.median(margins)) >= thr