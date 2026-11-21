import os
import sys

import cv2

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.face_utils import (
    detect_faces,
    largest_face,
    embed_raw,
    embed_face,
    cosine_score,
    recognizer
)

CAM_SOURCE = "http://192.168.10.4:8080/video"  # apna camera URL
THRESHOLD = 0.363

# Open camera
if isinstance(CAM_SOURCE, int):
    cap = cv2.VideoCapture(CAM_SOURCE, cv2.CAP_DSHOW)
else:
    cap = cv2.VideoCapture(CAM_SOURCE)

if not cap.isOpened():
    raise SystemExit("camera nahi khula")

ref_raw = None
ref_norm = None
printed_shape = False

print("Keys: r = set reference face, q = quit")

while True:
    ret, frame = cap.read()

    if not ret:
        break

    face = largest_face(detect_faces(frame))

    if face is not None:
        x, y, w, h = [int(v) for v in face[:4]]

        color = (0, 255, 0)
        text = "no reference (press r)"

        raw = embed_raw(frame, face)

        if not printed_shape:
            print("feature shape:", raw.shape)
            printed_shape = True

        emb = embed_face(frame, face)

        if ref_norm is not None:
            my_score = cosine_score(ref_norm, emb)

            cv_score = recognizer.match(
                ref_raw,
                raw,
                cv2.FaceRecognizerSF_FR_COSINE
            )

            same = my_score >= THRESHOLD

            color = (0, 255, 0) if same else (0, 0, 255)

            text = (
                f"mine {my_score:.3f} | "
                f"cv {cv_score:.3f} | "
                f"{'SAME' if same else 'DIFFERENT'}"
            )

        cv2.rectangle(
            frame,
            (x, y),
            (x + w, y + h),
            color,
            2
        )

        cv2.putText(
            frame,
            text,
            (x, max(y - 10, 20)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            color,
            2
        )

    cv2.imshow("embed", frame)

    key = cv2.waitKey(1) & 0xFF

    if key == ord("q"):
        break

    elif key == ord("r") and face is not None:
        ref_raw = embed_raw(frame, face)
        ref_norm = embed_face(frame, face)

        print("reference set")

cap.release()
cv2.destroyAllWindows()