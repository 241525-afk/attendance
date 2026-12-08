"""Phase 17.1: capture liveness data (full frames, saved as JPEG).

Usage:
  python -m scripts.17_capture_liveness <label> <attack> <person> <session>
  label  : real | spoof
  attack : live | phone | print | laptop
Saved to data/liveness/<label>/<attack>/<person>_<session>/
Move closer/farther and tilt a little while it captures. Q = stop early.
"""

import os
import sys
import time

import cv2

from app.config import open_camera
from app.face_utils import detect_faces, largest_face

N_TARGET = 150
GAP_SECONDS = 0.15
DET_MIN = 0.72


def main():
    if len(sys.argv) < 5:
        print(__doc__)
        return
    label, attack, person, session = sys.argv[1:5]
    out_dir = os.path.join("data", "liveness", label, attack, f"{person}_{session}")
    os.makedirs(out_dir, exist_ok=True)

    cap = open_camera()
    saved = 0
    last_t = 0.0
    while saved < N_TARGET:
        ok, frame = cap.read()
        if not ok:
            break
        face = largest_face(detect_faces(frame))
        show = frame.copy()
        if face is not None:
            x, y, w, h = [int(v) for v in face[:4]]
            cv2.rectangle(show, (x, y), (x + w, y + h), (255, 255, 255), 2)
            cv2.putText(show, f"face {w}px", (x, max(y - 8, 15)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            if float(face[14]) >= DET_MIN and time.time() - last_t >= GAP_SECONDS:
                cv2.imwrite(os.path.join(out_dir, f"{saved:04d}.jpg"), frame,
                            [cv2.IMWRITE_JPEG_QUALITY, 95])
                saved += 1
                last_t = time.time()
        cv2.putText(show, f"{label}/{attack}: {saved}/{N_TARGET}", (15, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        cv2.imshow("capture", show)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
    cap.release()
    cv2.destroyAllWindows()
    print(f"Saved {saved} frames to {out_dir}")


if __name__ == "__main__":
    main()
    