import os
import sys
import time

import cv2
import numpy as np

from app.config import open_camera
from app import liveness
from app.face_utils import detect_faces, largest_face

label = sys.argv[1] if len(sys.argv) > 1 else "test"
out_dir = os.path.join("reports", "debug_crops", label)
os.makedirs(out_dir, exist_ok=True)

cap = open_camera()
margins = []
t0 = time.time()
while len(margins) < 40 and time.time() - t0 < 25:
    ok, frame = cap.read()
    if not ok:
        break
    face = largest_face(detect_faces(frame))
    if face is None:
        continue
    m = liveness.liveness_margin(frame, face)
    margins.append(m)
    w = int(face[2])
    print(f"{len(margins):2d}: margin={m:+7.2f}  face_w={w}px  det={float(face[14]):.2f}")
    if len(margins) % 5 == 0:
        cv2.imwrite(os.path.join(out_dir, f"{len(margins):02d}.png"),
                    liveness.crop_face(frame, face))
cap.release()

if margins:
    a = np.array(margins)
    print(f"\nN={len(a)} min={a.min():+.2f} median={np.median(a):+.2f} "
          f"max={a.max():+.2f} below0={np.mean(a < 0)*100:.0f}% below3={np.mean(a < 3)*100:.0f}%")