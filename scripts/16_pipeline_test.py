import os, sys
import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from app import liveness, fusion
from app.config import open_camera
from app.pipeline import collect_window

cap = open_camera()
try:
    print("Preview window khulegi. SPACE = test shuru, q = band.")
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        cv2.imshow("preview", frame)
        k = cv2.waitKey(1) & 0xFF
        if k == ord("q"):
            raise SystemExit
        if k == ord(" "):
            break
    cv2.destroyAllWindows()

    for _ in range(15):      # warm-up
        cap.read()

    w = collect_window(cap, n_frames=12)
finally:
    cap.release()
    cv2.destroyAllWindows()

print("frames seen:", w["seen"], " skipped:", w["skipped"], " used:", len(w["embs"]))
if w["embs"]:
    print("quality min/mean/max:", np.min(w["quals"]), np.mean(w["quals"]), np.max(w["quals"]))
    print("margins:", [round(m, 1) for m in w["margins"]])
    print("margin median:", np.median(w["margins"]), " is_live:", liveness.is_live(w["margins"]))
    f = fusion.fuse_weighted(w["embs"], w["quals"])
    print("fused shape:", f.shape, " norm:", np.linalg.norm(f))