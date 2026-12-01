
import csv
import os
import sys
import time

import cv2

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from app import liveness
from app.config import open_camera
from app.face_utils import detect_faces, largest_face


TYPES = {
    ord("l"): "live",
    ord("d"): "live_dim",
    ord("1"): "screen_photo",
    ord("2"): "print",
    ord("3"): "replay",
}

LIVE_TYPES = {"live", "live_dim"}

CSV_PATH = os.path.join(ROOT, "reports", "liveness_scores.csv")

COLUMNS = [
    "time", "type", "label", "p_real",
    "logit_0", "logit_1", "norm_mode", "real_index"
]


cap = open_camera()

current = "live"
recording = False
rows = []

print("\nPHASE 13 - LIVENESS TEST")
print("=" * 45)

print("Keys:")
print("l = Live face")
print("d = Live face in dim light")
print("1 = Screen photo")
print("2 = Printed photo")
print("3 = Video replay")
print("r = Start/stop recording")
print("p = Test all normalization modes")
print("q = Quit and save")

try:
    while True:

        ret, frame = cap.read()

        if not ret:
            print("Camera frame unavailable.")
            break

        face = largest_face(detect_faces(frame))

        if face is not None:

            logits = liveness.liveness_logits(frame, face)

            p = float(
                liveness.softmax(logits)[liveness.REAL_INDEX]
            )

            is_real = p >= liveness.LIVENESS_THRESHOLD

            color = (0, 255, 0) if is_real else (0, 0, 255)

            x, y, w, h = [int(v) for v in face[:4]]

            cv2.rectangle(
                frame,
                (x, y),
                (x + w, y + h),
                color,
                2
            )

            cv2.putText(
                frame,
                f"{'REAL' if is_real else 'SPOOF'} p={p:.2f}",
                (x, max(y - 10, 20)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                color,
                2
            )

            cv2.putText(
                frame,
                f"logits [{logits[0]:.2f}, {logits[1]:.2f}]",
                (10, 60),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 255),
                2
            )

            if recording:

                rows.append([
                    time.strftime("%H:%M:%S"),
                    current,
                    int(current in LIVE_TYPES),
                    round(p, 4),
                    round(float(logits[0]), 4),
                    round(float(logits[1]), 4),
                    liveness.NORM_MODE,
                    liveness.REAL_INDEX
                ])

        cv2.putText(
            frame,
            f"{'REC' if recording else 'idle'} [{current}] rows: {len(rows)}",
            (10, 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 255),
            2
        )

        cv2.imshow("liveness test", frame)

        key = cv2.waitKey(1) & 0xFF

        if key == ord("q"):
            break

        elif key == ord("r"):
            recording = not recording
            print("Recording:", recording)

        elif key in TYPES:
            current = TYPES[key]
            print("Selected:", current)

        elif key == ord("p") and face is not None:

            print(f"\nRaw logits for '{current}':")

            for mode in liveness.NORM_MODES:

                lg = liveness.liveness_logits(
                    frame,
                    face,
                    mode
                )

                print(
                    f"  {mode:9s} "
                    f"logits = [{lg[0]:8.3f}, {lg[1]:8.3f}]"
                )

finally:

    cap.release()
    cv2.destroyAllWindows()


if rows:

    os.makedirs(os.path.dirname(CSV_PATH), exist_ok=True)

    new_file = not os.path.exists(CSV_PATH)

    with open(CSV_PATH, "a", newline="") as f:

        writer = csv.writer(f)

        if new_file:
            writer.writerow(COLUMNS)

        writer.writerows(rows)

    print(f"Saved {len(rows)} rows to {CSV_PATH}")

else:
    print("No recorded rows.")
