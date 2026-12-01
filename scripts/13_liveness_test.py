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

# Naya CSV: purani rows (sirf div255) se mix nahi hogi
CSV_PATH = os.path.join(ROOT, "reports", "liveness_v2.csv")

COLUMNS = [
    "time", "type", "label", "norm_mode",
    "logit_0", "logit_1", "margin", "p_real", "real_index"
]

# Display ke liye margin threshold (raw mode mein 0 se shuru, baad mein tune hoga)
MARGIN_THRESHOLD = 3.0
DISPLAY_MODE = liveness.NORM_MODE      # abhi "raw"


cap = open_camera()

current = "live"
recording = False
rows = []

print("\nPHASE 13 - LIVENESS TEST (v2)")
print("=" * 45)
print("Keys:")
print("l = Live face")
print("d = Live face in dim light")
print("1 = Screen photo")
print("2 = Printed photo")
print("3 = Video replay")
print("r = Start/stop recording (all 4 modes saved per frame)")
print("p = Print logits for all modes (single frame)")
print("q = Quit and save")
print(f"Display mode: {DISPLAY_MODE}, margin threshold: {MARGIN_THRESHOLD}")

try:
    while True:

        ret, frame = cap.read()

        if not ret:
            print("Camera frame unavailable.")
            break

        face = largest_face(detect_faces(frame))

        if face is not None:

            # Screen par dikhane wala mode
            lg = liveness.liveness_logits(frame, face, DISPLAY_MODE)
            margin = float(lg[liveness.REAL_INDEX] - lg[1 - liveness.REAL_INDEX])
            is_real = margin >= MARGIN_THRESHOLD

            color = (0, 255, 0) if is_real else (0, 0, 255)

            x, y, w, h = [int(v) for v in face[:4]]

            cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)

            cv2.putText(
                frame,
                f"{'REAL' if is_real else 'SPOOF'} margin={margin:.1f}",
                (x, max(y - 10, 20)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2
            )

            cv2.putText(
                frame,
                f"{DISPLAY_MODE} logits [{lg[0]:.1f}, {lg[1]:.1f}]",
                (10, 60),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2
            )

            if recording:

                now = time.strftime("%H:%M:%S")

                # Har frame par saare modes record karo
                for mode in liveness.NORM_MODES:

                    m_lg = liveness.liveness_logits(frame, face, mode)
                    m_margin = float(
                        m_lg[liveness.REAL_INDEX] - m_lg[1 - liveness.REAL_INDEX]
                    )
                    m_p = float(
                        liveness.softmax(m_lg)[liveness.REAL_INDEX]
                    )

                    rows.append([
                        now,
                        current,
                        int(current in LIVE_TYPES),
                        mode,
                        round(float(m_lg[0]), 4),
                        round(float(m_lg[1]), 4),
                        round(m_margin, 4),
                        round(m_p, 4),
                        liveness.REAL_INDEX
                    ])

        cv2.putText(
            frame,
            f"{'REC' if recording else 'idle'} [{current}] rows: {len(rows)}",
            (10, 28),
            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2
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

            print(f"\nLogits for '{current}':")

            for mode in liveness.NORM_MODES:
                lg = liveness.liveness_logits(frame, face, mode)
                print(f"  {mode:9s} logits = [{lg[0]:8.3f}, {lg[1]:8.3f}]")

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
