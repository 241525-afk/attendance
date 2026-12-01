
import csv
import os
import sys
import time

import cv2
import numpy as np

# Add project root to Python path
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from app import db
from app.config import open_camera
from app.face_utils import (
    detect_faces,
    largest_face,
    align_face,
    embed_face,
    cosine_score
)
from app.quality import quality_details, MIN_QUALITY
from app.fusion import fuse_mean, fuse_weighted


# Configuration
BURST = 5

CONDITIONS = {
    ord("1"): "normal",
    ord("2"): "far",
    ord("3"): "side",
    ord("4"): "dark",
    ord("5"): "blur"
}

CSV_PATH = os.path.join(ROOT, "reports", "fusion_trials.csv")

COLUMNS = [
    "time",
    "condition",
    "label",
    "n_frames",
    "n_good",
    "mean_quality",
    "single_avg",
    "single_bestq",
    "mean_fused",
    "qw_fused"
]


# Load enrolled student
roll = input("Roll number of the ENROLLED person: ").strip()

student = db.get_student(roll_no=roll)

if student is None:
    sys.exit("Roll number not found.")

ref = student["embedding"]

print("Reference loaded for:", student["name"])


# Open camera
cap = open_camera()

recording = False
condition = "normal"
label = "genuine"

burst = []
rows = []
last = ""

print("\n" + "=" * 55)
print("FUSION EVALUATION")
print("=" * 55)

print("Controls:")
print("r = Start/stop recording")
print("1 = Normal condition")
print("2 = Far condition")
print("3 = Side condition")
print("4 = Dark condition")
print("5 = Blur condition")
print("g = Genuine label")
print("i = Impostor label")
print("q = Quit and save")
print("=" * 55)


try:
    while True:

        ret, frame = cap.read()

        if not ret:
            print("Camera frame not received.")
            break

        face = largest_face(detect_faces(frame))

        if face is not None:

            aligned = align_face(frame, face)

            q, parts, raw = quality_details(
                frame,
                face,
                aligned
            )

            emb = embed_face(frame, face)

            score = float(cosine_score(ref, emb))

            x, y, w, h = [int(v) for v in face[:4]]

            color = (
                (0, 255, 0)
                if q >= MIN_QUALITY
                else (0, 0, 255)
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
                f"Q {q:.2f}  Score {score:.2f}",
                (x, max(y - 10, 20)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                color,
                2
            )

            if recording:

                burst.append((emb, q, score))

                if len(burst) == BURST:

                    E = [b[0] for b in burst]
                    Q = [b[1] for b in burst]
                    S = [b[2] for b in burst]

                    # Method 1: Average single-frame scores
                    single_avg = float(np.mean(S))

                    # Method 2: Best-quality frame score
                    single_bestq = S[int(np.argmax(Q))]

                    # Method 3: Unweighted mean fusion
                    fm = fuse_mean(E)

                    # Method 4: Quality-weighted fusion
                    fq = fuse_weighted(E, Q)

                    row = [
                        time.strftime("%H:%M:%S"),
                        condition,
                        label,
                        BURST,
                        sum(v >= MIN_QUALITY for v in Q),
                        round(float(np.mean(Q)), 4),
                        round(single_avg, 4),
                        round(float(single_bestq), 4),
                        round(float(cosine_score(ref, fm)), 4)
                        if fm is not None else float("nan"),
                        round(float(cosine_score(ref, fq)), 4)
                        if fq is not None else float("nan")
                    ]

                    rows.append(row)

                    last = (
                        f"single {row[6]:.2f} | "
                        f"mean {row[8]:.2f} | "
                        f"QW {row[9]:.2f}"
                    )

                    print("Recorded burst:", len(rows), row)

                    burst = []

        # Display recording status
        status = (
            f"{'REC' if recording else 'idle'} "
            f"[{condition}/{label}] "
            f"bursts: {len(rows)}"
        )

        cv2.putText(
            frame,
            status,
            (10, 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 255),
            2
        )

        cv2.putText(
            frame,
            last,
            (10, 55),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 255),
            2
        )

        cv2.imshow("fusion eval", frame)

        key = cv2.waitKey(1) & 0xFF

        if key == ord("q"):
            break

        elif key == ord("r"):
            recording = not recording
            burst = []

            print(
                "Recording:",
                "ON" if recording else "OFF"
            )

        elif key == ord("g"):
            label = "genuine"
            burst = []
            print("Label: genuine")

        elif key == ord("i"):
            label = "impostor"
            burst = []
            print("Label: impostor")

        elif key in CONDITIONS:
            condition = CONDITIONS[key]
            burst = []
            print("Condition:", condition)

finally:

    cap.release()
    cv2.destroyAllWindows()


# Save collected results
if rows:

    os.makedirs(
        os.path.dirname(CSV_PATH),
        exist_ok=True
    )

    new_file = not os.path.exists(CSV_PATH)

    with open(CSV_PATH, "a", newline="") as f:

        writer = csv.writer(f)

        if new_file:
            writer.writerow(COLUMNS)

        writer.writerows(rows)

    print("\nSaved", len(rows), "bursts to:")
    print(CSV_PATH)

else:

    print("\nNo complete bursts recorded.")
