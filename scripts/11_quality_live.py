
import csv
import os
import sys
import time

import cv2
import numpy as np

# Project root
ROOT = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)
sys.path.insert(0, ROOT)

# Project modules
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


# =====================================================
# 1. CONDITIONS
# =====================================================

CONDITIONS = {
    ord("1"): "normal",
    ord("2"): "far",
    ord("3"): "side",
    ord("4"): "dark",
    ord("5"): "blur"
}


# =====================================================
# 2. CSV CONFIGURATION
# =====================================================

CSV_PATH = os.path.join(
    ROOT, "reports", "quality_frames.csv"
)

COLUMNS = [
    "time",
    "condition",
    "blur_raw",
    "light_raw",
    "width_raw",
    "offset_raw",
    "blur_s",
    "light_s",
    "size_s",
    "pose_s",
    "quality",
    "genuine_score"
]


# =====================================================
# 3. OPTIONAL STUDENT REFERENCE
# =====================================================

ref = None

roll = input(
    "Roll number of an ENROLLED person "
    "to compare with (Enter to skip): "
).strip()

if roll:
    student = db.get_student(roll_no=roll)

    if student is None:
        print(
            "Roll number not found, "
            "continuing without a reference."
        )
    else:
        ref = student["embedding"]
        print("Reference loaded for", student["name"])


# =====================================================
# 4. CAMERA INITIALIZATION
# =====================================================

cap = open_camera()

recording = False
condition = "normal"
rows = []

print("\nCamera started!")
print("------------------------------------")
print("Controls:")
print("r = Start/stop recording")
print("1 = Normal")
print("2 = Far")
print("3 = Side")
print("4 = Dark")
print("5 = Blur")
print("q = Quit and save")
print("------------------------------------")


# =====================================================
# 5. LIVE CAMERA LOOP
# =====================================================

while True:

    ret, frame = cap.read()

    if not ret:
        print("Camera frame not received!")
        break

    face = largest_face(
        detect_faces(frame)
    )

    lines = []

    if face is not None:

        # Align detected face
        aligned = align_face(frame, face)

        # Calculate quality
        q, p, raw = quality_details(
            frame, face, aligned
        )

        # Optional genuine cosine score
        if ref is not None:
            genuine = cosine_score(
                ref,
                embed_face(frame, face)
            )
        else:
            genuine = float("nan")

        # Face bounding box
        x, y, w, h = [
            int(v) for v in face[:4]
        ]

        # Quality-based display color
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
            f"Q {q:.2f}",
            (x, max(y - 10, 20)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            color,
            2
        )

        # Normalized scores
        lines = [
            (
                f"blur {p['blur']:.2f} "
                f"light {p['light']:.2f} "
                f"size {p['size']:.2f} "
                f"pose {p['pose']:.2f}"
            ),

            (
                f"raw: blur {raw['blur']:.0f} "
                f"light {raw['light']:.0f} "
                f"width {raw['width']:.0f} "
                f"offset {raw['offset']:.2f}"
            )
        ]

        if ref is not None:
            lines.append(
                f"genuine score {genuine:.2f}"
            )

        # =============================================
        # 6. RECORD NUMERICAL DATA
        # =============================================

        if recording:

            rows.append([
                time.strftime("%H:%M:%S"),
                condition,

                round(raw["blur"], 2),
                round(raw["light"], 2),
                round(raw["width"], 2),
                round(raw["offset"], 4),

                round(p["blur"], 3),
                round(p["light"], 3),
                round(p["size"], 3),
                round(p["pose"], 3),

                round(q, 4),
                round(genuine, 4)
            ])

    else:

        cv2.putText(
            frame,
            "No face detected",
            (10, 80),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 0, 255),
            2
        )

    # =============================================
    # 7. DISPLAY INFORMATION
    # =============================================

    status = (
        f"{'REC' if recording else 'idle'} "
        f"[{condition}] rows: {len(rows)}"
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

    for i, text in enumerate(lines):

        cv2.putText(
            frame,
            text,
            (10, 55 + 25 * i),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 255, 255),
            2
        )

    cv2.imshow("quality", frame)

    # =============================================
    # 8. KEYBOARD CONTROLS
    # =============================================

    key = cv2.waitKey(1) & 0xFF

    if key == ord("q"):
        break

    elif key == ord("r"):
        recording = not recording

        print(
            "Recording:",
            "ON" if recording else "OFF"
        )

    elif key in CONDITIONS:

        condition = CONDITIONS[key]

        print("Condition:", condition)


# =====================================================
# 9. CLEANUP
# =====================================================

cap.release()
cv2.destroyAllWindows()


# =====================================================
# 10. SAVE CSV
# =====================================================

if rows:

    os.makedirs(
        os.path.dirname(CSV_PATH),
        exist_ok=True
    )

    new_file = not os.path.exists(CSV_PATH)

    with open(
        CSV_PATH,
        "a",
        newline=""
    ) as f:

        writer = csv.writer(f)

        if new_file:
            writer.writerow(COLUMNS)

        writer.writerows(rows)

    print(
        f"Saved {len(rows)} rows to {CSV_PATH}"
    )

else:

    print("No data recorded.")
