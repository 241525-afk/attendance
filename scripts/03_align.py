
import os
import sys
from datetime import datetime

import cv2
import numpy as np

# Add project root to Python path
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from app.face_utils import (
    detect_faces,
    largest_face,
    align_face,
    align_face_manual
)

CAM_SOURCE = "http://192.168.10.4:8080/video"

# Open camera
cap = cv2.VideoCapture(CAM_SOURCE)

if not cap.isOpened():
    raise SystemExit("Camera nahi khula!")

os.makedirs("data/raw", exist_ok=True)

printed_shape = False

print("Alignment started!")
print("Keys: s = save aligned faces, q = quit")

while True:

    ret, frame = cap.read()

    if not ret:
        print("Frame read failed!")
        break

    # Detect faces
    faces = detect_faces(frame)
    face = largest_face(faces)

    aligned = None
    aligned2 = None

    # Separate display frame
    display_frame = frame.copy()

    if face is not None:

        x, y, w, h = [int(v) for v in face[:4]]

        # IMPORTANT: Align using original clean frame
        aligned = align_face(frame, face)
        aligned2 = align_face_manual(frame, face)

        # Draw rectangle only on display copy
        cv2.rectangle(
            display_frame,
            (x, y),
            (x + w, y + h),
            (0, 255, 0),
            2
        )

        if not printed_shape:

            print("aligned.shape:", aligned.shape)

            if aligned2 is not None:
                print("manual shape:", aligned2.shape)

            printed_shape = True

        # Display both alignment results
        if aligned2 is not None:

            side = np.hstack([aligned, aligned2])

        else:

            side = np.hstack([
                aligned,
                np.zeros_like(aligned)
            ])

        side = cv2.resize(
            side,
            None,
            fx=2,
            fy=2
        )

        cv2.imshow(
            "Aligned: Left OpenCV | Right Manual",
            side
        )

    else:

        cv2.destroyWindow(
            "Aligned: Left OpenCV | Right Manual"
        )

    # Show camera with green rectangle
    cv2.imshow("Camera", display_frame)

    key = cv2.waitKey(1) & 0xFF

    # Quit program
    if key == ord("q"):
        break

    # Save aligned faces
    elif key == ord("s"):

        if face is None:
            print("No face detected! Cannot save.")
            continue

        print("S key detected! Saving clean images...")

        stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")

        path1 = os.path.join(
            "data", "raw",
            f"aligned_cv_{stamp}.jpg"
        )

        path2 = os.path.join(
            "data", "raw",
            f"aligned_manual_{stamp}.jpg"
        )

        result1 = cv2.imwrite(path1, aligned)

        result2 = False

        if aligned2 is not None:
            result2 = cv2.imwrite(path2, aligned2)

        print("OpenCV saved:", result1)
        print("Manual saved:", result2)

        if result1 and result2:
            print("Both clean aligned images saved successfully!")
        else:
            print("Some images could not be saved!")

# Release resources
cap.release()
cv2.destroyAllWindows()

print("Alignment closed!")
