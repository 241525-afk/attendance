
"""Project-wide settings.

Edit CAM_SOURCE when the phone's IP address changes.
Supports:
    - Phone IP Webcam
    - USB webcam
    - Built-in laptop webcam
"""

import cv2
import time


# --------------------------------------------------
# Camera configuration
# --------------------------------------------------

# Phone (IP Webcam) URL, or 0 / 1 for USB or built-in webcam
CAM_SOURCE = "http://192.168.10.4:8080/video"


# Camera connection settings
CAMERA_OPEN_TIMEOUT = 10
CAMERA_RETRY_DELAY = 1


# --------------------------------------------------
# Open Camera
# --------------------------------------------------

def open_camera():
    """Open phone IP Webcam or local webcam."""

    if isinstance(CAM_SOURCE, int):
        cap = cv2.VideoCapture(
            CAM_SOURCE,
            cv2.CAP_DSHOW
        )
    else:
        cap = cv2.VideoCapture(CAM_SOURCE)

    # Wait briefly for camera initialization
    start_time = time.time()

    while not cap.isOpened():
        if time.time() - start_time >= CAMERA_OPEN_TIMEOUT:
            cap.release()
            raise SystemExit(
                "Camera nahi khula. CAM_SOURCE aur camera connection check karo."
            )

        time.sleep(CAMERA_RETRY_DELAY)

    # Check whether camera can actually provide a frame
    ret, frame = cap.read()

    if not ret or frame is None:
        cap.release()
        raise SystemExit(
            "Camera connected hai lekin frame receive nahi ho raha."
        )

    print("Camera connected successfully!")

    return cap
