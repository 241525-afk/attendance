
"""Project-wide settings.
Edit CAM_SOURCE when the phone's IP address changes.
"""

import cv2

# Phone (IP Webcam) URL, or 0 / 1 for USB or built-in webcam
CAM_SOURCE = "http://192.168.10.4:8080/video"


def open_camera():
    if isinstance(CAM_SOURCE, int):
        cap = cv2.VideoCapture(CAM_SOURCE, cv2.CAP_DSHOW)
    else:
        cap = cv2.VideoCapture(CAM_SOURCE)

    if not cap.isOpened():
        raise SystemExit("camera nahi khula")

    return cap
