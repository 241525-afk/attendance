import cv2
import time
import os
from datetime import datetime

# IP Webcam URL
CAM_SOURCE = "http://192.168.10.4:8080/video"

os.makedirs("data/raw", exist_ok=True)


def open_camera():
    print("Connecting to IP Webcam...")

    cap = cv2.VideoCapture(CAM_SOURCE)

    if cap.isOpened():
        print("IP Webcam connected successfully!")
        return cap

    cap.release()
    print("Camera connection failed!")
    return None


cap = open_camera()

if cap is None:
    raise SystemExit("IP Webcam nahi khula!")

print("IP Webcam Attendance Camera Started!")

prev_time = time.time()
failed_reads = 0

while True:

    ret, frame = cap.read()

    if not ret:
        failed_reads += 1
        print("Frame read failed:", failed_reads)

        if failed_reads >= 10:

            print("Stream lost! Reconnecting...")

            cap.release()
            time.sleep(2)

            cap = open_camera()

            if cap is None:
                time.sleep(3)
                cap = open_camera()

            if cap is None:
                continue

            failed_reads = 0
            prev_time = time.time()

        time.sleep(0.1)
        continue

    failed_reads = 0

    # FPS
    now = time.time()
    fps = 1 / (now - prev_time) if now > prev_time else 0
    prev_time = now

    # FPS display
    cv2.putText(
        frame,
        f"FPS: {fps:.1f}",
        (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 0),
        2
    )

    # Show video
    cv2.imshow("IP Webcam Attendance Camera", frame)

    key = cv2.waitKey(1) & 0xFF

    # Quit
    if key == ord("q"):
        break

    # Save photo
    elif key == ord("s"):

        filename = datetime.now().strftime(
            "data/raw/frame_%Y%m%d_%H%M%S.jpg"
        )

        cv2.imwrite(filename, frame)
        print("Photo saved:", filename)


cap.release()
cv2.destroyAllWindows()

print("Camera closed.")