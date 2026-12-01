
import cv2
import time

print("Testing Iriun...")

for backend_name, backend in [
    ("DSHOW", cv2.CAP_DSHOW),
    ("MSMF", cv2.CAP_MSMF)
]:
    print(f"\nBackend: {backend_name}")

    cap = cv2.VideoCapture(1, backend)

    if not cap.isOpened():
        print("Camera open failed")
        cap.release()
        continue

    print("Camera opened!")

    for i in range(10):
        ret, frame = cap.read()

        if ret:
            print("Frame received:", frame.shape)
            break

        time.sleep(0.3)

    else:
        print("Camera opened but frame failed")

    cap.release()

print("\nTest complete")
