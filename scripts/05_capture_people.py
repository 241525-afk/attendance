
import os
import cv2

CAM_SOURCE = "http://192.168.10.4:8080/video"  # Apna same camera URL

SAVE_DIR = os.path.join("data", "raw", "people")
os.makedirs(SAVE_DIR, exist_ok=True)

name = input("Person name (e.g. ali): ").strip().lower().replace(" ", "")

if not name:
    raise SystemExit("Name cannot be empty.")

ok = input(
    f"Does {name} agree to be photographed for this test? (y/n): "
).strip().lower()

if ok != "y":
    raise SystemExit("No consent, stopping.")

if isinstance(CAM_SOURCE, int):
    cap = cv2.VideoCapture(CAM_SOURCE, cv2.CAP_DSHOW)
else:
    cap = cv2.VideoCapture(CAM_SOURCE)

if not cap.isOpened():
    raise SystemExit("Camera nahi khula")

count = len([
    f for f in os.listdir(SAVE_DIR)
    if f.startswith(name + "_")
    and f.lower().endswith((".jpg", ".jpeg", ".png"))
])

print("SPACE = save photo | q = quit")

while True:
    ret, frame = cap.read()

    if not ret:
        print("Camera frame nahi mila.")
        break

    view = frame.copy()

    cv2.putText(
        view,
        f"{name}: {count} saved",
        (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 0),
        2
    )

    cv2.imshow("Capture People", view)

    key = cv2.waitKey(1) & 0xFF

    if key == ord("q"):
        break

    elif key == 32:
        count += 1

        path = os.path.join(
            SAVE_DIR,
            f"{name}_{count}.jpg"
        )

        saved = cv2.imwrite(path, frame)

        if saved:
            print("Saved:", path)
        else:
            count -= 1
            print("Photo save nahi hui!")

cap.release()
cv2.destroyAllWindows()

print(f"Total photos for {name}: {count}")
