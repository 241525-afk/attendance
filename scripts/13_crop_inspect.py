import os
import sys
import cv2

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)




from app.config import open_camera
from app.face_utils import detect_faces, largest_face
from app.liveness import crop_face

cap = open_camera()

os.makedirs("reports/crops", exist_ok=True)

print("Press S to save face crop")
print("Press Q to quit")

while True:
    ret, frame = cap.read()

    if not ret:
        break

    face = largest_face(detect_faces(frame))

    if face is not None:
        crop = crop_face(frame, face)

        cv2.imshow("Face Crop", crop)

        cv2.rectangle(
            frame,
            (int(face[0]), int(face[1])),
            (int(face[0] + face[2]), int(face[1] + face[3])),
            (0, 255, 0), 2
        )

    cv2.imshow("IP Webcam", frame)

    key = cv2.waitKey(1) & 0xFF

    if key == ord("s") and face is not None:
        cv2.imwrite("reports/crops/live_crop.png", crop)
        print("Crop saved successfully!")

    elif key == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
