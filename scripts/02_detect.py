
import cv2
import time

# ==============================
# CONFIGURATION
# ==============================

CAM_SOURCE = "http://192.168.10.4:8080/video"

MODEL_PATH = "models/face_detection_yunet_2023mar.onnx"

SCORE_THRESHOLD = 0.8
NMS_THRESHOLD = 0.3
TOP_K = 5000


# ==============================
# LOAD FACE DETECTOR
# ==============================

detector = cv2.FaceDetectorYN.create(
    MODEL_PATH,
    "",
    (320, 320),
    SCORE_THRESHOLD,
    NMS_THRESHOLD,
    TOP_K
)


# ==============================
# FACE DETECTION
# ==============================

def detect_faces(frame):

    height, width = frame.shape[:2]

    detector.setInputSize((width, height))

    _, faces = detector.detect(frame)

    return faces


# ==============================
# LARGEST FACE
# ==============================

def largest_face(faces):

    if faces is None or len(faces) == 0:
        return None

    return max(
        faces,
        key=lambda face: face[2] * face[3]
    )


# ==============================
# DRAW FACE BOXES AND DOTS
# ==============================

def draw_faces(frame, faces):

    if faces is None:
        return frame

    for face in faces:

        x, y, w, h = face[:4].astype(int)

        score = face[14]

        # Face rectangle
        cv2.rectangle(
            frame,
            (x, y),
            (x + w, y + h),
            (0, 255, 0),
            2
        )

        # Confidence score
        cv2.putText(
            frame,
            f"{score:.2f}",
            (x, max(y - 10, 20)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2
        )

        # Five facial landmarks
        colors = [
            (255, 0, 0),    # Eye 1 - Blue
            (0, 0, 255),    # Eye 2 - Red
            (0, 255, 0),    # Nose - Green
            (255, 0, 255),  # Mouth 1 - Magenta
            (0, 255, 255)   # Mouth 2 - Yellow
        ]

        for i, color in enumerate(colors):

            px = int(face[4 + i * 2])
            py = int(face[5 + i * 2])

            cv2.circle(
                frame,
                (px, py),
                4,
                color,
                -1
            )

    return frame


# ==============================
# OPEN CAMERA
# ==============================

print("Connecting to IP Webcam...")

cap = cv2.VideoCapture(CAM_SOURCE)

if not cap.isOpened():
    raise SystemExit("Camera connection failed!")

print("IP Webcam connected successfully!")
print("Face Detection Started!")


# ==============================
# MAIN LOOP
# ==============================

while True:

    ret, frame = cap.read()

    if not ret:
        print("Frame read failed!")
        break

    start_time = time.time()

    faces = detect_faces(frame)

    detect_time = (time.time() - start_time) * 1000

    face_count = 0 if faces is None else len(faces)

    frame = draw_faces(frame, faces)

    # Display information
    cv2.putText(
        frame,
        f"faces: {face_count}  detect: {detect_time:.1f} ms  thr: {SCORE_THRESHOLD:.1f}",
        (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (0, 255, 255),
        2
    )

    cv2.imshow("Phase 5 - Face Detection", frame)

    key = cv2.waitKey(1) & 0xFF

    # Threshold controls
    if key == ord("1"):

        SCORE_THRESHOLD = 0.6
        detector.setScoreThreshold(SCORE_THRESHOLD)
        print("Threshold:", SCORE_THRESHOLD)

    elif key == ord("2"):

        SCORE_THRESHOLD = 0.8
        detector.setScoreThreshold(SCORE_THRESHOLD)
        print("Threshold:", SCORE_THRESHOLD)

    elif key == ord("3"):

        SCORE_THRESHOLD = 0.9
        detector.setScoreThreshold(SCORE_THRESHOLD)
        print("Threshold:", SCORE_THRESHOLD)

    elif key == ord("q"):
        break


# ==============================
# CLEANUP
# ==============================

cap.release()
cv2.destroyAllWindows()

print("Face Detection Closed!")
