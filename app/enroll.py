
"""Enrollment: capture frames, build a student template, store it in the database."""

import os
import re
import sys
import time

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from app import db
from app.config import open_camera
from app.face_utils import detect_faces, embed_face

MODEL_NAME = "sface"
FORM_VERSION = "v1"

NUM_FRAMES = 10
FRAME_INTERVAL = 0.6
MIN_FACE_SCORE = 0.85
MIN_ACCEPTED = 5
DUPLICATE_THRESHOLD = 0.5

PROMPTS = [
    "Look straight",
    "Look straight",
    "Turn slightly LEFT",
    "Turn slightly RIGHT",
    "Look UP a little",
    "Look DOWN a little",
    "Smile",
    "Look straight",
    "Look straight",
    "Look straight",
]


def capture_embeddings():
    """Collect face embeddings from the camera."""

    cap = open_camera()
    embeddings = []
    started = False
    attempts = 0
    last_time = 0.0

    try:
        while True:
            ret, frame = cap.read()

            if not ret:
                print("Camera frame read failed.")
                break

            view = frame.copy()
            faces = detect_faces(frame)

            for f in faces:
                x, y, w, h = [int(v) for v in f[:4]]
                cv2.rectangle(
                    view,
                    (x, y),
                    (x + w, y + h),
                    (0, 255, 0),
                    2
                )

            if not started:
                msg = "Press SPACE to start (q to cancel)"

            else:
                prompt = PROMPTS[len(embeddings) % len(PROMPTS)]
                msg = f"{prompt} [{len(embeddings)}/{NUM_FRAMES}]"

                now = time.time()

                if now - last_time >= FRAME_INTERVAL:
                    last_time = now
                    attempts += 1

                    if (
                        len(faces) == 1
                        and float(faces[0][14]) >= MIN_FACE_SCORE
                    ):
                        embeddings.append(embed_face(frame, faces[0]))

                    if (
                        len(embeddings) >= NUM_FRAMES
                        or attempts >= NUM_FRAMES * 3
                    ):
                        break

            cv2.putText(
                view,
                msg,
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 255),
                2
            )

            cv2.imshow("enrollment", view)

            key = cv2.waitKey(1) & 0xFF

            if key == ord("q"):
                embeddings = []
                break

            if key == 32 and not started:
                started = True
                last_time = time.time()

    finally:
        cap.release()
        cv2.destroyAllWindows()

    return embeddings


def enroll():

    db.init_db()

    name = input("Student name: ").strip()
    roll_no = input("Roll number: ").strip()

    if not name or not roll_no:
        print("Name and roll number are required.")
        return

    if db.get_student(roll_no=roll_no):
        print(f"Roll number {roll_no} is already enrolled.")
        return

    operator = (
        input("Your name (who is enrolling): ").strip()
        or "admin"
    )

    # Consent verification
    ok = input(
        f"Has {name} signed the consent form ({FORM_VERSION})? (y/n): "
    ).strip().lower()

    if ok != "y":
        print("No consent. Enrollment cancelled.")

        db.log_audit(
            operator,
            "enroll_refused",
            f"roll_no={roll_no} reason=no_consent"
        )
        return

    consent_at = time.strftime("%Y-%m-%dT%H:%M:%S")

    # Course selection
    course_code = input(
        "Course code to add to roster (Enter to skip): "
    ).strip()

    course_id = None

    if course_code:
        course = db.get_course_by_code(course_code)

        if course is None:
            course_name = input(
                f"Course {course_code} does not exist. Course name: "
            ).strip()

            course_id = db.add_course(
                course_code,
                course_name or course_code
            )
        else:
            course_id = course["id"]

    print("\nCamera window will open.")
    print("Press SPACE to start or q to cancel.")

    embeddings = capture_embeddings()

    if len(embeddings) < MIN_ACCEPTED:
        print(
            f"Only {len(embeddings)} good frames. "
            f"Need at least {MIN_ACCEPTED}. Enrollment failed."
        )
        return

    # Build normalized template
    template = np.mean(
        np.stack(embeddings),
        axis=0
    )

    norm = np.linalg.norm(template)

    if norm < 1e-10:
        print("Invalid embedding. Enrollment cancelled.")
        return

    template = (template / norm).astype(np.float32)

    # Duplicate check
    ids, names, matrix = db.get_all_embeddings(MODEL_NAME)

    if len(ids) > 0:
        scores = matrix @ template

        best = int(scores.argmax())

        if scores[best] > DUPLICATE_THRESHOLD:

            print(
                f"WARNING: possible duplicate of '{names[best]}' "
                f"(score {scores[best]:.3f})."
            )

            if input("Continue anyway? (y/n): ").strip().lower() != "y":
                print("Enrollment cancelled.")
                return

    # Save student
    student_id = db.add_student(
        name,
        roll_no,
        template,
        num_frames=len(embeddings),
        consent_at=consent_at,
        model_name=MODEL_NAME
    )

    db.add_consent(student_id, FORM_VERSION)

    if course_id is not None:
        db.add_to_roster(course_id, student_id)

    db.log_audit(
        operator,
        "enroll",
        f"student_id={student_id} roll_no={roll_no} "
        f"frames={len(embeddings)}"
    )

    print(
        f"\nEnrolled: {name} (id {student_id}) "
        f"with {len(embeddings)} frames."
    )


if __name__ == "__main__":
    enroll()
