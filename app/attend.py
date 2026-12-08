"""Automatic attendance. Press SPACE to scan a person.

detect -> quality -> liveness (median margin) -> fusion -> match
-> PRESENT / REVIEW / UNKNOWN / SPOOF (SPOOF is logged only, never recorded).
"""

import time

import cv2
import numpy as np

from app import db
from app.config import open_camera
from app.decision import decide
from app.face_utils import detect_faces, largest_face
from app.pipeline import collect_window

MODEL_NAME = "sface"
WINDOW_NAME = "Attendance System"
N_FRAMES = 12
RESULT_SHOW_SECONDS = 4.0

COLORS = {
    "PRESENT": (0, 200, 0),
    "REVIEW": (0, 200, 255),
    "UNKNOWN": (0, 0, 255),
    "SPOOF": (0, 0, 255),
    "NO_FACE": (200, 200, 200),
}


def choose_course():
    courses = db.list_courses()
    if not courses:
        print("No courses found. Add a course first.")
        return None

    print("\nAvailable courses:")
    for c in courses:
        print(f"{c['id']}: {c['code']} - {c['name']}")

    try:
        course_id = int(input("\nEnter course ID: ").strip())
    except ValueError:
        print("Invalid course ID.")
        return None

    return next((c for c in courses if c["id"] == course_id), None)


def main():
    db.init_db()

    course = choose_course()
    if course is None:
        print("Course not found.")
        return

    student_ids, names, roster = db.get_roster_embeddings(
        course["id"], model_name=MODEL_NAME
    )
    if len(student_ids) == 0:
        print("This course has no enrolled students.")
        return

    roster = np.asarray(roster, dtype=np.float32)
    norms = np.linalg.norm(roster, axis=1, keepdims=True)
    if roster.ndim != 2 or roster.shape[1] != 128 or np.any(norms <= 0):
        print("Invalid roster embeddings.")
        return
    roster = roster / norms

    print(f"\nCourse: {course['code']} - {course['name']}")
    print(f"Roster loaded: {len(student_ids)} students")

    if input("\nStart automatic session? (yes/no): ").strip().lower() != "yes":
        print("Session cancelled.")
        return

    session_id = db.add_session(course["id"])
    db.log_audit("system", "session_start",
                 f"session_id={session_id} course_id={course['id']} mode=auto")

    present_ids = set()
    review_ids = set()
    last = None            # (text, color, time)
    cap = None

    print(f"\nSession {session_id} started.")
    print("SPACE = scan person | Q = end session")

    try:
        cap = open_camera()

        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                print("Camera frame unavailable.")
                break

            face = largest_face(detect_faces(frame))
            if face is not None:
                x, y, w, h = [int(v) for v in face[:4]]
                cv2.rectangle(frame, (x, y), (x + w, y + h), (255, 255, 255), 2)
                cv2.putText(frame, f"face {w}px", (x, max(y - 8, 15)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

            cv2.putText(
                frame,
                f"Present: {len(present_ids)}/{len(student_ids)}  Review: {len(review_ids)}",
                (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
            cv2.putText(
                frame, "SPACE: scan | Q: end",
                (15, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

            if last and time.time() - last[2] < RESULT_SHOW_SECONDS:
                cv2.putText(frame, last[0], (15, 100),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, last[1], 2)

            cv2.imshow(WINDOW_NAME, frame)
            key = cv2.waitKey(1) & 0xFF

            if key == ord("q"):
                print("\nEnding session...")
                break

            if key != ord(" "):
                continue

            # ---- SCAN ----
            wait = frame.copy()
            cv2.putText(wait, "Scanning... hold still", (15, 100),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
            cv2.imshow(WINDOW_NAME, wait)
            cv2.waitKey(1)

            window = collect_window(cap, n_frames=N_FRAMES)
            res = decide(window, roster)
            status = res["status"]

            sid = name = None
            if res["idx"] is not None:
                sid = student_ids[res["idx"]]
                name = names[res["idx"]]

            mtxt = f"{res['margin']:+.2f}" if res["margin"] is not None else "n/a"

            detail = (f"session_id={session_id} status={status} "
                      f"student_id={sid} score={res['score']} gap={res['gap']} "
                      f"margin={res['margin']} frames={res['n']} reason={res['reason']}")

            if status == "PRESENT":
                if sid in present_ids:
                    text = f"{name}: already recorded"
                    color = COLORS["REVIEW"]
                else:
                    try:
                        db.add_attendance(session_id=session_id, student_id=sid,
                                          status="PRESENT", score=res["score"],
                                          reason="auto_fused")
                        present_ids.add(sid)
                        review_ids.discard(sid)
                        text = f"PRESENT: {name} ({res['score']:.2f}) live {mtxt}"
                        color = COLORS["PRESENT"]
                    except Exception as e:
                        text = f"Save failed: {e}"
                        color = COLORS["UNKNOWN"]

            elif status == "REVIEW":
                if sid in present_ids or sid in review_ids:
                    text = f"{name}: already recorded"
                    color = COLORS["REVIEW"]
                else:
                    try:
                        db.add_attendance(session_id=session_id, student_id=sid,
                                          status="REVIEW", score=res["score"],
                                          reason=res["reason"][:100])
                        review_ids.add(sid)
                        text = f"REVIEW: {name} ({res['score']:.2f}) - {res['reason']}"
                        color = COLORS["REVIEW"]
                    except Exception as e:
                        text = f"Save failed: {e}"
                        color = COLORS["UNKNOWN"]

            elif status == "SPOOF":
                text = f"SPOOF suspected (margin {mtxt}) - not recorded"
                color = COLORS["SPOOF"]

            elif status == "UNKNOWN":
                text = f"UNKNOWN (best {res['score']:.2f}) - not recorded"
                color = COLORS["UNKNOWN"]

            else:
                text = "No clear face - try again"
                color = COLORS["NO_FACE"]

            db.log_audit("system", f"scan_{status.lower()}", detail)
            print(text, "|", detail)
            last = (text, color, time.time())

    except KeyboardInterrupt:
        print("\nSession interrupted.")

    finally:
        if cap is not None:
            cap.release()
        cv2.destroyAllWindows()
        db.end_session(session_id)
        db.log_audit("system", "session_end",
                     f"session_id={session_id} present={len(present_ids)} review={len(review_ids)}")
        print(f"\nSession ended. Present: {len(present_ids)}/{len(student_ids)}, "
              f"Review: {len(review_ids)}")


if __name__ == "__main__":
    main()