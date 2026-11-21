
"""Phase 10: Supervised baseline attendance demo."""

import cv2
import numpy as np
import time

from app import db
from app.config import open_camera
from app.face_utils import detect_faces, largest_face, embed_face


# --------------------------------------------------
# Configuration
# --------------------------------------------------

MATCH_THRESHOLD = 0.363
MODEL_NAME = "sface"

WINDOW_NAME = "Attendance System"


# --------------------------------------------------
# Course Selection
# --------------------------------------------------

def choose_course():
    """Display courses and let the user select one."""

    courses = db.list_courses()

    if not courses:
        print("No courses found. Add a course first.")
        return None

    print("\nAvailable courses:")

    for course in courses:
        print(
            f"{course['id']}: "
            f"{course['code']} - {course['name']}"
        )

    try:
        course_id = int(input("\nEnter course ID: ").strip())

    except ValueError:
        print("Invalid course ID.")
        return None

    selected = next(
        (c for c in courses if c["id"] == course_id),
        None
    )

    if selected is None:
        print("Course not found.")
        return None

    return selected


# --------------------------------------------------
# Main Attendance Program
# --------------------------------------------------

def main():

    db.init_db()

    course = choose_course()

    if course is None:
        return

    # Load roster embeddings
    student_ids, names, roster_matrix = db.get_roster_embeddings(
        course["id"],
        model_name=MODEL_NAME
    )

    if len(student_ids) == 0:
        print("This course has no enrolled students.")
        return

    roster_matrix = np.asarray(
        roster_matrix,
        dtype=np.float32
    )

    if roster_matrix.ndim != 2 or roster_matrix.shape[1] != 128:
        print("Invalid roster embedding matrix.")
        return

    norms = np.linalg.norm(
        roster_matrix,
        axis=1,
        keepdims=True
    )

    if (
        not np.all(np.isfinite(roster_matrix))
        or np.any(norms <= 0)
    ):
        print("Invalid embeddings found in roster.")
        return

    # Normalize roster embeddings
    roster_matrix = roster_matrix / norms

    print(
        f"\nCourse: {course['code']} - {course['name']}"
    )

    print(
        f"Roster loaded: {len(student_ids)} students "
        f"-> R shape {roster_matrix.shape}"
    )

    confirm = input(
        "\nStart supervised demo session? (yes/no): "
    ).strip().lower()

    if confirm != "yes":
        print("Session cancelled.")
        return

    # Start database session
    session_id = db.add_session(course["id"])

    db.log_audit(
        "operator",
        "session_start",
        f"session_id={session_id} course_id={course['id']}"
    )

    recorded_ids = set()

    cap = None
    session_started = True

    fps = 0.0
    previous_time = time.time()

    frame_idx = 0

    print(f"\nSession {session_id} started.")

    print("Y = Confirm candidate")
    print("N = Skip candidate")
    print("Q = End session")

    try:

        cap = open_camera()

        while True:

            ret, frame = cap.read()

            if not ret or frame is None:
                print("Camera frame receive nahi ho raha.")
                break

            faces = detect_faces(frame)

            face = largest_face(faces)

            candidate_id = None
            candidate_name = None
            candidate_score = None

            # --------------------------------------------------
            # Face detection and embedding
            # --------------------------------------------------

            if face is not None:

                x, y, w, h = [
                    int(v) for v in face[:4]
                ]

                embedding = embed_face(frame, face)

                if embedding is not None:

                    query = np.asarray(
                        embedding,
                        dtype=np.float32
                    ).reshape(-1)

                    if (
                        query.size == 128
                        and np.all(np.isfinite(query))
                    ):

                        query_norm = np.linalg.norm(query)

                        if query_norm > 0:

                            query = query / query_norm

                            scores = roster_matrix @ query

                            best_index = int(
                                np.argmax(scores)
                            )

                            best_score = float(
                                scores[best_index]
                            )

                            if best_score >= MATCH_THRESHOLD:

                                candidate_id = student_ids[
                                    best_index
                                ]

                                candidate_name = names[
                                    best_index
                                ]

                                candidate_score = best_score

                # --------------------------------------------------
                # Display result
                # --------------------------------------------------

                if candidate_id in recorded_ids:

                    display_text = (
                        f"{candidate_name} - Already recorded"
                    )

                    color = (0, 200, 255)

                elif candidate_id is not None:

                    display_text = (
                        f"Possible: {candidate_name} "
                        f"{candidate_score:.2f}"
                    )

                    color = (0, 255, 0)

                else:

                    display_text = "Unknown"

                    color = (0, 0, 255)

                cv2.rectangle(
                    frame,
                    (x, y),
                    (x + w, y + h),
                    color,
                    2
                )

                cv2.putText(
                    frame,
                    display_text,
                    (x, max(y - 10, 25)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    color,
                    2
                )

            else:

                cv2.putText(
                    frame,
                    "No face detected",
                    (20, 70),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (255, 255, 255),
                    2
                )

            # --------------------------------------------------
            # FPS calculation
            # --------------------------------------------------

            now = time.time()

            elapsed = max(
                now - previous_time,
                1e-6
            )

            current_fps = 1.0 / elapsed

            fps = (
                0.9 * fps
                + 0.1 * current_fps
            )

            previous_time = now

            # --------------------------------------------------
            # Information overlay
            # --------------------------------------------------

            cv2.putText(
                frame,
                f"FPS: {fps:.1f} | Present: "
                f"{len(recorded_ids)}/{len(student_ids)}",
                (15, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 255),
                2
            )

            cv2.putText(
                frame,
                "Y: Confirm | N: Skip | Q: End",
                (15, 60),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2
            )

            cv2.imshow(
                WINDOW_NAME,
                frame
            )

            # --------------------------------------------------
            # Keyboard controls
            # --------------------------------------------------

            key = cv2.waitKey(1) & 0xFF

            if key == ord("q"):

                print("\nEnding session...")
                break

            elif key == ord("n"):

                print("Candidate skipped.")

            elif key == ord("y"):

                if candidate_id is None:

                    print(
                        "No possible match available to confirm."
                    )

                    continue

                if candidate_id in recorded_ids:

                    print(
                        "Attendance already recorded."
                    )

                    continue

                # --------------------------------------------------
                # Save attendance
                # --------------------------------------------------

                try:

                    db.add_attendance(
                        session_id=session_id,
                        student_id=candidate_id,
                        status="PRESENT",
                        score=candidate_score,
                        reason="supervised_manual_confirmation"
                    )

                    # Add to set only after successful database save
                    recorded_ids.add(candidate_id)

                    db.log_audit(
                        actor="operator",
                        action="attendance_confirmed",
                        detail=(
                            f"session_id={session_id} "
                            f"student_id={candidate_id} "
                            f"score={candidate_score:.3f}"
                        )
                    )

                    print(
                        f"PRESENT: {candidate_name} "
                        f"(score {candidate_score:.3f})"
                    )

                except Exception as error:

                    print(
                        f"Attendance save failed: {error}"
                    )

            frame_idx += 1

    except KeyboardInterrupt:

        print("\nSession interrupted by user.")

    except Exception as error:

        print(
            f"\nAttendance system error: {error}"
        )

    finally:

        # --------------------------------------------------
        # Cleanup
        # --------------------------------------------------

        if cap is not None:
            cap.release()

        cv2.destroyAllWindows()

        if session_started:

            db.end_session(session_id)

            db.log_audit(
                actor="operator",
                action="session_end",
                detail=(
                    f"session_id={session_id} "
                    f"present={len(recorded_ids)}"
                )
            )

        print("\nSession ended.")

        print(
            f"Present: {len(recorded_ids)}/{len(student_ids)}"
        )


# --------------------------------------------------
# Entry Point
# --------------------------------------------------

if __name__ == "__main__":
    main()
