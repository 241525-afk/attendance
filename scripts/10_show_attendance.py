
"""Phase 10: Display latest attendance records."""

import os
import sys

ROOT = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

sys.path.insert(0, ROOT)

from app import db


def main():

    db.init_db()

    with db.connect() as conn:

        rows = conn.execute(
            """
            SELECT
                a.session_id,
                s.name,
                s.roll_no,
                a.status,
                a.score,
                a.created_at
            FROM attendance a
            LEFT JOIN students s
                ON s.id = a.student_id
            ORDER BY a.id DESC
            LIMIT 20
            """
        ).fetchall()

    print(f"\n{len(rows)} latest attendance rows:\n")

    for r in rows:

        score = (
            f"{r['score']:.3f}"
            if r["score"] is not None
            else "N/A"
        )

        print(
            f"Session {r['session_id']} | "
            f"{r['name']} ({r['roll_no']}) | "
            f"{r['status']} | "
            f"Score: {score} | "
            f"{r['created_at']}"
        )


if __name__ == "__main__":
    main()
