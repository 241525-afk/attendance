
import os
import sys

import numpy as np

ROOT = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

sys.path.insert(0, ROOT)

from app import db

# Get all enrolled students
students = db.list_students()

print(f"{len(students)} students enrolled:")

for s in students:

    full = db.get_student(student_id=s["id"])
    emb = full["embedding"]

    print(
        f"  id={s['id']} "
        f"name={s['name']} "
        f"roll={s['roll_no']} "
        f"frames={s['num_frames']} "
        f"model={s['model_name']} "
        f"emb_shape={emb.shape} "
        f"norm={np.linalg.norm(emb):.3f}"
    )


# Check audit log
print("\nLast audit log entries:")

with db.connect() as conn:

    rows = conn.execute(
        """
        SELECT ts, actor, action, detail
        FROM audit_log
        ORDER BY id DESC
        LIMIT 10
        """
    ).fetchall()

    for r in rows:
        print(
            " ",
            r["ts"],
            r["actor"],
            r["action"],
            r["detail"]
        )
