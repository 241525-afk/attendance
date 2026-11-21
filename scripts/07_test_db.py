
import os
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import app.db as db

# Use a throwaway database so the real one is untouched
tmp_dir = tempfile.mkdtemp()
db.DB_PATH = os.path.join(tmp_dir, "test.db")

db.init_db()
print("tables created")

# 1. Save an embedding and read it back
emb = np.random.rand(128).astype(np.float32)
emb /= np.linalg.norm(emb)

sid = db.add_student(
    "Test Student",
    "TEST-001",
    emb,
    num_frames=10,
    consent_at="2026-11-21T10:00:00"
)

student = db.get_student(student_id=sid)

print(
    "embedding equal after save/load:",
    np.allclose(emb, student["embedding"])
)

print(
    "embedding shape / dtype:",
    student["embedding"].shape,
    student["embedding"].dtype
)

# 2. Course, roster, roster matrix
cid = db.add_course("CS-101", "Test Course")
db.add_to_roster(cid, sid)

ids, names, matrix = db.get_roster_embeddings(cid)

print("roster matrix shape:", matrix.shape, names)

# 3. Session, attendance, consent, audit
sess = db.add_session(cid)

db.add_attendance(
    sess,
    sid,
    "PRESENT",
    score=0.71,
    quality=0.8,
    liveness_score=0.95
)

db.add_consent(sid, "v1")
db.log_audit("teacher1", "enroll", f"student {sid}")
db.end_session(sess)

print("students:", db.list_students())

# 4. Duplicate roll number must fail
try:
    db.add_student("Dup", "TEST-001", emb)
    print("ERROR: duplicate roll_no was accepted")
except Exception as e:
    print("duplicate roll_no correctly rejected:", type(e).__name__)

# 5. Invalid status must fail
try:
    db.add_attendance(sess, sid, "MAYBE")
    print("ERROR: invalid status was accepted")
except Exception as e:
    print("invalid status correctly rejected:", type(e).__name__)

print("DB test finished")
