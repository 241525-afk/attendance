
"""SQLite database layer for the attendance system."""

import os
import sqlite3
from contextlib import contextmanager
from datetime import datetime

import numpy as np


ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DB_PATH = os.path.join(ROOT, "data", "attendance.db")


SCHEMA = """
CREATE TABLE IF NOT EXISTS students (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL,
    roll_no TEXT NOT NULL UNIQUE,
    embedding BLOB NOT NULL,
    num_frames INTEGER,
    model_name TEXT NOT NULL DEFAULT 'sface',
    consent_at TEXT,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS courses (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    code TEXT NOT NULL UNIQUE,
    name TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS roster (
    course_id INTEGER NOT NULL,
    student_id INTEGER NOT NULL,
    PRIMARY KEY (course_id, student_id),
    FOREIGN KEY (course_id) REFERENCES courses(id),
    FOREIGN KEY (student_id) REFERENCES students(id)
);

CREATE TABLE IF NOT EXISTS sessions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    course_id INTEGER NOT NULL,
    session_date TEXT NOT NULL,
    started_at TEXT,
    ended_at TEXT,
    FOREIGN KEY (course_id) REFERENCES courses(id)
);

CREATE TABLE IF NOT EXISTS attendance (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id INTEGER NOT NULL,
    student_id INTEGER,
    status TEXT NOT NULL CHECK (status IN ('PRESENT', 'REVIEW', 'UNKNOWN')),
    score REAL,
    quality REAL,
    liveness_score REAL,
    reason TEXT,
    reviewed_by TEXT,
    final_status TEXT,
    created_at TEXT NOT NULL,
    FOREIGN KEY (session_id) REFERENCES sessions(id),
    FOREIGN KEY (student_id) REFERENCES students(id)
);

CREATE TABLE IF NOT EXISTS consents (
    student_id INTEGER NOT NULL,
    form_version TEXT NOT NULL,
    signed_at TEXT NOT NULL,
    FOREIGN KEY (student_id) REFERENCES students(id)
);

CREATE TABLE IF NOT EXISTS audit_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts TEXT NOT NULL,
    actor TEXT NOT NULL,
    action TEXT NOT NULL,
    detail TEXT
);
"""


def _now():
    return datetime.now().isoformat(timespec="seconds")


@contextmanager
def connect():
    """Open a connection, commit on success, roll back on error, always close."""

    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)

    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")

    try:
        yield conn
        conn.commit()

    except Exception:
        conn.rollback()
        raise

    finally:
        conn.close()


def init_db():
    """Create all tables if they do not exist yet."""

    with connect() as conn:
        conn.executescript(SCHEMA)


# ---- embedding <-> bytes ----

def emb_to_blob(emb):
    return np.asarray(emb).astype(np.float32).tobytes()


def blob_to_emb(blob):
    return np.frombuffer(blob, dtype=np.float32)


# ---- students ----

def add_student(name, roll_no, embedding, num_frames=None,
                consent_at=None, model_name="sface"):

    with connect() as conn:
        cur = conn.execute(
            "INSERT INTO students (name, roll_no, embedding, num_frames, "
            "model_name, consent_at, created_at) VALUES (?, ?, ?, ?, ?, ?, ?)",

            (
                name,
                roll_no,
                emb_to_blob(embedding),
                num_frames,
                model_name,
                consent_at,
                _now()
            ),
        )

        return cur.lastrowid


def get_student(student_id=None, roll_no=None):
    """Return one student as a dict (embedding decoded to numpy), or None."""

    with connect() as conn:

        if student_id is not None:
            row = conn.execute(
                "SELECT * FROM students WHERE id = ?",
                (student_id,)
            ).fetchone()

        else:
            row = conn.execute(
                "SELECT * FROM students WHERE roll_no = ?",
                (roll_no,)
            ).fetchone()

    if row is None:
        return None

    d = dict(row)
    d["embedding"] = blob_to_emb(d["embedding"])

    return d


def list_students():
    """All students (without embeddings)."""

    with connect() as conn:
        rows = conn.execute(
            "SELECT id, name, roll_no, num_frames, model_name, consent_at, created_at "
            "FROM students ORDER BY id"
        ).fetchall()

    return [dict(r) for r in rows]


# ---- courses and roster ----

def add_course(code, name):

    with connect() as conn:
        cur = conn.execute(
            "INSERT INTO courses (code, name) VALUES (?, ?)",
            (code, name)
        )

        return cur.lastrowid


def get_course_by_code(code):
    """Find a course using its unique course code."""

    with connect() as conn:
        row = conn.execute(
            "SELECT * FROM courses WHERE code = ?",
            (code,)
        ).fetchone()

    return dict(row) if row else None


def list_courses():
    """Return all available courses."""

    with connect() as conn:
        rows = conn.execute(
            "SELECT id, code, name FROM courses ORDER BY id"
        ).fetchall()

    return [dict(r) for r in rows]


def add_to_roster(course_id, student_id):

    with connect() as conn:
        conn.execute(
            "INSERT OR IGNORE INTO roster (course_id, student_id) VALUES (?, ?)",
            (course_id, student_id),
        )


def get_roster_embeddings(course_id, model_name="sface"):
    """Return (student_ids, names, matrix) for one course."""

    with connect() as conn:
        rows = conn.execute(
            "SELECT s.id, s.name, s.embedding FROM students s "
            "JOIN roster r ON r.student_id = s.id "
            "WHERE r.course_id = ? AND s.model_name = ? ORDER BY s.id",
            (course_id, model_name),
        ).fetchall()

    if not rows:
        return [], [], np.zeros((0, 128), dtype=np.float32)

    ids = [r["id"] for r in rows]
    names = [r["name"] for r in rows]

    matrix = np.stack([
        blob_to_emb(r["embedding"]) for r in rows
    ])

    return ids, names, matrix


def get_all_embeddings(model_name="sface"):
    """Return (student_ids, names, matrix) for all enrolled students."""

    with connect() as conn:
        rows = conn.execute(
            "SELECT id, name, embedding FROM students "
            "WHERE model_name = ? ORDER BY id",
            (model_name,),
        ).fetchall()

    if not rows:
        return [], [], np.zeros((0, 128), dtype=np.float32)

    ids = [r["id"] for r in rows]
    names = [r["name"] for r in rows]

    matrix = np.stack([
        blob_to_emb(r["embedding"]) for r in rows
    ])

    return ids, names, matrix


# ---- sessions and attendance ----

def add_session(course_id):

    now = _now()

    with connect() as conn:
        cur = conn.execute(
            "INSERT INTO sessions (course_id, session_date, started_at) "
            "VALUES (?, ?, ?)",
            (course_id, now[:10], now),
        )

        return cur.lastrowid


def end_session(session_id):

    with connect() as conn:
        conn.execute(
            "UPDATE sessions SET ended_at = ? WHERE id = ?",
            (_now(), session_id)
        )


def add_attendance(session_id, student_id, status, score=None, quality=None,
                   liveness_score=None, reason=None):

    with connect() as conn:
        cur = conn.execute(
            "INSERT INTO attendance (session_id, student_id, status, score, quality, "
            "liveness_score, reason, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",

            (
                session_id,
                student_id,
                status,
                score,
                quality,
                liveness_score,
                reason,
                _now()
            ),
        )

        return cur.lastrowid


# ---- consent and audit ----

def add_consent(student_id, form_version):

    with connect() as conn:
        conn.execute(
            "INSERT INTO consents (student_id, form_version, signed_at) "
            "VALUES (?, ?, ?)",
            (student_id, form_version, _now()),
        )


def log_audit(actor, action, detail=""):

    with connect() as conn:
        conn.execute(
            "INSERT INTO audit_log (ts, actor, action, detail) VALUES (?, ?, ?, ?)",
            (_now(), actor, action, detail),
        )
