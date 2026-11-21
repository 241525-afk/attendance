
import os
import sqlite3
import sys
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.db import DB_PATH, ROOT

backup_dir = os.path.join(ROOT, "data", "backup")
os.makedirs(backup_dir, exist_ok=True)

stamp = datetime.now().strftime("%Y%m%d_%H%M%S")

dest_path = os.path.join(
    backup_dir,
    f"attendance_{stamp}.db"
)

src = sqlite3.connect(DB_PATH)
dst = sqlite3.connect(dest_path)

src.backup(dst)

dst.close()
src.close()

print("backup saved:", dest_path)
