
import csv
import itertools
import os
import sys

import cv2
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(
    0,
    os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)

from app.face_utils import (
    detect_faces,
    largest_face,
    embed_face,
    cosine_score
)

PEOPLE_DIR = os.path.join("data", "raw", "people")
THRESHOLD = 0.363

os.makedirs("reports", exist_ok=True)

# 1. Embed every photo
items = []

if not os.path.isdir(PEOPLE_DIR):
    raise SystemExit("People folder nahi mila!")

for fname in sorted(os.listdir(PEOPLE_DIR)):

    if not fname.lower().endswith((".jpg", ".jpeg", ".png")):
        continue

    person = fname.rsplit("_", 1)[0]

    path = os.path.join(PEOPLE_DIR, fname)
    img = cv2.imread(path)

    if img is None:
        print("Image read nahi hui:", fname)
        continue

    face = largest_face(detect_faces(img))

    if face is None:
        print("No face found, skipped:", fname)
        continue

    embedding = embed_face(img, face)

    items.append((fname, person, embedding))

people = set(p for _, p, _ in items)

print(
    f"Embedded {len(items)} photos "
    f"of {len(people)} people"
)

if len(people) < 2:
    raise SystemExit("Kam az kam 2 logon ki photos zaroori hain!")

# 2. Generate all pairs
genuine = []
impostor = []
rows = []

for (f1, p1, e1), (f2, p2, e2) in itertools.combinations(items, 2):

    score = cosine_score(e1, e2)

    label = 1 if p1 == p2 else 0

    rows.append((
        f"{f1} vs {f2}",
        label,
        score
    ))

    if label == 1:
        genuine.append(score)
    else:
        impostor.append(score)

# 3. Save scores.csv
csv_path = os.path.join("reports", "scores.csv")

with open(csv_path, "w", newline="") as f:

    writer = csv.writer(f)

    writer.writerow(["pair", "label", "score"])

    writer.writerows(rows)

# 4. Convert to numpy arrays
genuine = np.array(genuine)
impostor = np.array(impostor)

if len(genuine) == 0 or len(impostor) == 0:
    raise SystemExit("Genuine ya impostor pairs missing hain!")

# 5. Calculate false rejects and false accepts
rejected = int((genuine < THRESHOLD).sum())

accepted = int((impostor >= THRESHOLD).sum())

print("\n========== PHASE 7 RESULTS ==========")

print(f"Threshold: {THRESHOLD}")

print(
    f"Genuine pairs: {len(genuine)}, "
    f"mean: {genuine.mean():.3f}, "
    f"false rejects: {rejected}"
)

print(
    f"Impostor pairs: {len(impostor)}, "
    f"mean: {impostor.mean():.3f}, "
    f"false accepts: {accepted}"
)

print(f"Total pairs: {len(rows)}")

# 6. Create histogram
plt.figure(figsize=(9, 5))

plt.hist(
    impostor,
    bins=20,
    alpha=0.6,
    label="Impostor (different people)",
    color="red"
)

plt.hist(
    genuine,
    bins=20,
    alpha=0.6,
    label="Genuine (same person)",
    color="green"
)

plt.axvline(
    THRESHOLD,
    color="black",
    linestyle="--",
    label=f"Threshold {THRESHOLD}"
)

plt.xlabel("Cosine Score")
plt.ylabel("Number of Pairs")

plt.title("Genuine vs Impostor Scores (SFace)")

plt.legend()
plt.tight_layout()

hist_path = os.path.join("reports", "hist_scores.png")

plt.savefig(hist_path, dpi=150)

print("\nFiles created:")
print(csv_path)
print(hist_path)

plt.show()
