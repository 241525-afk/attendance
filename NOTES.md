
# NOTES

## Phase 3: Models

- YuNet (face detection): face_detection_yunet_2023mar.onnx
  - Source: github.com/opencv/opencv_zoo
  - Date downloaded: 2026-11-20
  - License: MIT
  - Trained on the WIDER FACE dataset (for the report)
- SFace (face recognition): face_recognition_sface_2021dec.onnx
  - Source: github.com/opencv/opencv_zoo
  - Date downloaded: 2026-11-20
  - License: Apache 2.0

## Phase 4: Camera tests

- Camera source: phone via IP Webcam (the laptop webcam is unreliable)
- Resolution: 1280x720 (as printed by frame.shape)
- Normal lighting: image is sharp and clear
- Backlight (window behind the person): face is dark or washed out
- Low light: noticeable noise, face is hard to see
- Distance 1 m: clear
- Distance 3 m: face is small and blurry

## Phase 5: Detection tests

- Single frontal face: detected, score about 0.92
- Multiple faces: 2 faces detected successfully
- Side face: passed
- Mask: passed
- Glasses: passed
- Low light: passed
- Distance 2-3 m: passed
- Threshold 0.6 vs 0.9: Both thresholds worked; threshold controls verified
- Detection time: about 313 ms per frame

### Phase 5 Summary

- YuNet face detection implemented successfully.
- Live IP Webcam stream connected successfully.
- Green bounding boxes and five facial landmarks displayed.
- Confidence scores displayed.
- Keyboard threshold controls (1, 2, 3) working.
- All detection tests passed.

## Phase 6: Alignment

### Implementation

- Created app/__init__.py to make app a Python package.
- Created app/face_utils.py as a shared face utility module.
- Added shared YuNet face detection functionality.
- Implemented largest_face() to select the largest detected face.
- Initialized the SFace face recognition model.
- Defined five reference facial landmark positions for a 112x112 face template.

### Alignment Methods

- Implemented OpenCV built-in alignment using cv2.FaceRecognizerSF.alignCrop().
- Implemented manual face alignment using:
  - cv2.estimateAffinePartial2D()
  - cv2.warpAffine()
- Used five YuNet facial landmarks:
  - Right eye
  - Left eye
  - Nose
  - Right mouth corner
  - Left mouth corner
- Applied a similarity transformation involving rotation, scaling, and translation.
- Target aligned face size: 112x112 pixels.

### Alignment Tests

- OpenCV aligned output shape: (112, 112, 3)
- Manual aligned output shape: (112, 112, 3)
- Both alignment methods executed successfully.
- Face detection and alignment tested using the IP Webcam live stream.
- Largest detected face selected for alignment.
- Face rotation correction visually checked.
- OpenCV and manual alignment outputs were visually compared.
- Both methods produced visually similar results.
- Clean aligned face images saved successfully.
- Green detection rectangle excluded from saved aligned images.

### Saved Images

- OpenCV aligned images: data/raw/aligned_cv_*.jpg
- Manual aligned images: data/raw/aligned_manual_*.jpg
- Image format: JPG
- Image dimensions: 112x112 pixels.

### Phase 6 Summary

- Shared face utility module implemented successfully.
- YuNet detection functions made reusable.
- SFace recognizer initialized successfully.
- Built-in and manual alignment methods implemented.
- Both methods produced 112x112x3 face images.
- Visual comparison completed successfully.
- Clean aligned images saved successfully.

### Observation

The aligned face images were centered and approximately straight.
The built-in and manual alignment outputs looked almost identical.
Both methods successfully produced clean face crops.
The output dimensions were verified as 112x112x3.



## Phase 7: Embedding and matching

- SFace gives a 128-d embedding (feature shape (1, 128)); we L2-normalize it, so cosine similarity = dot product.
- Verified: our cosine score matches cv2.FaceRecognizerSF.match with FR_COSINE (difference: ___).
- Collected 3 photos each of 2 consenting people in data/raw/people/ (not published).
- Starting threshold: 0.363 (SFace published cosine threshold); real tuning is in Phase 20.
- Results at 0.363: 6 genuine pairs (mean 0.915, 0 rejected), 9 impostor pairs (mean 0.209, 0 accepted).
- Outputs: reports/scores.csv, reports/hist_scores.png
- Dataset limitation: Preliminary test using 2 people only; more participants are needed for reliable validation.


## Phase 8: Database

- SQLite database at data/attendance.db (git-ignored). Code in app/db.py.
- Tables: students, courses, roster, sessions, attendance, consents, audit_log.
- Embeddings are stored as float32 BLOBs (emb.astype(np.float32).tobytes()) and loaded with np.frombuffer.
- students has a model_name column so SFace (128-d) and InsightFace (512-d) embeddings are never mixed.
- roll_no is unique; attendance.status is restricted to PRESENT / REVIEW / UNKNOWN.
- Test (scripts/07_test_db.py): embedding round-trip with np.allclose = True; duplicate roll_no and invalid status are rejected.
- Backup script: scripts/08_backup_db.py (data/backup/).



## Phase 9: Enrollment

- app/config.py stores the camera source URL.
- app/enroll.py runs student enrollment using: python -m app.enroll.
- Flow: name + roll number -> consent gate -> camera capture -> face embeddings -> average -> L2 normalization -> duplicate check -> database storage -> consent record -> audit log.
- Capture: 10 frames maximum, one every 0.6 seconds, exactly one detected face with score >= 0.85.
- Minimum accepted frames: 5.
- Face prompts: straight, left, right, up, down and smile.
- Duplicate check: warns when cosine similarity exceeds 0.5.
- Privacy: no face photographs or frame-wise embedding files are saved to disk. Only the final embedding is stored in the database.
- Consent: enrollment is cancelled when consent is refused. Formal consent documentation will be finalized in Phase 21.
- Enrolled 2 people (myself + 1 friend, with consent).
- Verification: both embeddings have shape (128,) and L2 norm 1.000.
- Tests: duplicate detection, duplicate cancellation and consent refusal passed.
- Observation: Both students enrolled successfully with 10 accepted frames.


## Phase 10: Baseline attendance
Implemented app/attend.py (run with: python -m app.attend).
Pipeline: detect -> align -> embed -> cosine similarity matching -> manual confirmation.
Roster embeddings loaded successfully for course AI100.
Matching threshold: 0.363.
Attendance records saved with status PRESENT and recognition scores.
One attendance per student per session enforced using a Python set.
Session start/end and attendance confirmation events recorded in audit_log.
Database verification completed using scripts/10_show_attendance.py.
Attendance results:
Session 3: Muhammad Nouman Aamir - PRESENT (0.666).
Session 4: Muhammad Nouman Aamir - PRESENT (0.670).
Session 4: M Arslan Aamir - PRESENT (0.754).
Tests:
Enrolled person: PASS.
Second enrolled person: PASS.
Unknown person: Not tested.
Two people simultaneously: Not tested.
Photo replay: Not tested.
Database verification: PASS (3 records retrieved).
FPS: Not recorded.
PROCESS_EVERY: 1.
Errors observed: Initial lowercase attendance status caused a SQLite CHECK constraint error. Fixed by using uppercase PRESENT.
Limitation: This is a supervised baseline. No liveness detection or independent identity verification is implemented.



## Phase 11: Quality Assessment

- Implemented face quality assessment in `app/quality.py`.
- Each face receives a quality score between 0 and 1.
- Quality formula:
  `Q = 0.35*blur + 0.20*light + 0.25*size + 0.20*pose`
- Blur is measured using Laplacian variance on the aligned grayscale face.
- Lighting uses mean grayscale intensity (ideal range: 90-170).
- Size is based on face bounding-box width in pixels.
- Pose is estimated using nose offset relative to the midpoint between the eyes.
- Minimum quality threshold: `MIN_QUALITY = 0.3`.

### Live Testing and Dataset

- Created `scripts/11_quality_live.py` for live camera quality testing and CSV recording.
- Recorded 292 frames across five conditions:
  - Normal: 68
  - Far: 67
  - Side: 80
  - Dark: 34
  - Blur: 43
- Recorded numerical measurements in `reports/quality_frames.csv`.

### Evaluation Results

- Created `scripts/12_quality_plots.py` for quality analysis.
- Pearson correlation between quality and genuine cosine score: **0.808**.
- Frames below MIN_QUALITY: **0.0%**.
- Generated:
  - `reports/quality_hist.png`
  - `reports/quality_vs_score.png`

### Observations and Final Decision

- Side and dark conditions showed lower average quality scores.
- Far and blur conditions still received relatively high scores.
- Normalization constants require further camera-specific tuning.
- The final system uses the simple quality score because it is lightweight and explainable.
- MagFace and SER-FIQ are optional future comparisons.



## Phase 12: Quality-weighted fusion

- app/fusion.py: three methods (single frame, plain average, quality-weighted), all L2-normalized.
- Multi-frame fusion raised the genuine cosine score by about 0.02-0.03 over a single frame in all 5 conditions (normal, blur, far, side, dark).
- Quality-weighted vs plain average: difference < 0.001. The quality score barely varies between frames, so the weights are almost equal (same weakness seen in Phase 11).
- Blur scored higher than normal (0.655 vs 0.565); probably a recording-session difference, not a real effect.
- Outputs: reports/fusion_trials.csv, reports/fusion_plots/ (overall, per-condition, score distributions).
- Limitations: very small dataset (1-2 people). Camera was changed to the built-in webcam, so scores differ from the IP Webcam phase.
- Not done yet: fusion inside enroll.py and attend.py (Step 12.5).

## Phase 13: Liveness (pretrained MiniFASNetV2-SE ONNX)

- app/liveness.py, model: models/best_model.onnx, input 128x128, crop expansion 1.5.
- Normalization mode div255 and real index 0 chosen from data. Modes half, imagenet and raw failed (live margin negative or huge overlap). A single-frame snapshot had suggested raw; the 1260-frame test showed it was wrong.
- p_real saturates (screen photo also gave ~0.998), so the decision uses margin = logit_real - logit_spoof.
- Data: 451 live frames vs 809 screen-photo frames (one person, one phone), reports/liveness_v2.csv.
- Threshold 3.0: BPCER 1.8%, APCER 0.2%, ACER 0.010. Threshold tuned on the same data, so optimistic.
- Pipeline plan: median margin over 10-15 frames via is_live().
- Not tested yet: print, replay, dim light, other people, new session on new data.
- Limitation: basic liveness only, limited testing.


## Phase 12.5: Automatic attendance (fusion + liveness + abstention)

- New files: app/pipeline.py (collect_window), app/decision.py (decide), app/attend.py (rewritten, SPACE = scan person), app/attend_baseline.py (old supervised version, kept as ablation row 1), scripts/16_pipeline_test.py.
- Flow: detect -> quality -> liveness (median margin of 12 frames) -> quality-weighted fusion -> cosine match -> PRESENT / REVIEW / UNKNOWN / SPOOF.
- Rules: median margin < 0 = SPOOF (not recorded); margin 0-3, score 0.363-0.45, or top-2 gap < 0.05 = REVIEW; score < 0.363 = UNKNOWN.
- Pipeline test (16_pipeline_test.py, 12 frames each): real face margin median +6.6 (is_live True); phone photo -6.3 (False); dim light +2.1 (real face rejected, false reject).
- Quality score was higher for the phone photo (0.79) than the real face (0.68), so quality cannot stop spoofing; liveness is needed.
- Session 20 (auto attendance): real face PRESENT (score 0.70, gap 0.20, margin +3.9); 3 phone-photo attempts all SPOOF (margins -8.9, -7.0, -7.7), none recorded.
- Quality finding: the 0.808 correlation between quality and genuine score comes almost entirely from the pose part (0.824). Blur, light and size saturated or showed no relation (blur -0.013) in the old IP Webcam data; the "blur", "far" and "dark" conditions were not really degraded.
- T_HIGH 0.45, MIN_GAP 0.05 and the liveness threshold are placeholders, to be tuned in Phase 20.
- Not tested yet: Abdullah/Arslan as PRESENT, unknown person, print, replay, dim light inside attend.py.
- Limitations: one person, one phone, one webcam; threshold 3 tuned on the same data. Quality constants need new data on the built-in webcam..\venv\Scripts\Activate.ps1


## Phase 16: Liveness threshold tuning (live camera)

### Problem
- On attend.py, a real face was flagged SPOOF or "liveness uncertain" about 3 times out of 5.
- Recognition scores were 0.9+, so matching was fine; only liveness was failing.
- Cause: the old `LIVENESS_MARGIN_THRESHOLD = 3.0` failed about 85% of real-face frames on this camera.
- decision.py had two inconsistent thresholds (`SPOOF_BELOW = 0.0` and the 3.0 in `is_live()`).

### Measurement (scripts/debug_margin.py, 40 frames per run)
| Run | Face width | Median margin | Min | Max |
|---|---|---|---|---|
| Real | ~151 px | +1.53 | +0.04 | +4.84 |
| Phone photo | ~65 px | -6.28 | -9.52 | -3.39 |
| Phone photo (close) | ~87 px | -3.17 | -5.38 | -0.90 |

- No real-face frame was negative (below0 = 0%).
- The phone margin rose as the face got bigger, so face size affects the margin.
- Real and phone ranges do not overlap, but the gap is small (real min +0.04 vs phone_close max -0.90).

### Final settings
- `SPOOF_BELOW = -0.5` (median below this = SPOOF, not recorded)
- `LIVE_MIN = liveness.LIVENESS_MARGIN_THRESHOLD = 0.5`
- Margin between -0.5 and 0.5 = REVIEW ("liveness uncertain"), never auto PRESENT
- `MIN_FRAMES = 5`, `DET_SCORE_MIN = 0.72`, `N_FRAMES = 12`
- attend.py now shows face size (px) and the liveness margin on screen

### Result
- Real face: PRESENT.
- Phone photo: SPOOF or REVIEW, never PRESENT.

### Limitations (BASELINE for Phase 17 BEFORE/AFTER)
- Data is one person, one phone, one lighting condition.
- Phone test at ~150 px face size (phone_close2) not done yet.
- Low-light and other-person/other-screen tests still pending.
- Thresholds are provisional; they will be re-tuned on larger data in Phase 20.
- Phase 13 CSV showed live margins of 7-13, but the live camera gives 1-5, so saved frames and live capture differ.