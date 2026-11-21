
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

## Phase 7: Face Embeddings and Matching

- Status: Not started.
- Planned: Generate face embeddings using SFace.
- Planned: Extract numerical feature vectors from aligned face images.
- Planned: Calculate cosine similarity between two face embeddings.
- Planned: Compare same-person and different-person face images.
- Planned: Test similarity thresholds.
- Planned: Evaluate face matching results.
