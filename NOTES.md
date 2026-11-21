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
