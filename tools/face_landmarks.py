#!/usr/bin/env python3
"""Find face landmarks on a front close-up render (MediaPipe Face Landmarker, 478 points).

Run with the 3d venv (it has MediaPipe):  ~/3d/venv/bin/python face_landmarks.py face.png
Prints JSON: {"ok": true, "points": {name: [u, v]}, ...} with u, v in 0-1 image coordinates
(v down), or {"ok": false, "error": ...}. Names follow the subject: "l_" = the character's
left, which is on the image's right in a front view.
"""
import json, os, sys

MODELS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models")

# MediaPipe face mesh indices (subject's left = image right)
POINTS = {
    "l_eye_outer": 263, "l_eye_inner": 362, "l_eye_upper": 386, "l_eye_lower": 374,
    "r_eye_outer": 33, "r_eye_inner": 133, "r_eye_upper": 159, "r_eye_lower": 145,
    "l_brow_outer": 300, "l_brow_mid": 334, "l_brow_inner": 336,
    "r_brow_outer": 70, "r_brow_mid": 105, "r_brow_inner": 107,
    "mouth_l": 291, "mouth_r": 61, "lip_top": 0, "lip_upper_in": 13, "lip_lower_in": 14, "lip_bottom": 17,
    "nose_tip": 1, "chin": 152,
}


def main():
    import mediapipe as mp
    from mediapipe.tasks.python import BaseOptions, vision
    img = mp.Image.create_from_file(sys.argv[1])
    det = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=os.path.join(MODELS, "face_landmarker.task")),
        num_faces=1, min_face_detection_confidence=0.3, min_face_presence_confidence=0.3))
    res = det.detect(img)
    if not res.face_landmarks:
        print(json.dumps({"ok": False, "error": "no face found"}))
        return
    lm = res.face_landmarks[0]
    print(json.dumps({"ok": True, "points": {k: [lm[i].x, lm[i].y] for k, i in POINTS.items()}}))


if __name__ == "__main__":
    try:
        main()
    except Exception as e:   # the caller falls back to the body landmarks
        print(json.dumps({"ok": False, "error": f"{type(e).__name__}: {e}"}))
