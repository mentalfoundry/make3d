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


# eye outlines, in order around the eye (MediaPipe face mesh)
EYE_R = [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246]
EYE_L = [263, 249, 390, 373, 374, 380, 381, 382, 362, 398, 384, 385, 386, 387, 388, 466]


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
    out = {"ok": True, "points": {k: [lm[i].x, lm[i].y] for k, i in POINTS.items()}}
    if len(lm) >= 478:   # eye outlines and irises (for 3D eyes); iris colour from the picture
        import numpy as np
        px = np.asarray(img.numpy_view())[..., :3].astype(float)
        H, W = px.shape[:2]
        out["eyes"] = {}
        for side, contour, iris in (("l", EYE_L, range(473, 478)), ("r", EYE_R, range(468, 473))):
            c = lm[iris[0]]
            r = float(np.mean([abs(lm[i].x - c.x) for i in (iris[1], iris[3])]))   # horizontal radius, in widths
            yy, xx = np.mgrid[0:H, 0:W]
            disk = (xx - c.x * W) ** 2 + (yy - c.y * H) ** 2 < (0.6 * r * W) ** 2
            rgb = (px[disk].mean(0) / 255).tolist() if disk.any() else [0.35, 0.3, 0.25]
            out["eyes"][side] = {"contour": [[lm[i].x, lm[i].y] for i in contour],
                                 "iris": [c.x, c.y, r], "iris_rgb": rgb}
    print(json.dumps(out))


if __name__ == "__main__":
    try:
        main()
    except Exception as e:   # the caller falls back to the body landmarks
        print(json.dumps({"ok": False, "error": f"{type(e).__name__}: {e}"}))
