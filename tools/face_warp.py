#!/usr/bin/env python3
"""Warp a portrait's face onto a front render of a 3D model's face (for facepaint.py).

Run with the 3d venv (MediaPipe, OpenCV):
  ~/3d/venv/bin/python face_warp.py CONCEPT.png RENDER.png OUT.png [--json OUT.json]

Finds MediaPipe's 478 face landmarks on both pictures, splits the render's into triangles and
moves each triangle of the concept's face onto it, so the concept's eyes, brows and lips land
where the model has them. OUT.png is the render's size, RGBA: alpha is the face (inside the
jawline and hairline, feathered). Prints JSON: {"ok": true, ...} or {"ok": false, "error": ...}.
--json also saves both landmark sets (u, v in 0-1, v down) for later steps (eyes).
"""
import argparse, json, os, sys

MODELS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models")
# MediaPipe face mesh: the outline (forehead, temples, jaw) in order
# eyes, brows, nose and lips: the part that's always painted
FEATURES = [70, 63, 105, 66, 107, 336, 296, 334, 293, 300, 33, 133, 145, 159, 263, 362, 374, 386,
            1, 4, 98, 327, 61, 291, 0, 17, 13, 14, 152]
FACE_OVAL = [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377,
             152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109]


def landmarks(path):
    """478 points (u, v in 0-1 of the whole picture), or None. A full-body concept has a small
    face, so enlarged crops of the upper part are tried when the whole picture finds none."""
    import cv2
    import mediapipe as mp
    import numpy as np
    from mediapipe.tasks.python import BaseOptions, vision
    det = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=os.path.join(MODELS, "face_landmarker.task")),
        num_faces=1, min_face_detection_confidence=0.3, min_face_presence_confidence=0.3))
    img = cv2.cvtColor(cv2.imread(path, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    H, W = img.shape[:2]
    crops = [(0, 0, 1, 1)] + [(x, y, x + s, y + s * W / H) for s in (0.6, 0.4, 0.28)
                              for y in (0.0, 0.05, 0.12) for x in (0.5 - s / 2, 0.5 - s, 0.5)]
    for x0, y0, x1, y1 in crops:
        x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, 1), min(y1, 1)
        c = img[int(y0 * H):int(y1 * H), int(x0 * W):int(x1 * W)]
        if c.size == 0:
            continue
        k = 1024 / max(c.shape[:2])
        c = np.ascontiguousarray(cv2.resize(c, None, fx=k, fy=k, interpolation=cv2.INTER_CUBIC))
        res = det.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=c))
        if res.face_landmarks:
            return [(x0 + p.x * (x1 - x0), y0 + p.y * (y1 - y0)) for p in res.face_landmarks[0]]
    return None


def main():
    import cv2
    import numpy as np
    ap = argparse.ArgumentParser()
    ap.add_argument("concept")
    ap.add_argument("render")
    ap.add_argument("out")
    ap.add_argument("--json")
    a = ap.parse_args()
    src = cv2.imread(a.concept, cv2.IMREAD_COLOR)
    dst = cv2.imread(a.render, cv2.IMREAD_COLOR)
    ls, ld = landmarks(a.concept), landmarks(a.render)
    if ls is None:
        return {"ok": False, "error": "no face found in the concept picture"}
    if ld is None:
        return {"ok": False, "error": "no face found on the model's render"}
    H, W = dst.shape[:2]
    ps = np.array([(u * src.shape[1], v * src.shape[0]) for u, v in ls[:468]], np.float32)
    pd = np.array([(u * W, v * H) for u, v in ld[:468]], np.float32)

    # triangles over the render's landmarks (indices shared by both sets)
    sub = cv2.Subdiv2D((0, 0, W, H))
    inside = [(i, p) for i, p in enumerate(pd) if 0 <= p[0] < W and 0 <= p[1] < H]
    for _, p in inside:
        sub.insert((float(p[0]), float(p[1])))
    lookup = {(round(float(p[0]), 2), round(float(p[1]), 2)): i for i, p in inside}

    def index(x, y):
        k = (round(x, 2), round(y, 2))
        if k in lookup:
            return lookup[k]
        d = np.hypot(pd[:, 0] - x, pd[:, 1] - y)
        j = int(d.argmin())
        return j if d[j] < 0.5 else None

    out = np.zeros((H, W, 3), np.float32)
    cover = np.zeros((H, W), np.float32)
    for t in sub.getTriangleList():
        ids = [index(t[0], t[1]), index(t[2], t[3]), index(t[4], t[5])]
        if None in ids:
            continue
        s, d = ps[ids], pd[ids]
        x, y, w, h = cv2.boundingRect(d)
        if w < 1 or h < 1:
            continue
        M = cv2.getAffineTransform(s, (d - (x, y)).astype(np.float32))
        patch = cv2.warpAffine(src, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        m = np.zeros((h, w), np.float32)
        cv2.fillConvexPoly(m, np.round(d - (x, y)).astype(np.int32), 1.0, cv2.LINE_AA)
        x0, y0, x1, y1 = max(x, 0), max(y, 0), min(x + w, W), min(y + h, H)
        if x1 <= x0 or y1 <= y0:
            continue
        mm = m[y0 - y:y1 - y, x0 - x:x1 - x]
        out[y0:y1, x0:x1] = out[y0:y1, x0:x1] * (1 - mm[..., None]) + patch[y0 - y:y1 - y, x0 - x:x1 - x] * mm[..., None]
        cover[y0:y1, x0:x1] = np.maximum(cover[y0:y1, x0:x1], mm)

    # the face inside its outline, shrunk a little and feathered, so the edge blends into the model's skin
    oval = np.round(pd[FACE_OVAL]).astype(np.int32)
    mask = np.zeros((H, W), np.uint8)
    cv2.fillPoly(mask, [oval], 255)
    face_w = float(np.ptp(pd[FACE_OVAL][:, 0]))
    k = max(3, int(face_w * 0.06)) | 1
    mask = cv2.erode(mask, np.ones((k, k), np.uint8))
    mask = cv2.GaussianBlur(mask.astype(np.float32) / 255, (0, 0), face_w * 0.035)
    alpha = np.clip(mask * cover, 0, 1)
    # Outside the features, paint only where the model already shows skin like the concept's:
    # hair that falls over the cheek or forehead on the model must not be painted with skin.
    # The eyes, brows, nose and lips are always painted (that's where the bake is worst).
    inner = np.zeros((H, W), np.uint8)
    cv2.fillPoly(inner, [cv2.convexHull(np.round(pd[FEATURES]).astype(np.int32))], 255)
    inner = cv2.GaussianBlur(cv2.dilate(inner, np.ones((k, k), np.uint8)).astype(np.float32) / 255, (0, 0), face_w * 0.03)
    lab_o = cv2.cvtColor(np.clip(out, 0, 255).astype(np.uint8), cv2.COLOR_BGR2LAB).astype(np.float32)
    lab_r = cv2.cvtColor(dst, cv2.COLOR_BGR2LAB).astype(np.float32)
    sel = (mask > 0.5) & (inner < 0.1)
    if sel.sum() > 50:   # the two pictures' skin differs in lighting: compare after matching averages
        lab_o += lab_r[sel].mean(0) - lab_o[sel].mean(0)
    de = np.sqrt(((lab_o - lab_r) ** 2).sum(-1))
    alike = 1 - np.clip((cv2.GaussianBlur(de, (0, 0), 3) - 28) / 18, 0, 1)
    alpha *= np.maximum(inner, alike)
    rgba = np.dstack([np.clip(out, 0, 255).astype(np.uint8), (alpha * 255).astype(np.uint8)])
    cv2.imwrite(a.out, rgba)
    if a.json:
        json.dump({"concept": ls, "render": ld, "concept_size": [src.shape[1], src.shape[0]], "render_size": [W, H]},
                  open(a.json, "w"))
    return {"ok": True, "face_px": round(face_w)}


if __name__ == "__main__":
    try:
        print(json.dumps(main()))
    except Exception as e:
        print(json.dumps({"ok": False, "error": f"{type(e).__name__}: {e}"}))
        sys.exit(0)
