#!/usr/bin/env python3
"""Warp a portrait's face onto a front render of a 3D model's face (for facepaint.py).

Run with the 3d venv (MediaPipe, OpenCV):
  ~/3d/venv/bin/python face_warp.py CONCEPT.png RENDER.png OUT.png [--json OUT.json]
  ~/3d/venv/bin/python face_warp.py --landmarks IMAGE...     # just the landmarks, as JSON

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
# the features one by one (--strict): eyes, brows, nose and lips, each its own small area
PARTS = [[33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246],
         [263, 249, 390, 373, 374, 380, 381, 382, 362, 398, 384, 385, 386, 387, 388, 466],
         [70, 63, 105, 66, 107, 55, 65, 52, 53, 46],
         [300, 293, 334, 296, 336, 285, 295, 282, 283, 276],
         [168, 6, 197, 195, 5, 4, 1, 19, 94, 2, 98, 97, 326, 327, 294, 278, 344, 440, 275, 45, 220, 115, 48, 64],
         [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 409, 270, 269, 267, 0, 37, 39, 40, 185]]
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


def lin(c):
    import numpy as np
    c = np.asarray(c, np.float32) / 255
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def srgb8(c):
    import numpy as np
    c = np.clip(c, 0, 1)
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * c ** (1 / 2.4) - 0.055) * 255


def composite(cv2, np, out, alpha, inner, base, face_w, skin=None, hair=None):
    """The finished face texture: the base skin, shifted to the face's tone, with the warped face
    over it. Away from the eyes, brows, nose and lips the face's low-frequency colour is replaced
    by the skin's, so shading or tone differences fade out instead of ending at an edge.
    Returns (BGRA uint8, {"skin_ratio": [r, g, b]}): the linear-light tone shift (RGB order) to
    apply to the rest of the body's skin too."""
    # (hair: where hair hangs over the face, not painted; the tone is measured before it goes, as
    # a beard and a fringe together can leave too little of the cheeks)
    base = base.astype(np.float32)
    core = (alpha > 0.6) & (inner < 0.5)
    if core.sum() < 200:
        core = alpha > 0.6
    target = lin(np.array(skin, np.float32)) if skin is not None else np.median(lin(out[core]), 0)
    ratio = target / np.maximum(np.median(lin(base[core]), 0), 1e-4)   # BGR
    base = srgb8(lin(base) * ratio)
    if hair is not None:
        alpha = alpha * (1 - hair)
    sigma = face_w * 0.06
    diff = (out - base) * alpha[..., None]
    lowd = cv2.GaussianBlur(diff, (0, 0), sigma) / np.maximum(cv2.GaussianBlur(alpha, (0, 0), sigma), 1e-3)[..., None]
    keep = np.clip(inner * 1.2, 0, 1)[..., None]            # the features keep their own colour
    face = out - lowd * (1 - keep)
    final = base * (1 - alpha[..., None]) + face * alpha[..., None]
    # where the texture is used: the face, with a margin of plain (matching) skin around it
    k = max(3, int(face_w * 0.08)) | 1
    use = cv2.dilate((alpha > 0.02).astype(np.uint8), np.ones((k, k), np.uint8))
    rgba = np.dstack([np.clip(final, 0, 255).astype(np.uint8), use * 255])
    return rgba, {"skin_ratio": [round(float(v), 4) for v in ratio[::-1]]}


def place_brows(np, ps, pd):
    """The render's landmarks with the brows where the portrait has them against the eyes. The
    model's own brows are off, so the landmarks there are only a guess. The skin around them
    follows, less and less with the distance; the eyes stay."""
    lids = PARTS[0] + PARTS[1]
    hold = lids + [168, 6]
    a, b = ps[hold], pd[hold]
    a0, b0 = a.mean(0), b.mean(0)
    # turn and size, by least squares (points as complex numbers)
    za, zb = (a - a0) @ (1, 1j), (b - b0) @ (1, 1j)
    m = (np.conj(za) @ zb) / (np.conj(za) @ za)
    z = ((ps - a0) @ (1, 1j)) * m
    want = np.stack([z.real, z.imag], 1) + b0
    face_w = float(np.ptp(pd[FACE_OVAL][:, 0]))
    brow = pd[PARTS[2] + PARTS[3]]
    far = np.hypot(*(pd[:, None] - brow[None]).transpose(2, 0, 1)).min(1) / face_w
    eye = np.hypot(*(pd[:, None] - pd[lids][None]).transpose(2, 0, 1)).min(1) / face_w
    w = np.clip(1 - far / 0.16, 0, 1) * np.clip(eye / 0.05, 0, 1)
    w[PARTS[2] + PARTS[3]] = 1
    w[FACE_OVAL] = 0
    return (pd + (want - pd) * w[:, None]).astype(np.float32)


def even_brows(cv2, np, out, pd):
    """A photo with hair over the end of one brow: that brow becomes the mirror image of the other.
    (The model's face is the same on both sides, its middle in the picture's.) Returns the picture."""
    H, W = out.shape[:2]
    grey = cv2.GaussianBlur(out.mean(2).astype(np.float32), (0, 0), 3)
    sides = (([107, 66, 105, 63, 70], [55, 65, 52, 53, 46]), ([336, 296, 334, 293, 300], [285, 295, 282, 283, 276]))
    ink = []
    for up, lo in sides:                    # how much darker than the skin above it the outer half is
        t = np.linspace(2, 3.8, 40)
        a, b = (np.stack([np.interp(t, range(5), pd[ids, c]) for c in (0, 1)], 1) for ids in (up, lo))
        at = lambda v: np.median([grey[int(y), int(x)] for x, y in a * (1 - v) + b * v])
        ink.append(1 - min(at(0.35), at(0.5), at(0.65)) / max(at(-0.9), 1))
    bad = int(ink[1] < ink[0])
    if min(ink) > 0.75 * max(ink) or max(ink) < 0.1:
        return out
    face_w = float(np.ptp(pd[FACE_OVAL][:, 0]))
    flip = out[:, ::-1]
    twin = pd[sides[1 - bad][0] + sides[1 - bad][1]] * (-1, 1) + (W - 1, 0)      # the clear brow, seen in the mirror
    both = np.concatenate([twin, pd[sides[bad][0] + sides[bad][1]]])
    m = cv2.fillPoly(np.zeros((H, W), np.uint8), [cv2.convexHull(np.round(both).astype(np.int32))], 1)
    k = int(face_w * 0.05) | 1
    m = cv2.GaussianBlur(cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3 * k, k))).astype(np.float32), (0, 0), face_w * 0.012)
    eye = cv2.fillPoly(np.zeros((H, W), np.uint8), [cv2.convexHull(np.round(pd[PARTS[bad]]).astype(np.int32))], 1)
    m *= 1 - cv2.GaussianBlur(cv2.dilate(eye, np.ones((k // 2 | 1,) * 2, np.uint8)).astype(np.float32), (0, 0), face_w * 0.008)
    # in the light of its own side
    x, y = pd[[9, 151, 107 if bad == 0 else 336]].mean(0).astype(int)
    box = lambda im: np.median(im[y - 12:y + 13, x - 12:x + 13].reshape(-1, 3), 0)
    return out * (1 - m[..., None]) + np.clip(flip * (box(out) / np.maximum(box(flip), 1)), 0, 255) * m[..., None]


def mend_brows(cv2, np, out, pd):
    """Blonde hair that hangs over the outer end of a brow in the portrait: (hair, tail), two
    pictures the size of out. hair (0-1) is where it lies on and around the brow, not to be
    painted; tail is what to multiply the skin by there: the brow carried on to a tapered end
    with its own hairs. None when both brows are clear. (Dark hair looks like the brow itself:
    it isn't told apart, and leaves no light streaks.)"""
    H, W = out.shape[:2]
    NU, NV, U1 = 1200, 480, 1.5                       # a brow unrolled: u 0 inner end - 1 outer end,
    us, vs = np.linspace(0, U1, NU), np.linspace(-1.5, 2.5, NV)      # v 0 upper edge - 1 lower edge
    lab = cv2.cvtColor(np.clip(out, 0, 255).astype(np.uint8), cv2.COLOR_BGR2LAB).astype(np.float32) - (0, 128, 128)
    hair, tail, found = np.zeros((H, W), np.float32), np.ones((H, W), np.float32), False
    row = lambda v: int((v + 1.5) / 4 * NV)
    col = lambda u: int(u / U1 * NU)
    for up, lo in (([107, 66, 105, 63, 70], [55, 65, 52, 53, 46]), ([336, 296, 334, 293, 300], [285, 295, 282, 283, 276])):
        def edge(ids):
            A, k = pd[ids], us * 4
            return np.stack([np.where(k <= 4, np.interp(k, range(5), A[:, c]), A[4, c] + (A[4, c] - A[3, c]) * (k - 4)) for c in (0, 1)], 1)
        a, b = edge(up), edge(lo)
        XY = (a[None] * (1 - vs)[:, None, None] + b[None] * vs[:, None, None]).astype(np.float32)
        S = cv2.GaussianBlur(cv2.remap(lab.astype(np.float32), XY[..., 0], XY[..., 1], cv2.INTER_LINEAR), (0, 0), 5)
        skin = np.median(np.concatenate([S[row(-0.9):row(-0.4), col(0.3):col(0.55)].reshape(-1, 3),
                                         S[row(1.3):row(1.8), col(0.4):col(0.65)].reshape(-1, 3)]), 0)
        if skin[0] < 2 * np.median(S[row(0.2):row(0.8), col(0.3):col(0.6), 0]):
            continue                                    # (a bushy brow, over the skin too: no telling)
        blonde = (S[..., 2] - S[..., 1] > skin[2] - skin[1] + 5.5) & (S[..., 0] > 0.3 * skin[0])
        # the brow itself: where the hair has crossed its middle
        core = np.convolve(blonde[row(0.1):row(0.9)].mean(0) > 0.5, np.ones(col(0.1)), "valid") > 0.8 * col(0.1)
        core[:col(0.5)] = False
        if not core.any() or core.argmax() > col(1.0):
            continue
        cut = us[core.argmax()] - 0.03
        # the hair: in each row, from where it starts outwards
        start = np.full(NV, U1)
        for j in range(NV):
            run = np.convolve(blonde[j], np.ones(col(0.06)), "valid") > 0.8 * col(0.06)
            run[:col(0.4)] = False
            if run.any():
                start[j] = us[run.argmax()]
        k = row(-1.3)                                   # (a row that misses it takes its neighbours')
        start = np.array([np.median(start[max(0, j - k):j + k + 1]) for j in range(NV)])
        inner = (vs > -0.2) & (vs < 1.2)
        start[inner] = np.minimum(start[inner], cut + 0.02)
        start -= 0.03 + 0.09 * np.clip((vs - 0.9) / 0.4, 0, 1)          # (and its shadow, widest below the brow)
        start = np.convolve(np.pad(start, 20, 'edge'), np.ones(41) / 41, 'valid')
        M = np.clip((us[None] - start[:, None] + 0.12) / 0.12, 0, 1).astype(np.float32)
        M = M * M * (3 - 2 * M)
        # the brow's own darkness, against the skin around it
        grey = cv2.remap(out.mean(2).astype(np.float32), XY[..., 0], XY[..., 1], cv2.INTER_LINEAR)
        dark = np.clip(grey / max(np.median(grey[row(1.3):row(1.8), col(0.4):col(0.65)]), 1), 0.05, 1)
        rows = slice(row(-0.5), row(1.4))
        ink = np.clip(0.8 - cv2.GaussianBlur(dark, (0, 0), 3)[rows], 0, 1) * (1 - M[rows]) + 1e-4
        L = min(0.42, cut - 0.25)
        near = (us > cut - L - 0.1) & (us < cut - 0.1)
        v_ = vs[rows][:, None]
        cen = (ink * v_).sum(0) / ink.sum(0)
        wid = np.sqrt((ink * (v_ - cen) ** 2).sum(0) / ink.sum(0))
        cen_, wid_ = np.polyfit(us[near], cen[near], 1), np.polyfit(us[near], wid[near], 1)
        # beyond c1 (just before the cut) the brow goes on from its last stretch, thinner and lighter;
        # up to c1 this is the brow as it is, so the two run into each other
        c1, end = cut - 0.12, max(1.1, cut + 0.25)
        t = np.clip((us - c1) / (end - c1), 0, 1)
        width = lambda u: np.clip(np.polyval(wid_, u), 0.12, 0.6)
        on = np.maximum(us - c1, 0)
        c_ = np.polyval(cen_, np.minimum(us, c1)) + np.clip(cen_[0], -0.6, 0.6) * on * (1 - 0.5 * t)
        w_ = width(np.minimum(us, c1)) * (1 - 0.7 * t)
        q = (vs[:, None] - c_) / w_                     # in widths from the middle

        def taken(frm):
            return cv2.remap(dark.astype(np.float32), np.broadcast_to(frm / U1 * (NU - 1), q.shape).astype(np.float32),
                             ((np.polyval(cen_, frm) + q * width(frm) + 1.5) / 4 * (NV - 1)).astype(np.float32),
                             cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        turned = np.where(us < c1, us, c1 - np.minimum(on, L))           # (runs on from c1 without a step)
        moved = np.where(us < c1, us, c1 - L + on % L)                   # (its hairs lean the right way)
        k = np.clip(on / 0.12, 0, 1)
        D = taken(turned) * (1 - k) + taken(moved) * k
        fade = np.clip((2.8 - np.abs(q)) / 1.0, 0, 1) * np.clip((1 - t) / 0.7, 0, 1) * M
        T = 1 - (1 - D) * fade
        # back onto the face
        ix = np.round(XY).astype(int).reshape(-1, 2)
        ok = (ix >= 0).all(1) & (ix[:, 0] < W) & (ix[:, 1] < H)
        at = ix[ok, 1] * W + ix[ok, 0]
        n = np.bincount(at, minlength=H * W).reshape(H, W)
        side = np.clip(np.minimum(vs + 1.5, 2.5 - vs) / 0.3, 0, 1)[:, None] * np.clip((U1 - us) / 0.15, 0, 1)
        for img, val in ((hair, M * side), (tail, T)):
            s = np.bincount(at, val.reshape(-1)[ok], minlength=H * W).reshape(H, W)
            img[n > 0] = (s[n > 0] / n[n > 0])
        found = True
    return (hair, tail) if found else None


def hair_over_face(cv2, np, out, pd, cover, face_w):
    """0-1, where hair hangs over the edge of the face in the portrait, with the shadow it throws on
    the skin beside it: darker or yellower than the skin, and running in from the face's outline
    (so not the shading of the nose, or the lashes and brows)."""
    lab = cv2.cvtColor(np.clip(out, 0, 255).astype(np.uint8), cv2.COLOR_BGR2LAB).astype(np.float32) - (0, 128, 128)
    lab = cv2.GaussianBlur(lab, (0, 0), face_w * 0.006)
    plain = np.concatenate([lab[int(y) - 9:int(y) + 10, int(x) - 9:int(x) + 10].reshape(-1, 3) for x, y in pd[[50, 280, 151]]])
    skin = np.median(plain, 0)
    odd = (lab[..., 0] < 0.78 * skin[0]) | (lab[..., 2] - lab[..., 1] > skin[2] - skin[1] + 14)
    solid = np.zeros(out.shape[:2], np.uint8)
    cv2.fillPoly(solid, [np.round(pd[FACE_OVAL]).astype(np.int32)], 1)
    own = np.zeros_like(solid)                       # the features are dark themselves, or shade themselves
    nose = [i for i in PARTS[4] if i not in (168, 6, 197)]       # (not its bridge, where glasses sit)
    for part, w, h in zip(PARTS[:4] + [nose, PARTS[5]], (0.07, 0.07, 0.02, 0.02, 0.06, 0.04), (0.15, 0.15, 0.02, 0.02, 0.06, 0.04)):      # (eyes: with the lashes)
        one = cv2.fillPoly(np.zeros_like(own), [cv2.convexHull(np.round(pd[part]).astype(np.int32))], 1)
        own |= cv2.dilate(one, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (int(face_w * w) | 1, int(face_w * h) | 1)))
    n, comp = cv2.connectedComponents((odd & (solid > 0) & (own == 0) & (cover > 0.5)).astype(np.uint8))
    k = max(3, int(face_w * 0.05)) | 1
    rim = (cv2.erode(solid, np.ones((k, k), np.uint8)) == 0) & (solid > 0)
    yy = np.arange(out.shape[0])[:, None]
    rim &= yy < pd[[61, 291], 1].mean()              # (below the mouth it is the jaw's own shading)
    ids = np.unique(comp[rim])
    hair = np.isin(comp, ids[ids > 0]).astype(np.uint8)
    r = max(3, int(face_w * 0.07)) | 1
    hair = cv2.dilate(hair, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (r, r))).astype(np.float32)
    own = cv2.GaussianBlur(own.astype(np.float32), (0, 0), face_w * 0.01)
    return np.clip(cv2.GaussianBlur(hair, (0, 0), face_w * 0.012) * (1 - own), 0, 1)


def main():
    import cv2
    import numpy as np
    ap = argparse.ArgumentParser()
    ap.add_argument("concept")
    ap.add_argument("render")
    ap.add_argument("out")
    ap.add_argument("--json")
    ap.add_argument("--strict", action="store_true",
                    help="outside the eyes, brows, nose and lips paint only what's close to the render's "
                         "colour (a template body's plain skin: keeps the concept's hair and shadows off)")
    ap.add_argument("--photo", action="store_true",
                    help="a real photo, not a drawn portrait: a brow under the hair is mirrored from the other")
    ap.add_argument("--skin", help="R,G,B 0-255: the skin's true colour (the tone the rest of the body takes), "
                                   "instead of the painted area's median (wrong under a beard)")
    ap.add_argument("--no-lower", action="store_true",
                    help="don't paint below the nose (a beard covers it; the model has a 3D one)")
    ap.add_argument("--base", help="the model's unlit skin seen from the same camera: OUT becomes a finished, "
                                   "opaque face texture (the face over this skin, its colour eased into the "
                                   "skin's towards the edges so there's no seam); alpha = where to use it")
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

    if a.photo:
        pd = place_brows(np, ps, pd)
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

    if a.photo:
        out = even_brows(cv2, np, out, pd).astype(np.float32)
    # the face inside its outline, shrunk a little and feathered, so the edge blends into the model's skin
    oval = np.round(pd[FACE_OVAL]).astype(np.int32)
    mask = np.zeros((H, W), np.uint8)
    cv2.fillPoly(mask, [oval], 255)
    face_w = float(np.ptp(pd[FACE_OVAL][:, 0]))
    k = max(3, int(face_w * 0.06)) | 1
    # --strict: only the inner face; the outer cheeks are where hair shades a portrait
    ke = max(3, int(face_w * (0.14 if a.strict else 0.06))) | 1
    mask = cv2.erode(mask, np.ones((ke, ke), np.uint8))
    mask = cv2.GaussianBlur(mask.astype(np.float32) / 255, (0, 0), face_w * (0.05 if a.strict else 0.035))
    alpha = np.clip(mask * cover, 0, 1)
    # Outside the features, paint only where the model already shows skin like the concept's:
    # hair that falls over the cheek or forehead on the model must not be painted with skin.
    # The eyes, brows, nose and lips are always painted (that's where the bake is worst).
    inner = np.zeros((H, W), np.uint8)
    if a.strict:   # each feature on its own: a hull over all of them reaches the temples' hair
        # (a photo's lids too, up to the brows: the plain skin has its own make-up there)
        for part in PARTS + ([PARTS[0] + PARTS[2], PARTS[1] + PARTS[3]] if a.photo else []):
            cv2.fillPoly(inner, [cv2.convexHull(np.round(pd[part]).astype(np.int32))], 255)
        kk = max(3, int(face_w * 0.04)) | 1
        inner = cv2.GaussianBlur(cv2.dilate(inner, np.ones((kk, kk), np.uint8)).astype(np.float32) / 255,
                                 (0, 0), face_w * 0.02)
    else:
        cv2.fillPoly(inner, [cv2.convexHull(np.round(pd[FEATURES]).astype(np.int32))], 255)
        inner = cv2.GaussianBlur(cv2.dilate(inner, np.ones((k, k), np.uint8)).astype(np.float32) / 255,
                                 (0, 0), face_w * 0.03)
    lab_o = cv2.cvtColor(np.clip(out, 0, 255).astype(np.uint8), cv2.COLOR_BGR2LAB).astype(np.float32)
    lab_r = cv2.cvtColor(dst, cv2.COLOR_BGR2LAB).astype(np.float32)
    sel = (mask > 0.5) & (inner < 0.1)
    if sel.sum() > 50:   # the two pictures' skin differs in lighting: compare after matching averages
        lab_o += lab_r[sel].mean(0) - lab_o[sel].mean(0)
    de = np.sqrt(((lab_o - lab_r) ** 2).sum(-1))
    lo, span = (14, 12) if a.strict else (28, 18)
    alike = 1 - np.clip((cv2.GaussianBlur(de, (0, 0), 3) - lo) / span, 0, 1)
    if a.strict:   # a wide, soft edge: no line where the painting stops
        alike = cv2.GaussianBlur(alike, (0, 0), face_w * 0.025)
    alpha *= np.maximum(inner, alike)
    hair = hair_over_face(cv2, np, out, pd, cover, face_w) if a.strict else None
    mend = mend_brows(cv2, np, out, pd) if a.strict and a.base else None
    if mend:
        alpha *= 1 - mend[0]
    extra = {}
    if a.base:
        if a.no_lower:   # fade out from the nostrils down
            yb = float(pd[[2, 98, 327], 1].mean())
            yy = np.arange(H, dtype=np.float32)[:, None]
            alpha *= np.clip(1 - (yy - yb) / (0.06 * face_w), 0, 1)
        skin = [float(v) for v in a.skin.split(",")][::-1] if a.skin else None   # -> BGR
        rgba, extra = composite(cv2, np, out, alpha, inner, cv2.imread(a.base, cv2.IMREAD_COLOR), face_w, skin, hair)
        if mend:
            rgba[..., :3] = np.clip(rgba[..., :3] * mend[1][..., None], 0, 255).astype(np.uint8)
            extra["brows_mended"] = True
    else:
        if hair is not None:
            alpha *= 1 - hair
        rgba = np.dstack([np.clip(out, 0, 255).astype(np.uint8), (alpha * 255).astype(np.uint8)])
    cv2.imwrite(a.out, rgba)
    if a.json:
        json.dump({"concept": ls, "render": ld, "concept_size": [src.shape[1], src.shape[0]], "render_size": [W, H]},
                  open(a.json, "w"))
    return {"ok": True, "face_px": round(face_w), **extra}


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--landmarks":   # face_warp.py --landmarks IMG...: {path: [[u, v]...] or null}
        print(json.dumps({p: landmarks(p) for p in sys.argv[2:]}))
        sys.exit(0)
    try:
        print(json.dumps(main()))
    except Exception as e:
        print(json.dumps({"ok": False, "error": f"{type(e).__name__}: {e}"}))
        sys.exit(0)
