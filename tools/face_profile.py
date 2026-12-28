#!/usr/bin/env python3
"""The shape of a face from the side, from a side photo (for human_build.py).

A front picture says nothing about how far the nose, lips, chin and brow stand out. This reads
that from a picture of the head from the side, facing either way:

  ~/3d/venv/bin/python face_profile.py SIDE.jpg OUT.json [--debug OUT.png]

traces the outline from the forehead to the throat, finds the eye, and where the hair begins
behind the cheek. Coordinates are pixels, x to the right, y down, mirrored if need be so that the
face looks left. solve() (numpy only: human_build.py calls it inside Blender) then finds how the
head is tilted in the picture and moves the middle of the model's face onto the same outline.
"""
import json
import math
import os
import sys

import numpy as np


# ------------------------------------------------------------------ the picture

def trace(path, debug=None):
    import cv2
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import face_warp
    im = cv2.imread(path, cv2.IMREAD_COLOR)
    if im is None:
        return {"ok": False, "error": "can't read the picture"}
    H, W = im.shape[:2]
    lm = face_warp.landmarks(path)
    if not lm:
        return {"ok": False, "error": "no face found in the side picture"}
    L = np.array(lm[:468]) * (W, H)
    long = np.linalg.norm(L[10] - L[152])
    turn = (L[[234, 454], 0].mean() - L[1, 0]) / long
    if abs(turn) < 0.25:
        return {"ok": False, "error": "the face in the side picture is not seen from the side"}
    k = 600 / long                     # the face at a fixed size, so every width below means the same
    im = cv2.resize(im, None, fx=k, fy=k, interpolation=cv2.INTER_CUBIC if k > 1 else cv2.INTER_AREA)
    P = L * k
    if turn < 0:
        im = im[:, ::-1].copy()
        P[:, 0] = im.shape[1] - 1 - P[:, 0]
    x0, x1 = int(max(P[:, 0].min() - 270, 0)), int(min(P[:, 0].max() + 330, im.shape[1]))
    y0, y1 = int(max(P[:, 1].min() - 400, 0)), int(min(P[:, 1].max() + 270, im.shape[0]))
    c = im[y0:y1, x0:x1].copy()
    P = P - (x0, y0)
    # person or background: the landmarks say where the face surely is; ahead of it is background
    m = np.full(c.shape[:2], cv2.GC_PR_BGD, np.uint8)
    hull = np.zeros_like(m)
    cv2.fillConvexPoly(hull, cv2.convexHull(P.astype(np.int32)), 1)
    m[hull > 0] = cv2.GC_PR_FGD
    m[:, int(P[:, 0].max()):] = np.where(m[:, int(P[:, 0].max()):] == cv2.GC_PR_BGD, cv2.GC_PR_FGD, m[:, int(P[:, 0].max()):])
    m[cv2.erode(hull, np.ones((60, 60))) > 0] = cv2.GC_FGD
    m[:, :70] = cv2.GC_BGD
    cv2.setRNGSeed(1)
    cv2.grabCut(c, m, None, np.zeros((1, 65)), np.zeros((1, 65)), 8, cv2.GC_INIT_WITH_MASK)
    fg = cv2.morphologyEx(((m == 1) | (m == 3)).astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5)))
    n, lab, st, _ = cv2.connectedComponentsWithStats(fg)
    if n < 2:
        return {"ok": False, "error": "the face doesn't stand out from the background"}
    fg = (lab == 1 + st[1:, 4].argmax()).astype(np.uint8)
    # skin or hair: colours learned from this picture, the face against what is well behind it
    eye = P[[263, 362] if turn > 0 else [33, 133]]            # the near eye: outer, inner corner
    lab_ = cv2.GaussianBlur(cv2.cvtColor(c, cv2.COLOR_BGR2LAB), (0, 0), 2).astype(np.float32)
    yy, xx = np.mgrid[:c.shape[0], :c.shape[1]]
    face_ = (cv2.erode(hull, np.ones((25, 25))) > 0) & (yy > eye[:, 1].mean() + 40) & (fg > 0)
    face_ |= (np.hypot(xx - P[152, 0] - 150, yy - P[152, 1] + 40) < 60) & (fg > 0)         # the jaw's shade too
    behind = (fg > 0) & (xx > P[:, 0].max() + 90) & (yy < eye[:, 1].mean() + 60)
    if behind.sum() < 2000 or face_.sum() < 2000:
        skin = (fg > 0).astype(np.uint8)
    else:
        rng = np.random.default_rng(1)
        models = []
        for zone in (face_, behind):
            px = lab_[zone]
            em = cv2.ml.EM_create()
            em.setClustersNumber(4)
            em.trainEM(px[rng.choice(len(px), min(len(px), 8000), replace=False)])
            models.append(em)
        flat = lab_.reshape(-1, 3)
        score = []
        for em in models:
            w, mu, cov = em.getWeights().ravel(), em.getMeans(), em.getCovs()
            tot = np.zeros(len(flat))
            for w_, mu_, cv_ in zip(w, mu, cov):
                cv_ = cv_ + np.eye(3) * 6
                e = flat - mu_
                tot += w_ * np.exp(-0.5 * np.einsum("ij,jk,ik->i", e, np.linalg.inv(cv_), e)) / math.sqrt(np.linalg.det(cv_))
            score.append(tot + 1e-12)
        skin = cv2.GaussianBlur((np.log(score[0] / score[1])).clip(-6, 6).reshape(fg.shape).astype(np.float32), (0, 0), 5)
        skin = ((skin > 0) & (fg > 0)).astype(np.uint8)
    skin = cv2.morphologyEx(skin, cv2.MORPH_OPEN, np.ones((9, 9)))
    # the outline: the front edge of the figure, row by row, moved to the strongest colour step nearby
    grad = np.abs(cv2.Sobel(cv2.GaussianBlur(cv2.cvtColor(c, cv2.COLOR_BGR2LAB), (0, 0), 2).astype(np.float32), cv2.CV_32F, 1, 0)).sum(2)
    rows = np.where(fg.any(1))[0]
    front = np.full(c.shape[0], np.nan)
    for y in rows:
        x = int(fg[y].argmax())
        a, b = max(x - 26, 0), min(x + 10, c.shape[1])
        w = grad[y, a:b] * np.exp(-((np.arange(a, b) - x) / 15.0) ** 2)
        front[y] = a + w.argmax()
    front = _by_hue(cv2, c, front)
    # forehead: up to where hair covers the front edge; throat: down to where the edge runs far back
    is_skin = np.array([y in range(c.shape[0]) and not np.isnan(front[y]) and skin[y, int(front[y]) + 6:int(front[y]) + 26].mean() > 0.6
                        for y in range(c.shape[0])])
    top = int(eye[:, 1].mean())
    while top > 1 and (is_skin[top - 1] or is_skin[max(top - 90, 0):top].mean() > 0.2):   # (over the brow)
        top -= 1
    while not is_skin[top]:
        top += 1
    low = int(P[:, 1].max())
    end = min(low + 200, int(rows.max()))
    pts = np.array([(front[y], y) for y in range(top + 6, end) if not np.isnan(front[y])])
    x = pts[:, 0].copy()
    for i in range(len(x)):            # median against stray hairs, then a light blur
        x[i] = np.median(pts[max(i - 4, 0):i + 5, 0])
    g = np.exp(-(np.arange(-9, 10) / 3.5) ** 2 / 2)
    xs = np.convolve(np.pad(x, 9, "edge"), g / g.sum(), "valid")
    out = np.stack([xs, pts[:, 1]], 1)
    # where the hair begins: behind the eye, the first place without skin that lasts
    hair = []
    for y in range(top, int(P[:, 1].max()), 6):
        s = skin[y, int(np.nanmin([front[y] + 30, c.shape[1] - 1])):]
        gone = np.convolve(1 - s.astype(float), np.ones(36) / 36, "valid") > 0.8 if len(s) > 36 else np.zeros(0)
        hx = int(front[y] + 30 + gone.argmax()) if gone.any() else None
        if hx is not None and hx > eye[:, 0].min() + 20 and hx > max([h_[0] for h_ in hair], default=0) - 40:   # (not the jaw's edge)
            hair.append((hx, y))
    if debug:
        v = c.copy()
        for a in out.astype(int):
            cv2.circle(v, tuple(int(q) for q in a), 1, (0, 255, 0), -1)
        for a in hair:
            cv2.circle(v, a, 4, (255, 0, 255), -1)
        for a in [*eye, P[454 if turn > 0 else 234]]:
            cv2.circle(v, tuple(int(q) for q in a), 5, (0, 255, 255), 1)
        cv2.imwrite(debug, v)
    return {"ok": True, "outline": out.round(2).tolist(), "eye": eye.round(2).tolist(),
            "ear": P[454 if turn > 0 else 234].round(2).tolist(), "marks": {str(i): P[i].round(2).tolist() for i in MARKS} | {str(i): P[_twin(i) if turn < 0 else i].round(2).tolist() for i in NEAR},
            "hair": hair, "size": list(c.shape[1::-1])}


def _by_hue(cv2, c, front):
    """The outline again by hue alone, where the background's differs from the skin's: light on the
    edge of a nose is as pale as a sky, and a sharpened picture has a dark line along it."""
    ab = cv2.GaussianBlur(cv2.cvtColor(c, cv2.COLOR_BGR2LAB), (0, 0), 1.5).astype(np.float32)[..., 1:]
    ys = np.where(~np.isnan(front))[0]
    out, W = front.copy(), c.shape[1]
    # the two hues beside each row, evened out over the rows near it
    x = np.array([np.median(front[max(y - 12, ys[0]):y + 13][~np.isnan(front[max(y - 12, ys[0]):y + 13])]) for y in ys])
    far = np.array([np.median(ab[y, max(int(q) - 90, 0):max(int(q) - 45, 1)], 0) for y, q in zip(ys, x)])
    near = np.array([np.median(ab[y, min(int(q) + 18, W - 2):min(int(q) + 50, W)], 0) for y, q in zip(ys, x)])
    far, near = (np.stack([_blur(v[:, i], 8) for i in (0, 1)], 1) for v in (far, near))
    for y, q, f_, n_ in zip(ys, x, far, near):
        d = n_ - f_
        if np.linalg.norm(d) < 14 or q < 50:
            continue
        a, b = max(int(q) - 45, 0), min(int(q) + 25, W)
        on = (ab[y, a:b] - f_) @ d / (d @ d) > 0.4
        run = np.convolve(on, np.ones(8), "valid") >= 8       # (skin from here on, not a lash or a stray hair)
        if run.any():
            out[y] = a + run.argmax()
    return out


# ------------------------------------------------------------------ the fit

# down the middle of the face, from between the brows to the chin (MediaPipe's landmarks, on the outline seen from the side)
MARKS = (8, 168, 6, 197, 195, 5, 4, 1, 19, 94, 2, 164, 0, 13, 17, 18, 200, 199, 175)
# beside it, on the side towards the camera: eye, brow, mouth corner, nostril, ear. They tell how far the
# head is turned from a straight side view (they lie further back in the picture the more it is)
NEAR = (263, 386, 374, 300, 293, 334, 296, 283, 282, 295, 291, 327, 294, 454)
EAR_W = 1.5           # the ear's direction from the eye, against one landmark


TWIN = {263: 33, 386: 159, 374: 145, 300: 70, 293: 63, 334: 105, 296: 66, 283: 53, 282: 52, 295: 65, 291: 61, 327: 98, 294: 64, 454: 234}


def _twin(i):
    return TWIN[i]


def smooth(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def _turn(P, a):
    """Picture points turned by a (radians), the chin coming down."""
    c, s = math.cos(a), math.sin(a)
    return np.stack([P[..., 0] * c + P[..., 1] * s, -P[..., 0] * s + P[..., 1] * c], -1)


def _blur(v, n):
    g = np.exp(-(np.arange(-3 * n, 3 * n + 1) / n) ** 2 / 2)
    return np.convolve(np.pad(v, 3 * n, "edge"), g / g.sum(), "valid")


def _edge(V, polys, zs):
    """How far forward (smallest y) the middle of the face reaches at each height."""
    mid = np.abs(V[:, 0]) < 0.012
    E = np.array([(q[i], q[i - 1]) for q in polys for i in range(len(q)) if mid[q[i]] and mid[q[i - 1]]])
    A, B = V[E[:, 0]], V[E[:, 1]]
    out = np.full(len(zs), np.nan)
    for k, z in enumerate(zs):
        on = (A[:, 2] - z) * (B[:, 2] - z) <= 0
        if on.any():
            a, b = A[on], B[on]
            t = (z - a[:, 2]) / np.where(np.abs(b[:, 2] - a[:, 2]) < 1e-9, 1e-9, b[:, 2] - a[:, 2])
            out[k] = (a[:, 1] + (b[:, 1] - a[:, 1]) * np.clip(t, 0, 1)).min()
    ok = ~np.isnan(out)
    return np.interp(zs, zs[ok], out[ok])


def _rim(V, polys, zs, turn):
    """The same as _edge for a head turned towards the camera: the outline is wherever the face
    reaches furthest, on the brow and forehead a little to the far side of the middle."""
    near = np.abs(V[:, 0]) < 0.05
    E = np.array([(q[i], q[i - 1]) for q in polys for i in range(len(q)) if near[q[i]] and near[q[i - 1]]])
    u = V[:, 1] * math.cos(turn) + V[:, 0] * math.sin(turn)
    A, B, ua, ub = V[E[:, 0], 2], V[E[:, 1], 2], u[E[:, 0]], u[E[:, 1]]
    out = np.full(len(zs), np.nan)
    for k, z in enumerate(zs):
        on = (A - z) * (B - z) <= 0
        if on.any():
            t = (z - A[on]) / np.where(np.abs(B[on] - A[on]) < 1e-9, 1e-9, B[on] - A[on])
            out[k] = (ua[on] + (ub[on] - ua[on]) * np.clip(t, 0, 1)).min()
    ok = ~np.isnan(out)
    return np.interp(zs, zs[ok], out[ok])


def _pose(V, front, pic):
    """(turn, tilt), radians, of the head in the picture: turned from a straight side view towards the
    camera, chin up. The middle of the face and what lies beside it, against the model's."""
    ok, tri = list(front[0]), front[1]
    at = lambda i: sum(w * V[v] for v, w in zip(*tri[ok.index(i)]))
    ids = [i for i in MARKS + NEAR if i in ok and str(i) in pic["marks"]]
    M, Q = np.array([at(i) for i in ids]), np.array([pic["marks"][str(i)] for i in ids], float)
    w = np.array([1.0 if i in MARKS else 1.5 for i in ids])[:, None]
    best = None
    for turn in np.radians(np.arange(0, 31, 1.0)):
        m2 = np.stack([M[:, 1] * math.cos(turn) + M[:, 0] * math.sin(turn), -M[:, 2]], 1)
        m0 = (m2 * w).sum(0) / w.sum()
        q0 = (Q * w).sum(0) / w.sum()
        zm, zq = (m2 - m0) @ (1, 1j), (Q - q0) @ (1, 1j)
        r = (np.conj(zq) * w[:, 0] @ zm) / (np.conj(zq) * w[:, 0] @ zq)
        cost = (np.abs(zq * r - zm) ** 2 * w[:, 0]).sum()
        if best is None or cost < best[0]:
            best = (cost, turn, -np.angle(r))
    return best[1], best[2]


def solve(V, polys, front, pic):
    """The head's turn first; then the outline fitted twice, as moving the middle of the face
    moves the outline of a turned head a little further along. See _solve."""
    turn, _ = _pose(V, front, pic)
    a = _solve(V, polys, front, pic, turn)
    b = _solve(V + a["move"], polys, front, pic, turn)
    b["move"] = a["move"] + b["move"]
    b["text"] = (f"side view fitted: head turned {math.degrees(turn):.0f} deg to the camera, held {b['pitch']:+.0f} deg (chin up; the ear says "
                 f"{b['by_ear']:+.0f}); outline {a['before'] * 1000:.1f} -> {b['left'] * 1000:.1f} mm off; moved forward or back by up to "
                 f"{np.abs(b['move'][:, 1]).max() * 1000:.0f} mm, up or down by up to {np.abs(b['move'][:, 2]).max() * 1000:.0f} mm")
    return b


def _solve(V, polys, front, pic, turn):
    """V (N, 3): the model, facing -Y, metres; front: the landmarks' (indices, [(vertices, weights)])
    from the front fit. turn: how far the head is turned to the camera; how it is tilted
    comes from the landmarks down the face and the ear. Then the middle of the face is moved onto
    the picture's outline, landmark by landmark, the cheeks and jaw following less and less.
    (Sliders can't: with the few that shape a profile, the outline only fits a head that is also
    turned, and is wrong when seen from the side.) Returns {"move": (N, 3), "pitch", "hair": where the
    hair begins, as (y, z) on the model, "text"}."""
    ok, tri = list(front[0]), front[1]
    at = lambda i: sum(w * V[v] for v, w in zip(*tri[ok.index(i)]))
    ids = [i for i in MARKS if i in ok and str(i) in pic["marks"]]
    M = np.array([at(i) for i in ids])
    C = np.array(pic["outline"], float)
    Q = np.array([pic["marks"][str(i)] for i in ids], float)
    Q = C[((Q[:, None] - C[None]) ** 2).sum(2).argmin(1)]             # onto the outline
    ct, st = math.cos(turn), math.sin(turn)
    seen = lambda p: np.array((p[1] * ct + abs(p[0]) * st, -p[2]))
    m2 = np.stack([M[:, 1] * ct, -M[:, 2]], 1)
    eye, ear = seen(at(263)), seen(at(454))
    e_p = np.array(pic["ear"]) - np.array(pic["eye"][0])
    # tilt, scale and place: the landmarks onto the model's
    want = math.atan2(*(ear - eye)[::-1])
    best = None
    for a in np.radians(np.arange(-30, 45, 0.25)):
        q = _turn(Q, a)
        q0, m0 = q.mean(0), m2.mean(0)
        k = ((q - q0) * (m2 - m0)).sum() / ((q - q0) ** 2).sum()
        if k <= 0:
            continue
        gap = np.linalg.norm((q - q0) * k + m0 - m2, axis=1)
        r = _turn(e_p, a)
        off = (math.atan2(r[1], r[0]) - want + math.pi) % (2 * math.pi) - math.pi
        cost = (gap ** 2).sum() + EAR_W * (off * np.linalg.norm(ear - eye)) ** 2 * 4
        if best is None or cost < best[0]:
            best = (cost, a, k, m0 - q0 * k, off)
    _, a, k, t, off = best
    place = lambda P: _turn(np.asarray(P, float), a) * k + t             # -> (y, -z) on the model
    c, q = place(C), place(Q)
    zs = np.arange(M[:, 2].min() - 0.02, V[:, 2].max(), 0.0005)
    now, rim = _edge(V, polys, zs), _rim(V, polys, zs, turn)
    # heights: landmark to landmark; above the brow and below the chin as at the last one
    order = np.argsort(M[:, 2])
    mz, dz = M[order, 2], -q[order, 1] - M[order, 2]
    lift = _blur(np.clip(np.interp(zs, mz, dz), -0.005, 0.005), 5)
    lift = lift * (1 - smooth(mz[-1], mz[-1] + 0.02, zs))
    cz, first = -c[:, 1], np.argsort(-c[:, 1], kind="stable")
    cy = c[first, 0]
    then = np.interp(zs + lift, cz[first], cy)
    top = cz.max() - 0.02                    # (the hair covers the rest of the forehead)
    fwd = (then - rim) / ct
    fwd = np.where(zs > top, fwd[np.searchsorted(zs, top) - 1] if top < zs[-1] else fwd, fwd)
    low = np.searchsorted(zs, M[ids.index(199), 2])         # (below, the outline turns under: no telling how far forward)
    fwd[:low] = fwd[low]
    fwd = np.clip(fwd, -0.014, 0.014)
    up = smooth(mz[-1], mz[-1] + 0.015, zs)              # (the forehead is smooth: a ripple there is a stray hair)
    fwd = _blur(fwd, 4) * (1 - up) + _blur(fwd, 16) * up
    before = np.abs(then - rim)[(zs > M[ids.index(199), 2]) & (zs < min(top, mz[-1] + 0.03))].mean()
    # the nose stands on the face: what it alone gains goes to it alone
    z_of = lambda i: M[ids.index(i), 2]
    z0, z1 = z_of(2) - 0.002, z_of(168)
    on = (zs > z0) & (zs < z1)
    ground = fwd.copy()
    ground[on] = np.interp(zs[on], [z0, z1], [np.interp(z0, zs, fwd), np.interp(z1, zs, fwd)])
    ground = _blur(ground, 6)
    nose = fwd - ground
    x, y, z = np.abs(V[:, 0]), V[:, 1], V[:, 2]
    f = lambda v: np.interp(z, zs, v)
    here = f(now)
    chin, brow = z_of(175), z_of(8)
    wide = np.interp(z, [chin, z_of(17), z_of(2), z_of(168), brow, brow + 0.04], [0.05, 0.045, 0.045, 0.045, 0.06, 0.075])
    side = 1 - smooth(0.12, 1.0, x / wide)
    deep = 1 - smooth(0.03, 0.085, y - here)
    tall = smooth(chin - 0.045, chin - 0.008, z) * (1 - smooth(V[:, 2].max() - 0.06, V[:, 2].max() - 0.01, z))
    # how much of the nose a point is: from the cheek beside it (0) to the ridge (1)
    base = f(np.interp(zs, [z0, z1], [np.interp(z0, zs, now), np.interp(z1, zs, now)])) + 0.012
    part = np.clip((base - y) / np.maximum(base - here, 0.004), 0, 1) * (1 - smooth(0.012, 0.024, x))
    move = np.zeros_like(V)
    move[:, 1] = (f(ground) * side + f(nose) * part) * deep * tall
    move[:, 2] = f(lift) * side * deep * tall
    # round the chin the outline turns under: there along rays from its middle, forward to straight
    # down, and no further (where the throat begins depends on how the head is held)
    zc = z_of(199)
    hub = np.array([np.interp(zc, zs, now) + 0.018, zc])
    mid = np.abs(x) < 0.012
    E = np.array([(q_[i], q_[i - 1]) for q_ in polys for i in range(len(q_)) if mid[q_[i]] and mid[q_[i - 1]]])
    th = np.radians(np.arange(0, 100, 2.0))
    ray = np.stack([-np.cos(th), -np.sin(th)], 1)

    def reach(A, B):          # the furthest crossing of each ray with the segments A-B
        out = np.full(len(th), np.nan)
        A, B = A - hub, B - hub
        for n, d in enumerate(ray):
            a_, b_ = A[:, 0] * d[1] - A[:, 1] * d[0], B[:, 0] * d[1] - B[:, 1] * d[0]
            on = (a_ * b_ <= 0) & (a_ != b_)
            f_ = a_[on] / (a_[on] - b_[on])
            r_ = ((A[on] + (B[on] - A[on]) * f_[:, None]) @ d)
            r_ = r_[(r_ > 0.006) & (r_ < 0.04)]
            if len(r_):
                out[n] = r_.max()
        return out
    mine, theirs = reach(V[E[:, 0]][:, 1:], V[E[:, 1]][:, 1:]), reach(c[:-1] * (1 / ct, -1), c[1:] * (1 / ct, -1))
    both = ~np.isnan(mine) & ~np.isnan(theirs)
    if both.sum() > 25:
        grow = _blur(np.clip(np.interp(th, th[both], (theirs - mine)[both]), -0.008, 0.008), 3)
        rel = V[:, 1:] - hub
        ang = np.arctan2(-rel[:, 1], -rel[:, 0])              # 0 forward, 90 degrees down
        far = np.linalg.norm(rel, axis=1)
        g = np.interp(ang, th, grow) * (1 - smooth(1.75, 2.6, ang)) * np.clip(far / np.interp(ang, th[both], mine[both]), 0, 1)
        g *= side * (1 - smooth(0.0, 0.03, far - 0.03))
        w = smooth(zc + 0.003, zc - 0.003, z)[:, None]
        move[:, 1:] = move[:, 1:] * (1 - w) + (rel / np.maximum(far, 1e-6)[:, None] * g[:, None]) * w
    new = _rim(V + move, polys, zs, turn)
    left = np.abs(np.interp(zs, cz[first], cy) - new)[(zs > M[ids.index(199), 2]) & (zs < min(top, mz[-1] + 0.03))].mean()
    H = place(np.array(pic["hair"], float).reshape(-1, 2))
    H[:, 0] = (H[:, 0] - 0.065 * st) / ct                 # (on the side of the head)
    pitch = math.degrees(a)
    return {"move": move, "pitch": pitch, "scale": k, "shift": t.tolist(), "hair": np.stack([H[:, 0], -H[:, 1]], 1).round(4).tolist(),
            "before": before, "left": left, "by_ear": pitch - math.degrees(off)}


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("side")
    ap.add_argument("out")
    ap.add_argument("--debug", help="also draw what was found")
    a = ap.parse_args()
    r = trace(a.side, a.debug)
    json.dump(r, open(a.out, "w"))
    print(json.dumps({k: v for k, v in r.items() if k in ("ok", "error", "eye")}))
