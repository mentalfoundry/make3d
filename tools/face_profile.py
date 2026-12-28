#!/usr/bin/env python3
"""The shape of a face from the side, from a side photo (for human_build.py).

A front picture says nothing about how far the nose, lips, chin and brow stand out. This reads
that from a picture of the head from the side, facing either way:

  ~/3d/venv/bin/python face_profile.py SIDE.jpg OUT.json [--debug OUT.png]

traces the outline from the forehead to the throat, finds the eye, and where the hair begins
behind the cheek. Coordinates are pixels, x to the right, y down, mirrored if need be so that the
face looks left. solve() (numpy only: human_build.py calls it inside Blender) then finds how the
head is held in the picture and the face sliders that give the model the same outline.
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
            "ear": P[454 if turn > 0 else 234].round(2).tolist(), "hair": hair, "size": list(c.shape[1::-1])}


# ------------------------------------------------------------------ the fit

FRONT_W, EYE_W, EAR_W, EAR_FAR, PRIOR, YAW_W = 0.35, 2.0, 2.0, 0.15, 6.0, 0.2      # weights against one millimetre on the outline


def _view(V, pitch, yaw):
    """Points as the picture shows them (metres; x right, y down, the face to the left), the chin
    raised by `pitch` and the head turned towards the camera by `yaw` (radians)."""
    X = V[..., 1] * math.cos(yaw) + V[..., 0] * math.sin(yaw)
    Y = -V[..., 2]
    c, s = math.cos(pitch), math.sin(pitch)
    return np.stack([X * c - Y * s, X * s + Y * c], -1)


def _outline(P, edges, n=140, lo=None, hi=None):
    """The front edge of the figure: for n heights, the edge there and how far along it."""
    A, B = P[edges[:, 0]], P[edges[:, 1]]
    out = []
    for y in np.linspace(lo, hi, n):
        on = np.where((A[:, 1] - y) * (B[:, 1] - y) <= 0)[0]
        if not len(on):
            continue
        t = (y - A[on, 1]) / np.where(np.abs(B[on, 1] - A[on, 1]) < 1e-9, 1e-9, B[on, 1] - A[on, 1])
        x = A[on, 0] + (B[on, 0] - A[on, 0]) * np.clip(t, 0, 1)
        k = x.argmin()
        out.append((edges[on[k], 0], edges[on[k], 1], float(np.clip(t[k], 0, 1))))
    return out


def _normals(Q):
    T = np.gradient(Q, axis=0)
    T /= np.maximum(np.linalg.norm(T, axis=1), 1e-9)[:, None]
    return np.stack([T[:, 1], -T[:, 0]], 1)


def solve(V, polys, D, names, front, pic, log=None):
    """V (N, 3) the model facing -Y, metres; D (K, N, 3) what each slider at 1 moves; front: the
    landmarks' (indices, [(vertices, weights)]) from the front fit. The ear and the eye say how the head is held whatever the profile is like: from
    the outline alone, a raised chin and a jutting one look the same. Returns {"values": {slider:
    weight}, "pitch", "yaw", "text", "hair": where the hair begins, as (y, z) on the model}."""
    C = np.array(pic["outline"])
    keep = np.r_[True, np.linalg.norm(np.diff(C, axis=0), axis=1) > 0]
    C = C[keep]
    seg = np.r_[0, np.cumsum(np.linalg.norm(np.diff(C, axis=0), axis=1))]
    u = np.arange(0, seg[-1], 2.0)
    C = np.stack([np.interp(u, seg, C[:, i]) for i in (0, 1)], 1)
    CN = _normals(np.stack([np.convolve(np.pad(C[:, i], 4, "edge"), np.ones(9) / 9, "valid") for i in (0, 1)], 1))
    ok, tri = front
    ok = list(ok)
    at = lambda i, X: sum(w * X[..., v, :] for v, w in zip(*tri[ok.index(i)]))
    eye_m, eye_d = at(263, V), at(263, D)
    ear_m, ear_d = at(454, V), at(454, D)         # just in front of the ear
    eye_p = np.array(pic["eye"][0])
    ear_p = np.array(pic["ear"])
    chin_m, brow_m = at(152, V), at(10, V)
    mid = np.abs(V[:, 0]) < 0.045
    edges = np.unique(np.sort([(q[i], q[i - 1]) for q in polys for i in range(len(q)) if mid[q[i]] and mid[q[i - 1]]], axis=1), axis=0)
    edges = edges[(V[edges[:, 0], 1] < eye_m[1] + 0.05)]
    # the front view must stay as it is: how each slider moves the front landmarks (x, z)
    F = np.stack([(D[:, v] * np.array(w)[None, :, None]).sum(1)[:, [0, 2]] for v, w in tri], 1).reshape(len(D), -1).T * 1000 * FRONT_W
    F = F / math.sqrt(len(tri) / 140)
    face = np.linalg.norm(brow_m - chin_m)

    def fit(pitch, yaw, rounds, held=None):         # held: these slider values, only place the picture
        x, K = np.zeros(len(D)), len(D)
        R0 = _view(V, pitch, yaw)
        RD = _view(D, pitch, yaw)
        em, am = _view(eye_m, pitch, yaw), _view(ear_m, pitch, yaw)
        lo, hi = _view(brow_m, pitch, yaw)[1], _view(chin_m, pitch, yaw)[1]
        lo, hi = min(lo, hi) - 0.004, max(lo, hi) + 0.012
        fixed = np.array([em, am])         # and the same two in the picture
        fixed_d = np.stack([_view(eye_d, pitch, yaw), _view(ear_d, pitch, yaw)])
        fixed_p, fixed_w = np.array([eye_p, ear_p]), np.array([EYE_W, EAR_W])
        s = np.linalg.norm(eye_p - ear_p) / np.linalg.norm(em - am)
        t = eye_p - s * em
        cost = 9e9
        for it in range(rounds):
            Pc = R0 + np.tensordot(x, RD, 1)
            o = _outline(Pc, edges, 140, lo, hi)
            ia, ib, w = np.array([a for a, _, _ in o]), np.array([b for _, b, _ in o]), np.array([c for _, _, c in o])[:, None]
            m0 = R0[ia] * (1 - w) + R0[ib] * w
            md = RD[:, ia] * (1 - w) + RD[:, ib] * w
            m = Pc[ia] * (1 - w) + Pc[ib] * w
            mn = _normals(m)
            q = s * m + t
            d2 = ((q[:, None] - C[None]) ** 2).sum(2) + (40 if it < 3 else 25) ** 2 * (1 - mn @ CN.T) * 2
            j = d2.argmin(1)
            good = (j > 2) & (j < len(C) - 3)
            N, T = CN[j], C[j]
            gap = np.abs(((q - T) * N).sum(1)) / s * 1000
            wt = good * np.minimum(1, 4 / np.maximum(gap, 1e-6)) ** 0.5
            # unknowns: sliders, ds/s, tx, ty (in mm, all divided by s)
            A = np.zeros((len(m) + 4, K + 3))
            b = np.zeros(len(m) + 4)
            A[:-4, :K] = np.einsum("kpi,pi->pk", md, N) * 1000
            A[:-4, K] = (m0 * N).sum(1) * 1000
            A[:-4, K + 1:] = N
            b[:-4] = (((T - t) / s - m0) * N).sum(1) * 1000
            A[:-4] *= wt[:, None]
            b[:-4] *= wt
            for k in (0, 1):
                at_ = slice(len(m) + 2 * k, len(m) + 2 * k + 2)
                M = np.eye(2)
                if k == 1:     # the ear: its direction from the eye is sure, how far it is less so
                    e_ = (ear_p - eye_p) / np.linalg.norm(ear_p - eye_p)
                    M = np.array([[-e_[1], e_[0]], e_ * EAR_FAR])
                A[at_, :K] = M @ fixed_d[k].T * 1000 * fixed_w[k]
                A[at_, K] = M @ fixed[k] * 1000 * fixed_w[k]
                A[at_, K + 1:] = M * fixed_w[k]
                b[at_] = M @ ((fixed_p[k] - t) / s - fixed[k]) * 1000 * fixed_w[k]
            G = A.T @ A
            G[:K, :K] += F.T @ F + PRIOR ** 2 * np.eye(K)
            G[K:, K:] += np.eye(3) * 1e-6
            g = A.T @ b
            z = np.zeros(K + 3)
            free = np.ones(K + 3, bool)
            if held is not None:
                z[:K], free[:K] = held, False
            for _ in range(25):       # least squares with every slider in 0..1
                z[free] = np.linalg.solve(G[np.ix_(free, free)], g[free] - G[np.ix_(free, ~free)] @ z[~free])
                out = free & np.r_[(z[:K] < 0) | (z[:K] > 1), np.zeros(3, bool)]
                if not out.any():
                    break
                z[:K] = np.clip(z[:K], 0, 1)
                free &= ~out
            x = z[:K]
            t = t + z[K + 1:] / 1000 * s
            s = s * (1 + z[K])
            e = A @ z - b
            cost = (e ** 2).sum() + ((F @ x) ** 2).sum() + PRIOR ** 2 * (x ** 2).sum() + 400 * (1 - good.mean()) + YAW_W * math.degrees(yaw) ** 2
        return cost, x, s, t, np.abs(e[:-4])[good].mean(), (np.linalg.norm(e[-4:-2]) / EYE_W, np.linalg.norm(e[-2:]) / EAR_W), np.abs(F @ x).max() / FRONT_W * math.sqrt(len(tri) / 140)

    deg = math.radians
    grid = [(fit(deg(p), deg(y), 5)[0], p, y) for p in range(-24, 37, 4) for y in (-8, 0, 8, 16, 24)]
    if log:
        for y in (-8, 0, 8, 16, 24):
            log(f"yaw {y:3}: " + " ".join(f"{p}:{c:.0f}" for c, p, yy in grid if yy == y))
    _, p0, y0 = min(grid)
    # several ways to hold the head fit nearly as well, and a hair's difference in the landmarks would
    # pick another one each time: take them all, the better the more
    near = [(fit(deg(p), deg(y), 8), p, y) for p in np.arange(p0 - 4, p0 + 4.1, 1.0) for y in np.arange(y0 - 6, y0 + 6.1, 3.0)]
    c = np.array([n[0][0] for n in near])
    w = np.exp(-(c - c.min()) / (0.12 * c.min()))
    w /= w.sum()
    p1, y1 = (float(sum(w_ * n[i] for w_, n in zip(w, near))) for i in (1, 2))
    cost, x, s, t, err, eye_e, front_e = fit(deg(p1), deg(y1), 10, held=sum(w_ * n[0][1] for w_, n in zip(w, near)))
    err0 = _plain(V, edges, C, CN, fit, deg(p1), deg(y1), s, t)
    x = x.copy()
    for k in range(0, len(names), 2):       # (a slider's two directions come in pairs)
        x[k:k + 2] -= x[k:k + 2].min()
    values = {n: round(float(v), 3) for n, v in zip(names, x) if v > 0.02}
    # the hair's edge, straightened up onto the model
    c_, s_ = math.cos(-deg(p1)), math.sin(-deg(p1))
    H = (np.array(pic["hair"], float).reshape(-1, 2) - t) / s
    H = np.stack([H[:, 0] * c_ - H[:, 1] * s_, H[:, 0] * s_ + H[:, 1] * c_], 1)
    # (it runs over the side of the head, which the turn towards the camera shifts)
    hair = np.stack([(H[:, 0] - 0.065 * math.sin(deg(y1))) / math.cos(deg(y1)), -H[:, 1]], 1).round(4).tolist()
    return {"values": values, "pitch": float(p1), "yaw": float(y1), "scale": float(s), "shift": [float(v) for v in t], "hair": hair,
            "text": f"side view fitted: head held {p1:+.0f} deg (chin up), turned {y1:+.0f} deg; outline error {err0:.1f} -> {err:.1f} mm, "
                    f"eye {eye_e[0]:.1f} mm, ear {eye_e[1]:.1f} mm, front view moved {front_e:.1f} mm at most; {len(values)} sliders"}


def _plain(V, edges, C, CN, fit, pitch, yaw, s, t):
    """Mean distance of the unfitted model's outline from the picture's, held the same way."""
    P = _view(V, pitch, yaw)
    q0 = (C - t) / s
    o = _outline(P, edges, 140, q0[:, 1].min() + 0.004, q0[:, 1].max() - 0.05)
    m = np.array([P[a] * (1 - w) + P[b] * w for a, b, w in o])
    m = m - np.median(m[:, None, :] - q0[((m[:, None] - q0[None]) ** 2).sum(2).argmin(1)][:, None, :], 0)
    return float(np.sqrt(((m[:, None] - q0[None]) ** 2).sum(2).min(1)).mean() * 1000)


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
