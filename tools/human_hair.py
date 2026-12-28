"""Hair grown on a template human (used by human_build.py, in Blender).

Loose hair, chin length or longer, straight, wavy or curly: a few hundred ribbons of strands
(hair cards) start at the parting, run over the head, fall over the shoulders to the front and
the back, and wave. They keep clear of the head, the face, the body and the clothes, and take
their colours from the portrait: roots, lengths, highlights and shadows.
"""
import math
import numpy as np
from mathutils import Vector

#          below the chin: front, back (metres)
LENGTHS = {"chin": (-0.01, 0.01), "shoulder": (0.11, 0.13), "long": (0.27, 0.33)}
#          wave height, wave length
WAVES = {"straight": (0.002, 0.2), "wavy": (0.015, 0.125), "curly": (0.016, 0.055)}
COLS = 8        # texture columns: 0-2 dense, 3-5 medium, 6-7 wisps


def smooth(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def colours(img, lm, fallback):
    """(roots, lengths, lights, darks), sRGB, measured on the portrait (img: H x W x 3, top row
    first; lm: face landmarks in pixels), or made from the fallback colour."""
    fb = np.asarray(fallback, float)
    plain = (fb * 0.75, fb, np.clip(fb * 1.3, 0, 1), fb * 0.45)
    if img is None or lm is None:
        return plain
    H, W = img.shape[:2]
    fw, fh = np.ptp(lm[[234, 454], 0]), np.hypot(*(lm[152] - lm[10]))
    bg = np.median(np.concatenate([img[0], img[:H // 3, 0], img[:H // 3, -1]]), 0)
    skin = np.median(np.concatenate([img[int(y) - 6:int(y) + 6, int(x) - 6:int(x) + 6].reshape(-1, 3) for x, y in lm[[50, 280, 151]]]), 0)

    def zone(x0, y0, x1, y1):
        p = img[int(max(0, y0)):int(min(H, y1)), int(max(0, x0)):int(min(W, x1))].reshape(-1, 3)
        return p[(np.linalg.norm(p - bg, axis=1) > 0.12) & (np.linalg.norm(p - skin, axis=1) > 0.15)] if len(p) else p
    cx, top = lm[10]
    roots = zone(cx - 0.28 * fw, top - 0.24 * fh, cx + 0.28 * fw, top - 0.1 * fh)
    sides = [zone(lm[234][0] - 0.28 * fw, lm[152][1] - 0.35 * fh, lm[234][0] - 0.05 * fw, lm[152][1] + 0.15 * fh),
             zone(lm[454][0] + 0.05 * fw, lm[152][1] - 0.35 * fh, lm[454][0] + 0.28 * fw, lm[152][1] + 0.15 * fh)]
    sides = np.concatenate(sides)
    if len(roots) < 300 or len(sides) < 300:
        return plain

    def band(p, a, b):
        l = p.mean(1)
        return np.median(p[(l >= np.percentile(l, a)) & (l <= np.percentile(l, b))], 0)
    mid = band(sides, 45, 75) * 0.6 + fb * 0.4
    root = np.minimum(band(roots, 8, 45), mid)
    grey = root.mean()                                  # (skin shows through at the parting: no pinker than the lengths)
    root = 0.5 * root + 0.5 * mid / max(mid.mean(), 1e-3) * grey
    root = np.maximum(root, mid * 0.45)
    light, dark = band(sides, 82, 95), band(sides, 8, 25)
    return root, mid, np.maximum(light * 0.7 + mid * 0.45, mid).clip(0, 1), np.maximum(dark, mid * 0.35)


def parting(img, lm):
    """Where the hair parts, left (-) or right (+) of the middle, as a share of the face's width:
    the notch there in the hair's outline against the background (0, the middle, without one)."""
    fw, cx, brow = lm[454][0] - lm[234][0], lm[10][0], int(lm[151][1])
    bg = np.median(np.concatenate([img[:8].reshape(-1, 3), img[:brow, :8].reshape(-1, 3), img[:brow, -8:].reshape(-1, 3)]), 0)
    xs = np.arange(int(max(2, cx - 0.5 * fw)), int(min(img.shape[1] - 2, cx + 0.5 * fw)))
    hair = np.linalg.norm(img[:brow, xs] - bg, axis=2) > 0.35
    hair = np.cumsum(hair, 0) - np.pad(np.cumsum(hair, 0), ((12, 0), (0, 0)))[:-12] >= 11     # (not a loose strand)
    if not hair.any(0).all():
        return 0.0
    y = hair.argmax(0).astype(float)
    y = np.array([np.median(y[max(0, i - 2):i + 3]) for i in range(len(y))])
    # how far the outline dips below a line over it (its upper hull)
    hull = []
    for q in zip(xs, y):
        while len(hull) > 1 and (hull[-1][1] - hull[-2][1]) * (q[0] - hull[-2][0]) >= (q[1] - hull[-2][1]) * (hull[-1][0] - hull[-2][0]):
            hull.pop()
        hull.append(q)
    dip = y - np.interp(xs, *zip(*hull))
    dip[np.abs(xs - cx) > 0.32 * fw] = 0
    if dip.max() < 0.012 * fw:
        return 0.0
    p = (xs[int(dip.argmax())] - cx) / fw
    return float(np.clip(p, -0.25, 0.25)) if abs(p) > 0.06 else 0.0


def scalp_texture(cols, n=512, seed=5):
    """The layer under the roots: fine strands in their colour, running up the picture."""
    rng = np.random.default_rng(seed)
    px = np.ones((n, n, 4), np.float32)
    tone = 0.92 + 0.22 * np.convolve(rng.normal(0, 1, n + 4), np.ones(5) / 5, "valid") + rng.normal(0, 0.09, n)
    along = 1 + 0.05 * np.sin(np.linspace(0, 2 * math.pi, n, endpoint=False))[:, None]
    px[..., :3] = np.clip(np.asarray(cols[0])[None, None] * (tone[None, :] * along)[..., None], 0, 1)
    return px


def texture(cols, n=1024, seed=3):
    """The strands: RGBA (sRGB), first row at the tips. Columns differ in how full they are."""
    rng = np.random.default_rng(seed)
    root, mid, light, dark = [np.asarray(c, float) for c in cols]
    cw = n // COLS
    t = np.linspace(0, 1, n)[:, None]                      # root to tip
    fade = smooth(0.03, 0.42, t)
    img = np.zeros((n, n, 4))
    img[..., :3] = (root * 0.8 * (1 - fade) + (mid * 0.6 + dark * 0.4) * fade)[:, None, :]
    X = np.arange(cw)[None, :] + 0.5
    for c in range(COLS):
        full = c < 3
        shift = (-0.16, 0.0, 0.14, -0.05, 0.12, 0.2, 0.1, 0.2)[c]
        count = 420 if full else 200 if c < 6 else 60
        rgb, alpha = img[:, c * cw:(c + 1) * cw, :3], img[:, c * cw:(c + 1) * cw, 3]
        if full:      # a solid middle under the strands, open towards the tips
            half = cw * 0.40 * (1 - smooth(0.5, 0.9, t))
            alpha[(np.abs(X - cw / 2) < half) & (t > 0.045)] = 1
        # locks: groups of strands that run together
        locks = [(rng.uniform(0.12, 0.88), rng.uniform(0, 6.28), rng.normal(0, 0.5), rng.uniform(0.84, 0.99)) for _ in range(7 if full else 5 if c < 6 else 3)]
        for k in range(count):
            x_, ph, tone, _ = locks[k % len(locks)]
            f = (k / count + rng.normal(0, 0.18) + 0.35 * tone + shift)         # dark ones first, light ones on top
            f = float(np.clip(0.5 + (f - 0.5) * 0.8, 0, 1))
            hue = dark * (1 - f / 0.45) + mid * (f / 0.45) if f < 0.45 else mid * (1 - (f - 0.45) / 0.55) + light * (f - 0.45) / 0.55
            x0 = np.clip(x_ + rng.normal(0, 0.11), 0.05, 0.95) * cw
            end = locks[k % len(locks)][3] - 0.3 * rng.random() ** 1.5
            pull = (x_ * cw - x0) * 0.85 * smooth(0.4, 0.95, t)
            path = x0 + pull + 0.03 * cw * np.sin(2.2 * t * 2 * math.pi * 0.6 + ph)
            start = rng.uniform(0, 0.07)                       # (feathered roots)
            w = rng.uniform(0.55, 1.15) * (1 + 1.1 * smooth(0.55, 1, t))
            on = (np.abs(X - path) < w) & (t < end) & (t > start)
            shade = 1 - 0.08 * np.abs(X - path) / w
            fd = np.clip(fade * (0.75 + 0.9 * f), 0, 1)               # light strands start nearer the root
            here = root * (0.75 + 0.5 * f) * (1 - fd) + hue * fd
            col = np.clip(here[:, None, :] * shade[..., None], 0, 1)
            rgb[on] = np.broadcast_to(col, rgb.shape)[on]
            alpha[on] = 1
    return img[::-1].astype(np.float32)


def scalp(V, eye, ear_y, top):
    """Vertices of the head where hair grows: above a hairline that dips at the temples, runs
    down before the ears, over them, and to the nape."""
    h = top - eye[2]
    az = np.degrees(np.arctan2(np.abs(V[:, 0]), -(V[:, 1] - ear_y)))     # 0 in front, 90 at the ear, 180 behind
    line = eye[2] + np.interp(az, [0, 22, 38, 52, 66, 78, 90, 104, 122, 150, 180],
                              [0.62 * h, 0.61 * h, 0.56 * h, 0.40 * h, 0.16 * h, 0.10 * h, 0.24 * h, 0.12 * h, -0.045, -0.075, -0.08])
    return V[:, 2] > line


def under_strands(V, eye, ear_y, top):
    """scalp(), and in front down the curve in which the strands leave the parting: the scalp's
    own layer reaches there, or skin shows between it and the first strands."""
    h = top - eye[2]
    low = eye[2] + h * np.interp(np.abs(V[:, 0]), [0, 0.008, 0.015, 0.023, 0.030, 0.038, 0.046], [0.585, 0.57, 0.545, 0.505, 0.475, 0.435, 0.39])
    return scalp(V, eye, ear_y, top) | ((V[:, 2] > low) & (np.abs(V[:, 0]) < 0.046) & (V[:, 1] < ear_y - 0.03))


def grow(V, polys, skin_polys, scalp_mask, normals, eye, ear_y, chin, top, axis, length="long", style="wavy",
         part=0.0, forward=True, seed=1, edge=None):
    """Returns verts, faces, uvs (per vertex), normals, cap (vertex count of the scalp's own layer).
    edge: where the hair begins on the side of the face, (z, y) from the ear up, seen in a side picture."""
    rng = np.random.default_rng(seed)
    from mathutils.bvhtree import BVHTree
    solid = BVHTree.FromPolygons([Vector(p) for p in V], polys)
    amp, wavelen = WAVES.get(style, WAVES["wavy"])
    down_f, down_b = LENGTHS.get(length, LENGTHS["long"])
    # the scalp: the skin's faces, those the hairline crosses cut fine and kept up to it (the head's
    # own faces are too coarse for an edge)
    CP, CN, CQ, rooted = [], [], [], []
    wide = under_strands(V, eye, ear_y, top)
    for q in skin_polys:
        q_ = list(q)
        if len(q) != 4 or not (scalp_mask[q_].any() or wide[q_].any() and V[q_, 2].min() > eye[2]):
            continue
        n = 1 if scalp_mask[q_].all() else 12
        u, v = [g.ravel()[:, None] for g in np.meshgrid(np.linspace(0, 1, n + 1), np.linspace(0, 1, n + 1), indexing="ij")]
        mix = lambda X: (X[q[0]] * (1 - u) + X[q[1]] * u) * (1 - v) + (X[q[3]] * (1 - u) + X[q[2]] * u) * v
        P, N, o = mix(V), mix(normals), len(CP)
        ok = np.ones(len(P), bool) if n == 1 else under_strands(P, eye, ear_y, top)
        grows = ok if n == 1 else scalp(P, eye, ear_y, top)
        CP += list(P)
        CN += list(N / np.maximum(np.linalg.norm(N, axis=1), 1e-6)[:, None])
        for a in range(n):
            for b in range(n):
                c = [a * (n + 1) + b, (a + 1) * (n + 1) + b, (a + 1) * (n + 1) + b + 1, a * (n + 1) + b + 1]
                if ok[c].all():
                    CQ.append([o + k for k in c])
                    rooted.append(grows[c].all())
    CP, CN = np.array(CP), np.array(CN)
    F = np.array([t for q, r in zip(CQ, rooted) if r for t in ((q[0], q[1], q[2]), (q[0], q[2], q[3]))])
    A = np.linalg.norm(np.cross(CP[F[:, 1]] - CP[F[:, 0]], CP[F[:, 2]] - CP[F[:, 0]]), axis=1)
    sc = CP[np.unique(F)]
    half = np.percentile(np.abs(sc[:, 0]), 98)
    crown = ear_y + 0.02
    front_y = sc[:, 1].min()

    def roots(n, ok):
        """n roots spread evenly over the scalp, where ok."""
        pts = []
        pick = rng.choice(len(F), 14000, p=A / A.sum())
        u = np.sqrt(rng.random((14000, 1)))
        v = rng.random((14000, 1))
        C = CP[F[pick, 0]] * (1 - u) + CP[F[pick, 1]] * u * (1 - v) + CP[F[pick, 2]] * u * v
        C = C[ok(C)]
        if not len(C):
            return C
        d = np.full(len(C), 9.0)
        i = 0
        for _ in range(min(n, len(C))):
            pts.append(C[i])
            d = np.minimum(d, np.linalg.norm(C - C[i], axis=1))
            i = int(d.argmax())
        return np.array(pts)

    def clear(p, off):
        """p moved out to `off` from the surface; the normal there, and how far it was."""
        loc, n, _, dist = solid.find_nearest(Vector(p), 0.3)
        if loc is None:
            return p, None, 9.0
        loc, n = np.array(loc), np.array(n)
        s = float((p - loc) @ n)
        if s < off:
            if s > 0 and dist > s * 1.5:      # past an edge: straight away from it
                n = (p - loc) / max(dist, 1e-6)
                s = dist
            if s < off:
                p = loc + n * off
        return p, n, max(s, 0.0)

    def face_guard(p, s, soft=0.0):
        """Out of the face: outside the cheeks, between the hairline and the chin; swept back
        behind the edge, where a side picture gives one, coming forward again below the ear."""
        arch = eye[2] + 0.70 * (top - eye[2])
        if edge is not None and chin - 0.05 < p[2] < edge[0][-1]:
            back = np.interp(p[2], edge[0], edge[1]) + soft
            back -= 0.12 * smooth(edge[0][0], chin - 0.05, p[2])
            back = min(back, ear_y + 0.02) - 0.03 * smooth(edge[0][-1] - 0.02, edge[0][-1], p[2])
            back -= 0.035 * smooth(0.2, 0.42, (p[2] - eye[2]) / (top - eye[2]))      # (over the temple, to the scalp's own edge)
            if p[1] < back:
                p = p.copy()
                p[1] = back
                p[0] = s * max(s * p[0], 0.055)
        if p[1] < ear_y - 0.035 and chin - 0.03 < p[2] < arch:
            u = np.clip((arch - p[2]) / (0.62 * (top - eye[2])), 0, 1)       # a round opening
            lim = half * (0.84 * math.sqrt(u * (2 - u)) + 0.08 * smooth(eye[2] + 0.03, eye[2] - 0.04, p[2]))
            if s * p[0] < lim:
                p = p.copy()
                p[0] = s * lim
        elif p[1] < ear_y - 0.02 and p[2] <= chin - 0.03 and s * p[0] < 0.05:      # nor across the throat
            p = p.copy()
            p[0] = s * max(s * p[0], 0.05 * smooth(chin, chin - 0.07, p[2]) + 0.03)
        return p

    def back_at(x, z):
        """How far back the body and clothes reach, here and a little below (None: nothing there)."""
        hits = [solid.ray_cast(Vector((x, 1.0, z - dz)), Vector((0, -1, 0)), 1.2)[0] for dz in (0.0, 0.03, 0.06)]
        ys = [h.y for h in hits if h is not None]
        return max(ys) if ys else None

    def trace(r, off, len_scale):
        here = part * (1 - smooth(crown, crown + 0.05, r[1]))        # the parting ends at the crown
        side = 1.0 if r[0] >= here else -1.0
        fr = forward and r[1] < ear_y - 0.02 - 0.02 * rng.random()      # falls to the front
        z_end = chin - (down_f if fr else down_b) * len_scale
        p, d, s = r.copy(), None, 0.0
        P, ST = [r + 0.0], 0.013
        soft = 0.012 * rng.random() if edge is not None else 0.0
        for _ in range(90):
            q, n, dist = clear(p, 0.0)
            n = n if n is not None else np.array((side, 0, 0))
            back = smooth(crown - 0.05, crown + 0.04, p[1])
            up = max(0.0, n[2])
            want = np.array((side * (1.0 * (1 - back) + 0.06 * back), 0.25 * (1 - back) + 1.0 * back, 0.0)) * up + np.array((0, 0, -1.0))
            if side * here < -0.005 and side * p[0] < 0.01 and n[2] > 0.2:       # from a side parting: up and over the top first
                want = np.array((side, 0.25 * (1 - back) + 0.8 * back, 0.0))
                want = want - n * (want @ n)
            if p[2] < chin + 0.03:        # round the shoulder, to its side
                ax = axis(p[2])
                goal = ax[1] - 0.11
                if not fr:                    # close behind the back, or straight down where it curves away
                    goal = back_at(np.clip(p[0], -0.12, 0.12), p[2])
                    goal = p[1] if goal is None else max(goal + off, min(p[1], goal + off + 0.02))
                by = 1.0 if fr else float(smooth(0.05, 0.10, abs(p[0])))      # (down the middle of the back it just hangs)
                want[1] += np.clip((goal - p[1]) / 0.05, -1, 1) * 0.8 * by
                lim = 0.115 if fr else 0.10
                want[0] += np.clip((side * lim - p[0]) / 0.08, -1, 1) * (0.35 if abs(p[0]) > lim else 0.0)
            if dist < off + 0.02:
                want = want - n * min(0.0, want @ n)
            want /= max(np.linalg.norm(want), 1e-6)
            d = want if d is None else d * 0.55 + want * 0.45
            d /= np.linalg.norm(d)
            p = p + d * ST
            s += ST
            o = 0.002 + (off - 0.002) * smooth(0.0, 0.12, s)
            p = face_guard(p, side, soft)
            p, _, _ = clear(p, o)
            P.append(p)
            if p[2] < z_end or s > 1.0:
                break
        P = np.array(P)
        for _ in range(3):      # ease the kinks
            P[1:-1] = (P[:-2] + 2 * P[1:-1] + P[2:]) / 4
        return P, fr, side, soft

    #         count, offset, width, columns, where the roots are
    near = lambda w: (lambda C: (np.abs(C[:, 0] - part) < w))
    everywhere = lambda C: np.ones(len(C), bool)
    n_ = {"chin": 0.8, "shoulder": 0.9}.get(length, 1.0)
    layers = [(int(120 * n_), 0.006, 0.036, (0, 1, 2), everywhere),
              (int(90 * n_), 0.012, 0.030, (0, 1, 2), lambda C: near(0.055)(C) | (C[:, 1] < front_y + 0.05)),
              (int(80 * n_), 0.015, 0.026, (3, 4, 5), lambda C: near(0.035)(C) & (C[:, 1] < crown + 0.05)),
              (int(34 * n_), 0.017, 0.020, (6, 7), lambda C: near(0.03)(C) & (C[:, 1] < crown))]
    line = lambda C: near(0.006)(C) & (C[:, 1] < crown + 0.03)       # a close row along the parting
    layers += [(int(56 * n_), 0.007, 0.020, (0, 1, 2), line), (int(40 * n_), 0.010, 0.018, (3, 4, 5), line)]
    strands = []
    for count, off, width, cs, ok in layers:
        for r in roots(count, ok):
            o = off * rng.uniform(0.8, 1.2)
            P, fr, side, soft = trace(r, o, rng.uniform(0.82, 1.08))
            if len(P) > 6:
                strands.append([P, fr, side, o, width * rng.uniform(0.8, 1.2), int(rng.choice(cs)), soft])
    # waves, in locks: neighbours share their rhythm and draw together towards the tips
    lock = {}
    for i, (P, fr, side, *_ ) in enumerate(strands):
        k = int(np.argmin(np.abs(P[:, 2] - (chin - 0.0)))) if P[:, 2].min() < chin else len(P) - 1
        a = math.atan2(P[k, 0], P[k, 1] - ear_y)        # 0 behind: a lock may hang down the middle there
        lock.setdefault((side if fr else 0, fr, round(a / math.pi * 9)), []).append(i)
    phase, mean = np.zeros(len(strands)), {}
    for key, ids in lock.items():
        ph = rng.uniform(0, 2 * math.pi)
        for i in ids:
            phase[i] = ph + rng.normal(0, 0.25)
        zs = np.linspace(chin + 0.02, chin - max(down_b, down_f) - 0.05, 30)
        Q = [[np.interp(-zs, -strands[i][0][:, 2], strands[i][0][:, c]) for c in (0, 1)] for i in ids]
        m = np.mean(Q, 0)
        for i in ids:
            mean[i] = (zs, m)
    verts, faces, uvs, norms = [], [], [], []
    for i, (P, fr, side, off, width, col, soft) in enumerate(strands):
        seg = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
        k = max(5, int(seg[-1] / 0.016))
        s = np.linspace(0, seg[-1], k)
        P = np.stack([np.interp(s, seg, P[:, c]) for c in range(3)], 1)
        t = s / s[-1]
        zs, m = mean[i]
        g = 0.5 * smooth(chin + 0.02, chin - max(0.06, down_f), P[:, 2])
        for c in (0, 1):
            P[:, c] += (np.interp(-P[:, 2], -zs, m[c]) - P[:, c]) * g
        T = np.gradient(P, axis=0)
        T /= np.linalg.norm(T, axis=1)[:, None]
        N = np.zeros_like(P)
        for j, p in enumerate(P):
            _, n, dist = clear(p, 0.0)
            ax = axis(p[2])
            rad = np.array((p[0] - ax[0], p[1] - ax[1], 0.0))
            rad /= max(np.linalg.norm(rad), 1e-6)
            w = smooth(0.05, 0.02, dist) * (0.15 + 0.85 * smooth(chin - 0.02, chin + 0.04, p[2])) if n is not None else 0
            N[j] = (n if n is not None else rad) * w + rad * (1 - w)
        for _ in range(2):
            N[1:-1] = (N[:-2] + 2 * N[1:-1] + N[2:]) / 4
        N -= T * (N * T).sum(1)[:, None]
        N /= np.maximum(np.linalg.norm(N, axis=1), 1e-6)[:, None]
        B = np.cross(T, N)
        a = amp * smooth(eye[2] + 0.01, chin - 0.06, P[:, 2]) * rng.uniform(0.75, 1.25)
        w_ = 2 * math.pi * s / (wavelen * rng.uniform(0.94, 1.06)) + phase[i]
        P = P + B * (a * np.sin(w_))[:, None] + N * (a * (0.6 if fr else 0.25) * (1 + np.cos(w_)))[:, None]
        for j in range(1, k):
            P[j] = clear(face_guard(P[j], side, soft), 0.002 + (off - 0.002) * smooth(0.0, 0.12, s[j]))[0]
        for _ in range(3):
            P[1:-1] = (P[:-2] + 2 * P[1:-1] + P[2:]) / 4
        T = np.gradient(P, axis=0)
        T /= np.linalg.norm(T, axis=1)[:, None]
        B = np.cross(T, N)
        B /= np.maximum(np.linalg.norm(B, axis=1), 1e-6)[:, None]
        tw = rng.normal(0, 0.12) + 0.15 * np.sin(w_ * 0.5) * smooth(eye[2], chin - 0.05, P[:, 2])
        B = B * np.cos(tw)[:, None] + N * np.sin(tw)[:, None]
        wd = width * (0.55 + 0.45 * smooth(0, 0.12, t)) * (1 - 0.6 * smooth(0.55, 1, t))
        o0 = len(verts)
        flip = rng.random() < 0.5
        for j in range(k):
            for x in (-0.5, 0.0, 0.5):
                q = P[j] + B[j] * x * wd[j] + N[j] * (0.10 * wd[j] if x == 0 else 0)
                verts.append(q)
                uvs.append(((col + 0.5 + (-x if flip else x) * 0.96) / COLS, 1 - t[j]))
                nn = N[j] + B[j] * x * 0.7
                norms.append(nn / np.linalg.norm(nn))
        for j in range(k - 1):
            for c in (0, 1):
                a0 = o0 + j * 3 + c
                faces.append((a0, a0 + 1, a0 + 4, a0 + 3))
    # the scalp's own layer, so no skin shows between the roots
    ids = sorted({i for q in CQ for i in q})
    at = {v: len(verts) + k for k, v in enumerate(ids)}
    for v in ids:
        verts.append(CP[v] + CN[v] * 0.0025)
        uvs.append((CP[v][1] * 6.0, abs(CP[v][0] - part) * 6.0))       # strands away from the parting
        norms.append(CN[v])
    first_cap = len(faces)
    faces += [tuple(at[i] for i in q) for q in CQ]
    return np.array(verts), faces, np.array(uvs), np.array(norms), first_cap
