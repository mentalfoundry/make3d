"""The measuring half of fitclips.py, run in Blender for its ray casting (no scene needed).

  blender -b --factory-startup --python fit_mesh.py -- FOLDER J N   # every Nth clip from J

FOLDER/in.npz: the avatar's mesh with its weights, and its bone matrices at every moment of each
clip; clips.json: joint positions, the shoulders' turns, whether the clip loops. Writes fitJ.json:
{clip: {side: a rotation vector per moment, in the shoulder's frame}}, only for arms in the way.
"""
import json, math, os, re, sys
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

td, J, N = sys.argv[sys.argv.index("--") + 1:][:3]
J, N = int(J), int(N)
Z = np.load(os.path.join(td, "in.npz"))
CLIPS = json.load(open(os.path.join(td, "clips.json")))
POS = np.column_stack((Z["pos"], np.ones(len(Z["pos"])))).astype(float)
IDX, WGT, TRI, KIND = Z["idx"], Z["wgt"].astype(float), Z["tri"], Z["kind"]
BONE = Z["bones"][IDX[np.arange(len(IDX)), WGT.argmax(1)]]
GAP = 0.008                 # leave this much between the hand and the cloth
REACH = 0.2                 # a hand is never deeper than this
MOST = math.radians(40)

arm = np.array([bool(re.search(r"(Left|Right)(Shoulder|Arm|ForeArm|Hand)", b)) for b in BONE])
head = np.array([bool(re.search(r"Head|Neck|Eye|Jaw", b)) for b in BONE])
body = TRI[np.isin(KIND, ("skin", "cloth")) & ~(arm | head)[TRI].any(1)]
used = np.unique(body)
at = np.full(len(POS), -1)
at[used] = np.arange(len(used))
body = at[body].tolist()
skin = np.unique(TRI[KIND == "skin"])
HAND = {}
for s in ("left", "right"):
    h = skin[[s.capitalize() + "Hand" in b for b in BONE[skin]]]
    HAND[s] = h[::max(1, len(h) // 70)]


def pose(M, ids):
    """Vertices ids under bone matrices M (three.js order: columns)."""
    return np.einsum("nk,nkji,nj->ni", WGT[ids], M[IDX[ids]], POS[ids])[:, :3]


def turn(v, r):
    a = np.linalg.norm(r)
    if a < 1e-9:
        return v
    k = r / a
    return v * math.cos(a) + np.cross(k, v) * math.sin(a) + np.outer(v @ k, k) * (1 - math.cos(a))


def compose(a, b):
    """Rotation vector of b after a."""
    q = lambda r: (math.cos(np.linalg.norm(r) / 2), r * (0.5 * np.sinc(np.linalg.norm(r) / 2 / math.pi)))
    (w1, v1), (w2, v2) = q(b), q(a)
    w, v = w1 * w2 - v1 @ v2, w1 * v2 + w2 * v1 + np.cross(v1, v2)
    n = np.linalg.norm(v)
    return v / n * 2 * math.atan2(n, w) if n > 1e-9 else np.zeros(3)


def to_local(q, v):
    u = -np.array(q[:3])
    return v + 2 * np.cross(u, np.cross(u, v) + q[3] * v)


def out_of(c, line):
    """The way out of the body at c: straight away from its middle line."""
    best = None
    for a, b in zip(line, line[1:]):
        d = b - a
        t = np.clip((c - a) @ d / max(d @ d, 1e-9), 0, 1)
        o = c - a - t * d
        if best is None or np.linalg.norm(o) < np.linalg.norm(best[0]):
            best = (o, d / max(np.linalg.norm(d), 1e-9))
    o, d = best
    o = o - d * (o @ d)
    n = np.linalg.norm(o)
    return o / n if n > 0.02 else None


def smooth(r, step, loop):
    """Reach each turn a little early, leave it a little late, and ease between."""
    k = max(1, round(0.25 / step))
    n = len(r)
    ix = np.arange(-3 * k, n + 3 * k)
    ix = ix % (n - 1) if loop else np.clip(ix, 0, n - 1)
    x = r[ix]
    mag = np.linalg.norm(x, axis=1)
    big = np.array([x[max(0, i - k):i + k + 1][mag[max(0, i - k):i + k + 1].argmax()] for i in range(len(x))])
    g = np.exp(-0.5 * (np.arange(-k, k + 1) / (k / 2)) ** 2)
    g /= g.sum()
    return np.column_stack([np.convolve(big[:, c], g, "same") for c in range(3)])[3 * k:3 * k + n]


done = {}
for ci in range(J, len(CLIPS), N):
    clip, mats = CLIPS[ci], Z[f"mats{ci}"].astype(float)
    n = len(mats)
    trees, hands = [], {s: [] for s in HAND}
    for f in range(n):
        trees.append(BVHTree.FromPolygons(pose(mats[f], used).tolist(), body))
        for s in HAND:
            hands[s].append(pose(mats[f], HAND[s]))
    for si, s in enumerate(("left", "right")):
        total = np.zeros((n, 3))        # world frame
        for again in range(5):
            need = np.zeros((n, 3))
            for f in range(n):
                jt = {k: np.array(v) for k, v in clip["joints"][f].items() if v}
                sh = jt[s + "UpperArm"]
                P = sh + turn(hands[s][f] - sh, total[f])
                c = P.mean(0)
                line = [jt["neck"], jt.get("chest", jt["spine"]), jt["hips"],
                        (jt["leftLowerLeg"] + jt["rightLowerLeg"]) / 2, (jt["leftFoot"] + jt["rightFoot"]) / 2]
                d = out_of(c, line)
                if d is None:
                    continue
                dv, deep = Vector(d), []
                for p in P:
                    hit = trees[f].ray_cast(Vector(p + d * REACH), -dv, REACH + GAP)
                    deep.append(REACH + GAP - hit[3] if hit[0] is not None else 0.0)
                deep = np.sort(deep)
                if deep[int(0.9 * len(deep))] < GAP:
                    continue
                far = deep[int(0.97 * (len(deep) - 1))]
                h = c - sh
                ax = np.cross(h, d)
                lever = np.linalg.norm(ax)
                if lever > 0.1:
                    need[f] = ax / lever * min(far / lever, MOST)
            if np.abs(need).max() < 1e-6:
                break
            need = smooth(need, clip["step"], clip["loop"])
            for f in range(n):
                r = compose(total[f], need[f])
                total[f] = r * min(1, MOST / max(np.linalg.norm(r), 1e-9))
        if np.linalg.norm(total, axis=1).max() > math.radians(0.5):
            done.setdefault(ci, {})[s] = [to_local(clip["turns"][f][si], total[f]).round(6).tolist() for f in range(n)]
json.dump(done, open(os.path.join(td, f"fit{J}.json"), "w"))
