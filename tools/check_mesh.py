"""The measuring half of checkavatar.py, run in Blender for its ray casting (no scene needed).

  blender -b --factory-startup --python check_mesh.py -- FOLDER J N   # every Nth frame from J

FOLDER/in.npz: pos (frames, vertices, 3; metres, y up, facing +z; frame 0 is the T-pose), tri,
kind per triangle (0 skin, 1 cloth, 2 hair, 3 face parts), bone per vertex. Writes outJ.json.
"""
import json, math, os, re, sys
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

td, J, N = sys.argv[sys.argv.index("--") + 1:][:3]
J, N = int(J), int(N)
Z = np.load(os.path.join(td, "in.npz"))
POS, TRI, KIND, BONE = Z["pos"].astype(float), Z["tri"], Z["kind"], Z["bone"]
SKIN, CLOTH, HAIR, FACE = range(4)

# glTF splits vertices at texture seams: join them again, within each kind, by T-pose position
vk = np.full(len(BONE), -1)
vk[TRI.ravel()] = np.repeat(KIND, 3)
_, first, weld = np.unique(np.column_stack((vk, np.round(POS[0] / 2e-5))), axis=0, return_index=True, return_inverse=True)
weld = weld.ravel()
POS, BONE, vk, TRI = POS[:, first], BONE[first], vk[first], weld[TRI]
ok = (TRI[:, 0] != TRI[:, 1]) & (TRI[:, 1] != TRI[:, 2]) & (TRI[:, 0] != TRI[:, 2])
TRI, KIND = TRI[ok], KIND[ok]
REST = POS[0]
NV = len(REST)


def place(b):
    """A bone as a part of the body, for people."""
    b = re.sub(r"^.*?(Hips|Spine\d?|Neck|Head|Left|Right)", r"\1", b)
    side = {"L": "left ", "R": "right "}.get(b[:1], "") if b.startswith(("Left", "Right")) else ""
    for k, w in (("Hand", "hand"), ("ForeArm", "forearm"), ("Shoulder", "shoulder"), ("Arm", "upper arm"), ("UpLeg", "thigh"),
                 ("Foot", "foot"), ("Toe", "foot"), ("Leg", "shin"), ("Spine2", "chest"), ("Spine1", "chest"),
                 ("Spine", "waist"), ("Hips", "hips"), ("Neck", "neck"), ("Head", "head")):
        if k in b:
            return side + w
    return "skirt"


PLACE = np.array([place(b) for b in BONE])
is_hand = np.array([p.endswith("hand") for p in PLACE])
is_arm = np.array([p.endswith(("hand", "forearm", "upper arm")) for p in PLACE])
is_leg = np.array([p.endswith(("thigh", "shin", "foot", "skirt")) for p in PLACE])
on_head = PLACE == "head"

E = np.sort(np.concatenate((TRI[:, [0, 1]], TRI[:, [1, 2]], TRI[:, [2, 0]])), 1)
EK = np.tile(KIND, 3)
E, ix, cnt = np.unique(E, axis=0, return_index=True, return_counts=True)
EK = EK[ix]
nbr = [[] for _ in range(NV)]
for a, b in E:
    nbr[a].append(b)
    nbr[b].append(a)

# where to look from: all round, a little above and below
LOOK = [Vector((math.sin(a) * math.cos(e), math.sin(e), math.cos(a) * math.cos(e)))
        for e in (0.0, 0.3, -0.3) for a in np.linspace(0, 2 * math.pi, 12, endpoint=False) + e]


def clusters(ids, least):
    """Groups of neighbouring vertices among ids, those of at least `least`."""
    left, out = set(int(i) for i in ids), []
    while left:
        stack, comp = [left.pop()], []
        while stack:
            i = stack.pop()
            comp.append(i)
            for j in nbr[i]:
                if j in left:
                    left.discard(j)
                    stack.append(j)
        if len(comp) >= least:
            out.append(comp)
    return out


# pieces of clothing
piece = np.full(NV, -1)
pieces = clusters(np.where(vk == CLOTH)[0], 4)
for k, c in enumerate(pieces):
    piece[c] = k
cut = np.unique(E[(cnt == 1) & (EK == SKIN)])
cut = cut[~on_head[cut]]
CE = E[EK == CLOTH]
CL = np.linalg.norm(REST[CE[:, 0]] - REST[CE[:, 1]], axis=1)

trunk = np.where((vk == CLOTH) & np.isin(PLACE, ("chest", "waist")))[0]
fall = np.where(vk == HAIR)[0]      # hair hanging below the shoulders
shoulder = REST[np.isin(PLACE, ("left shoulder", "right shoulder")), 1]
fall = fall[REST[fall, 1] < (np.median(shoulder) if len(shoulder) else 0) - 0.03]
fall = fall if len(fall) > 60 else fall[:0]

found = []


def fault(kind, frame, P, VN, ids, score):
    ids = np.asarray(ids)
    names, n = np.unique(PLACE[ids], return_counts=True)
    mid = ids[np.argmin(np.linalg.norm(P[ids] - P[ids].mean(0), axis=1))]
    found.append({"kind": kind, "frame": int(frame), "where": str(names[n.argmax()]), "score": round(float(score), 2),
                  "at": P[mid].round(4).tolist(), "normal": VN[ids].mean(0).round(3).tolist()})


for fr in range(J, len(POS), N):
    P = POS[fr]
    FN = np.cross(P[TRI[:, 1]] - P[TRI[:, 0]], P[TRI[:, 2]] - P[TRI[:, 0]])
    VN = np.zeros_like(P)
    for k in range(3):
        np.add.at(VN, TRI[:, k], FN)
    VN /= np.maximum(np.linalg.norm(VN, axis=1), 1e-12)[:, None]
    pv = [Vector(p) for p in P]
    tree = {}
    tris = {k: np.where(np.isin(KIND, k))[0] for k in ((CLOTH,), (SKIN, CLOTH, HAIR, FACE))}
    for k, t in tris.items():
        tree[k] = BVHTree.FromPolygons(pv, TRI[t].tolist())
    cloth, whole = tree[(CLOTH,)], tree[(SKIN, CLOTH, HAIR, FACE)]
    ctri = TRI[tris[(CLOTH,)]]

    def seen(i, off=0.0015):
        """How openly vertex i can be seen: the share of the directions it faces that are clear."""
        n = Vector(VN[i])
        o = pv[i] + n * off
        ds = [d for d in LOOK if d.dot(n) > 0.15]
        return sum(whole.ray_cast(o, d, 4)[0] is None for d in ds) / max(len(ds), 1)

    # cut edges of the skin (just inside a hem or a cuff they show from a few directions only)
    vis = [i for i in cut if seen(i) > 0.6]
    for c in clusters(vis, 3):
        fault("cut edge", fr, P, VN, c, len(c) / 6)

    # skin through cloth: cloth just under it, none over it
    out = []
    for i in np.where((vk == SKIN) & ~on_head)[0]:
        n = Vector(VN[i])
        hit = cloth.ray_cast(pv[i] - n * 0.001, -n, 0.025)
        if hit[0] is None:
            continue
        b = ctri[hit[2]]
        if is_arm[i] != is_arm[b].any() or is_leg[i] != is_leg[b].any():      # a hand resting on a hip
            continue
        if cloth.ray_cast(pv[i] + n * 0.001, n, 0.03)[0] is None and seen(i) > 0.4:
            out.append(i)
    for c in clusters(out, 5):
        fault("skin", fr, P, VN, c, len(c) / 8)

    # hands: hidden from everywhere
    for side in ("left hand", "right hand"):
        h = np.where((PLACE == side) & (vk == SKIN))[0][::4]
        if len(h) > 10:
            hid = [i for i in h if seen(i) == 0]
            if len(hid) > 0.6 * len(h):
                fault("hand", fr, P, VN, hid, 3 * len(hid) / len(h))

    # cloth pulled out: edges much longer than in the T-pose
    L = np.linalg.norm(P[CE[:, 0]] - P[CE[:, 1]], axis=1)
    far = CE[(L > 3 * CL) & (L > 0.08)]
    for c in clusters(np.unique(far), 4):
        fault("stretched", fr, P, VN, c, len(c) / 6)

    # long hair sunk into the clothes: cloth just outside it, seen from the middle of the body
    if len(fall):
        mid = P[trunk].mean(0) if len(trunk) else P.mean(0)
        sunk = []
        for i in fall:
            d = Vector((P[i, 0] - mid[0], 0, P[i, 2] - mid[2]))
            if d.length > 0.02 and cloth.ray_cast(pv[i], d.normalized(), 0.08)[0] is not None:
                sunk.append(i)
        if len(sunk) > 0.15 * len(fall):
            fault("hair", fr, P, VN, sunk, 4 * len(sunk) / len(fall))

    # pieces that have left the body
    if len(pieces) > 1:
        for k, c in enumerate(pieces):
            rest_t = TRI[(np.isin(KIND, (SKIN, CLOTH))) & (piece[TRI[:, 0]] != k)]
            other = BVHTree.FromPolygons(pv, rest_t.tolist())
            gap = min(other.find_nearest(pv[i])[3] or 9 for i in c[::max(1, len(c) // 60)])
            if gap > 0.03:
                fault("loose", fr, P, VN, c, gap / 0.03)

    if fr == 0:
        # cloth already in strings: edges far longer than those around them
        typ = np.zeros(NV)
        num = np.zeros(NV)
        for k in (0, 1):
            np.add.at(typ, CE[:, k], CL)
            np.add.at(num, CE[:, k], 1)
        typ /= np.maximum(num, 1)
        med = np.array([np.median([typ[j] for j in nbr[i]]) if nbr[i] else 0 for i in range(NV)])
        long_ = CE[(CL > 0.12) & (CL > 4 * np.minimum(med[CE[:, 0]], med[CE[:, 1]]))]
        for c in clusters(np.unique(long_), 3):
            fault("stretched", fr, P, VN, c, len(c) / 3)
        # holes: small closed edges with nothing passing through and no cloth right behind
        B = E[(cnt == 1) & (EK == CLOTH)]
        at = {}
        for a, b in B:
            at.setdefault(a, []).append(b)
            at.setdefault(b, []).append(a)
        left = set(at)
        while left:
            stack, comp = [left.pop()], []
            while stack:
                i = stack.pop()
                comp.append(i)
                for j in at[i]:
                    if j in left:
                        left.discard(j)
                        stack.append(j)
            if any(len(at[i]) != 2 for i in comp) or len(comp) < 5:
                continue
            c = P[comp]
            size = sum(np.linalg.norm(P[i] - P[j]) for i in comp for j in at[i]) / 2
            if not 0.07 < size < 0.45:
                continue
            m = c.mean(0)
            r = np.linalg.norm(c - m, axis=1).mean()
            n = np.linalg.svd(c - m)[2][2]
            if n @ VN[comp].mean(0) < 0:
                n = -n
            if n @ VN[comp].mean(0) < 0.5:      # the end of a tube (a cuff, a trouser leg): its rim faces sideways
                continue
            if n[1] < -0.5 and m[1] < 0.05:     # under a hem that reaches the floor: nobody sees it
                continue
            if cloth.ray_cast(Vector(m + n * r * 0.5), Vector(-n), r * 0.5 + 0.03)[0] is not None:
                continue
            free = sum(whole.ray_cast(Vector(m + n * 0.004), d, 4)[0] is None for d in LOOK if d.dot(Vector(n)) > 0.15)
            if free >= 3:
                fault("hole", fr, P, VN, comp, size / 0.08)

json.dump(found, open(os.path.join(td, f"out{J}.json"), "w"))
