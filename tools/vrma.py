"""Body animations (VRMA 1.0) for Open WebUI voice-call avatars: idle, listening, speaking,
and gestures the chat model can play (wave, nod, ...).

VRMA clips are retargeted onto any VRM by humanoid bone name, so they don't depend on the
model. The skeleton here is a plain humanoid in a T-pose with every bone's rest rotation at
identity, so a bone's keyframe rotation is simply its rotation away from the T-pose, in its
parent's frame (VRM 1.0 axes: the avatar faces +Z, +Y is up, its left hand is at +X). three-vrm,
which Open WebUI uses, plays them on the avatar's normalized bones that way.

Open WebUI (0.14): Workspace > Models > edit a model > Voice avatar. Each state (idle,
listening, speaking) takes one looping clip; each gesture needs a name and a description,
which the model reads to decide when to play it.

  python3 tools/vrma.py OUTDIR [--arms 74]
"""
import argparse
import json
import math
import os
import struct

FPS = 30

# ------------------------------------------------------------------ quaternions [x, y, z, w]


def qaxis(axis, angle):
    x, y, z = axis
    n = math.sqrt(x * x + y * y + z * z) or 1
    s = math.sin(angle / 2) / n
    return (x * s, y * s, z * s, math.cos(angle / 2))


def qmul(a, b):
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return (aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
            aw * bw - ax * bx - ay * by - az * bz)


def qinv(q):
    return (-q[0], -q[1], -q[2], q[3])


def qrot(q, v):
    x, y, z, _ = qmul(qmul(q, (*v, 0.0)), qinv(q))
    return (x, y, z)


def qnorm(q):
    n = math.sqrt(sum(c * c for c in q)) or 1
    return tuple(c / n for c in q)


def slerp(a, b, t):
    d = sum(x * y for x, y in zip(a, b))
    if d < 0:
        b, d = tuple(-c for c in b), -d
    if d > 0.9995:
        return qnorm(tuple(x + (y - x) * t for x, y in zip(a, b)))
    th = math.acos(d)
    s = math.sin(th)
    wa, wb = math.sin((1 - t) * th) / s, math.sin(t * th) / s
    return tuple(wa * x + wb * y for x, y in zip(a, b))


def eul(x=0.0, y=0.0, z=0.0):
    """Rotation about X, then Y, then Z (radians)."""
    return qmul(qaxis((0, 0, 1), z), qmul(qaxis((0, 1, 0), y), qaxis((1, 0, 0), x)))


def norm(v):
    n = math.sqrt(sum(c * c for c in v)) or 1
    return tuple(c / n for c in v)


def cross(a, b):
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


def from_matrix(m):
    """Quaternion from a 3x3 rotation given as columns (c0, c1, c2)."""
    (m00, m10, m20), (m01, m11, m21), (m02, m12, m22) = m
    tr = m00 + m11 + m22
    if tr > 0:
        s = math.sqrt(tr + 1) * 2
        return qnorm(((m21 - m12) / s, (m02 - m20) / s, (m10 - m01) / s, s / 4))
    if m00 > m11 and m00 > m22:
        s = math.sqrt(1 + m00 - m11 - m22) * 2
        return qnorm((s / 4, (m01 + m10) / s, (m02 + m20) / s, (m21 - m12) / s))
    if m11 > m22:
        s = math.sqrt(1 + m11 - m00 - m22) * 2
        return qnorm(((m01 + m10) / s, s / 4, (m12 + m21) / s, (m02 - m20) / s))
    s = math.sqrt(1 + m22 - m00 - m11) * 2
    return qnorm(((m02 + m20) / s, (m12 + m21) / s, s / 4, (m10 - m01) / s))


def aim(rest_dir, rest_palm, direction, palm):
    """World rotation taking a limb pointing rest_dir (palm facing rest_palm) to point along
    `direction` with the palm turned as close to `palm` as it can face."""
    def frame(d, p):
        d = norm(d)
        p = tuple(pc - d[i] * sum(a * b for a, b in zip(p, d)) for i, pc in enumerate(p))
        p = norm(p)
        return d, p, cross(d, p)
    r, t = frame(rest_dir, rest_palm), frame(direction, palm)
    # R = T * transpose(Rest): columns of R
    cols = []
    for j in range(3):
        cols.append(tuple(sum(t[k][i] * r[k][j] for k in range(3)) for i in range(3)))
    return from_matrix(cols)


# ------------------------------------------------------------------ skeleton (T-pose, metres)

BONES = [  # name, parent, offset from parent
    ("hips", None, (0, 0.95, 0)),
    ("spine", "hips", (0, 0.10, 0)),
    ("chest", "spine", (0, 0.12, 0)),
    ("upperChest", "chest", (0, 0.12, 0)),
    ("neck", "upperChest", (0, 0.13, 0)),
    ("head", "neck", (0, 0.09, 0)),
    ("leftShoulder", "upperChest", (0.03, 0.09, 0)),
    ("leftUpperArm", "leftShoulder", (0.12, 0, 0)),
    ("leftLowerArm", "leftUpperArm", (0.27, 0, 0)),
    ("leftHand", "leftLowerArm", (0.25, 0, 0)),
    ("rightShoulder", "upperChest", (-0.03, 0.09, 0)),
    ("rightUpperArm", "rightShoulder", (-0.12, 0, 0)),
    ("rightLowerArm", "rightUpperArm", (-0.27, 0, 0)),
    ("rightHand", "rightLowerArm", (-0.25, 0, 0)),
    ("leftUpperLeg", "hips", (0.09, -0.06, 0)),
    ("leftLowerLeg", "leftUpperLeg", (0, -0.42, 0)),
    ("leftFoot", "leftLowerLeg", (0, -0.41, 0)),
    ("rightUpperLeg", "hips", (-0.09, -0.06, 0)),
    ("rightLowerLeg", "rightUpperLeg", (0, -0.42, 0)),
    ("rightFoot", "rightLowerLeg", (0, -0.41, 0)),
]
HIPS_REST = BONES[0][2]
ANIMATED = ["hips", "spine", "chest", "upperChest", "neck", "head",
            "leftShoulder", "leftUpperArm", "leftLowerArm", "leftHand",
            "rightShoulder", "rightUpperArm", "rightLowerArm", "rightHand"]
I = (0.0, 0.0, 0.0, 1.0)
DOWN = (0, -1, 0)   # T-pose palms face down


def arm(pose, side, upper, fore, palm_u=None, palm_f=None, hand=I, shoulder=I):
    """Set an arm from directions in the upper-chest frame: `upper` and `fore` are where the
    upper arm and forearm point; palm_* which way the palm turns (default: towards the body)."""
    s = 1 if side == "left" else -1
    rest = (s, 0, 0)
    inward = (-s, 0, 0)
    wu = aim(rest, DOWN, upper, palm_u or inward)
    wf = aim(rest, DOWN, fore, palm_f or palm_u or inward)
    pose[f"{side}Shoulder"] = shoulder
    pose[f"{side}UpperArm"] = qmul(qinv(shoulder), wu)
    pose[f"{side}LowerArm"] = qmul(qinv(wu), wf)
    pose[f"{side}Hand"] = hand


def down_dirs(side, angle, bend=0.25, forward=0.08, out=0.0):
    """Upper arm hanging `angle` rad below horizontal, elbow bent forward by `bend` rad."""
    s = 1 if side == "left" else -1
    u = norm((s * (math.cos(angle) + out), -math.sin(angle), forward))
    f = norm((u[0] * math.cos(bend), u[1] * math.cos(bend), u[2] + math.sin(bend)))
    return u, f


def relaxed(arms, t=0.0, breath=0.0):
    """The rest pose every clip starts from: standing, arms down, a breath of motion."""
    p = {k: I for k in ANIMATED}
    for side in ("left", "right"):
        u, f = down_dirs(side, arms + 0.02 * breath, bend=0.28)
        arm(p, side, u, f, hand=eul(z=(-0.1 if side == "left" else 0.1)))   # wrists droop in a little
    p["chest"] = eul(x=-0.012 * breath)
    p["upperChest"] = eul(x=-0.01 * breath)
    return p, HIPS_REST


# ------------------------------------------------------------------ clips
# Each returns (seconds, loop, pose(t) -> ({bone: quat}, hips position)).
# Loops use waves whose periods divide the clip length, so the last frame meets the first.

def w(t, period, phase=0.0):
    return math.sin(2 * math.pi * t / period + phase)


def idle(arms):
    def pose(t):
        b = w(t, 4)
        p, _ = relaxed(arms, t, b)
        sway = w(t, 8)
        p["hips"] = eul(z=0.012 * sway)
        p["spine"] = eul(z=-0.01 * sway, y=0.015 * w(t, 8, 1))
        p["neck"] = eul(x=0.02 * w(t, 8, 2))
        p["head"] = eul(y=0.12 * w(t, 8, 0.6) + 0.04 * w(t, 8 / 3), x=0.03 * w(t, 4, 1), z=-0.02 * sway)
        hips = (HIPS_REST[0] + 0.008 * sway, HIPS_REST[1] + 0.002 * b, HIPS_REST[2])
        return p, hips
    return 8.0, True, pose


def listening(arms):
    def pose(t):
        b = w(t, 3)
        p, _ = relaxed(arms, t, b)
        # leaning in, head tilted, an occasional small nod
        nod = max(0.0, w(t, 6, -1.2)) ** 3
        p["spine"] = eul(x=0.04)
        p["chest"] = qmul(p["chest"], eul(x=0.03))
        p["neck"] = eul(x=0.06)
        p["head"] = eul(x=0.04 + 0.1 * nod, y=-0.06 + 0.03 * w(t, 6), z=0.13 + 0.02 * w(t, 6, 1))
        for side in ("left", "right"):   # hands brought slightly together in front
            s = 1 if side == "left" else -1
            u, f = down_dirs(side, arms + 0.05, bend=0.75, forward=0.15)
            arm(p, side, u, norm((f[0] - s * 0.25, f[1], f[2])), hand=eul(z=s * 0.1))
        return p, HIPS_REST
    return 6.0, True, pose


def speaking(arms):
    def pose(t):
        b = w(t, 3)
        p, _ = relaxed(arms, t, b)
        p["spine"] = eul(y=0.05 * w(t, 6), x=0.02)
        p["chest"] = qmul(p["chest"], eul(y=0.03 * w(t, 3)))
        p["head"] = eul(x=0.05 * w(t, 1.5) + 0.02, y=0.1 * w(t, 6, 0.8), z=0.04 * w(t, 3, 0.3))
        # talking hands: forearms come up and open in a loose beat, the right more than the left
        for side, amt, ph in (("right", 1.0, 0.0), ("left", 0.6, 2.2)):
            s = 1 if side == "left" else -1
            beat = 0.5 + 0.5 * w(t, 2, ph)
            u, _ = down_dirs(side, arms + 0.08, forward=0.18)
            lift = 0.6 + 0.4 * amt * beat
            f = norm((s * (0.15 + 0.15 * amt * w(t, 3, ph)), -math.cos(lift), math.sin(lift)))
            arm(p, side, u, f, palm_f=norm((-s * 0.6, 0.6, 0.3)), hand=eul(x=-0.2 * beat * amt))
        return p, HIPS_REST
    return 6.0, True, pose


def gesture(seconds, arms, fn):
    """A one-shot clip: eases from the relaxed pose into fn(t) and back out."""
    def pose(t):
        base, hips = relaxed(arms)
        e = min(1.0, t / 0.35, (seconds - t) / 0.35)
        e = max(0.0, e) ** 2 * (3 - 2 * max(0.0, e))
        target = dict(base)
        target.update(fn(t, base))
        return {k: slerp(base[k], target[k], e) for k in base}, hips
    return seconds, False, pose


def wave(arms):
    def fn(t, base):
        p = dict(base)
        osc = w(t, 0.7)
        arm(p, "right", norm((-0.75, 0.15, 0.35)), norm((-0.3 + 0.3 * osc, 0.95, 0.15)),
            palm_u=(0, 0, 1), palm_f=(0, 0, 1), hand=eul(z=-0.15 * osc))
        p["head"] = eul(z=-0.05, y=-0.08)
        return p
    return gesture(3.0, arms, fn)


def nod(arms):
    def fn(t, base):     # two small quick nods, the second smaller; the head and neck only
        dip = lambda at, long: 0.5 - 0.5 * math.cos(2 * math.pi * (t - at) / long) if 0 < t - at < long else 0.0
        d = dip(0.2, 0.5) + 0.7 * dip(0.72, 0.5)
        return {"head": eul(x=0.15 * d), "neck": eul(x=0.05 * d)}
    return gesture(1.6, arms, fn)


def head_shake(arms):
    def fn(t, base):
        return {"head": eul(y=0.32 * w(t, 0.7)), "neck": eul(y=0.08 * w(t, 0.7))}
    return gesture(2.0, arms, fn)


def shrug(arms):
    def fn(t, base):
        p = dict(base)
        for side in ("left", "right"):
            s = 1 if side == "left" else -1
            u, _ = down_dirs(side, arms + 0.15, forward=0.1)
            arm(p, side, u, norm((s * 0.55, -0.15, 0.82)), palm_f=(0, 1, 0),
                shoulder=eul(z=s * 0.22), hand=eul(z=s * 0.25))
        p["head"] = eul(z=0.12, x=-0.04)
        p["neck"] = eul(x=-0.05)
        return p
    return gesture(2.2, arms, fn)


def think(arms):
    def fn(t, base):
        p = dict(base)
        arm(p, "right", norm((-0.2, -0.75, 0.62)), norm((0.38, 0.82, 0.42)),
            palm_f=(1, 0, 0), hand=eul(x=0.5))
        u, f = down_dirs("left", arms + 0.1, bend=1.3, forward=0.2)
        arm(p, "left", u, norm((f[0] - 0.4, f[1], f[2])))   # forearm across the waist
        p["head"] = eul(x=-0.1, y=0.12 + 0.05 * w(t, 4), z=0.08)
        return p
    return gesture(4.0, arms, fn)


def bow(arms):
    def fn(t, base):
        return {"spine": eul(x=0.28), "chest": eul(x=0.18), "neck": eul(x=0.1), "head": eul(x=0.12)}
    return gesture(2.6, arms, fn)


def clap(arms):
    def fn(t, base):
        p = dict(base)
        c = 0.5 + 0.5 * w(t, 0.45)
        for side in ("left", "right"):
            s = 1 if side == "left" else -1
            u, _ = down_dirs(side, arms - 0.15, forward=0.45)
            arm(p, side, u, norm((-s * (0.25 + 0.25 * c), 0.2, 0.9)), palm_f=(-s, 0, 0))
        return p
    return gesture(2.4, arms, fn)


STATES = {"idle": idle, "listening": listening, "speaking": speaking}
GESTURES = {
    "wave": (wave, "Wave hello or goodbye with the right hand. Use when greeting someone or saying goodbye."),
    "nod": (nod, "Nod yes. Use to agree, confirm or show you understand."),
    "head_shake": (head_shake, "Shake the head no. Use to disagree or say something isn't so."),
    "shrug": (shrug, "Shrug with open palms. Use when unsure or when something can't be helped."),
    "think": (think, "Hand to chin, thinking. Use while considering a hard question."),
    "bow": (bow, "A small polite bow. Use when thanking someone or being formally polite."),
    "clap": (clap, "Clap the hands. Use to celebrate or congratulate."),
}


# ------------------------------------------------------------------ VRMA (binary glTF) writer

def write_vrma(path, seconds, loop, pose):
    n = int(round(seconds * FPS)) + 1
    times = [i / FPS for i in range(n)]
    if loop:   # the last frame repeats the first exactly, so the loop has no seam
        times[-1] = seconds
    frames = [pose(t if not (loop and i == n - 1) else 0.0) for i, t in enumerate(times)]

    blob = bytearray()
    views, accessors = [], []

    def add(values, kind, minmax=False):
        off = len(blob)
        flat = [c for v in values for c in (v if isinstance(v, tuple) else (v,))]
        blob.extend(struct.pack(f"<{len(flat)}f", *flat))
        views.append({"buffer": 0, "byteOffset": off, "byteLength": len(blob) - off})
        acc = {"bufferView": len(views) - 1, "componentType": 5126, "count": len(values), "type": kind}
        if minmax:
            acc["min"], acc["max"] = [min(values)], [max(values)]
        accessors.append(acc)
        while len(blob) % 4:
            blob.append(0)
        return len(accessors) - 1

    t_acc = add(times, "SCALAR", minmax=True)
    index = {b[0]: i for i, b in enumerate(BONES)}
    samplers, channels = [], []
    for bone in ANIMATED:
        qs = [f[0].get(bone, I) for f in frames]
        for i in range(1, len(qs)):   # keep each quaternion on the same side as the last
            if sum(a * b for a, b in zip(qs[i], qs[i - 1])) < 0:
                qs[i] = tuple(-c for c in qs[i])
        samplers.append({"input": t_acc, "output": add([qnorm(q) for q in qs], "VEC4"), "interpolation": "LINEAR"})
        channels.append({"sampler": len(samplers) - 1, "target": {"node": index[bone], "path": "rotation"}})
    samplers.append({"input": t_acc, "output": add([tuple(map(float, f[1])) for f in frames], "VEC3"), "interpolation": "LINEAR"})
    channels.append({"sampler": len(samplers) - 1, "target": {"node": index["hips"], "path": "translation"}})

    nodes = []
    for name, parent, off in BONES:
        nodes.append({"name": name, "translation": list(map(float, off))})
    for i, (name, parent, _) in enumerate(BONES):
        if parent:
            nodes[index[parent]].setdefault("children", []).append(i)
    gltf = {
        "asset": {"version": "2.0", "generator": "make3d vrma.py"},
        "extensionsUsed": ["VRMC_vrm_animation"],
        "extensions": {"VRMC_vrm_animation": {"specVersion": "1.0",
                                               "humanoid": {"humanBones": {b[0]: {"node": i} for i, b in enumerate(BONES)}}}},
        "scene": 0, "scenes": [{"nodes": [0]}], "nodes": nodes,
        "animations": [{"name": os.path.splitext(os.path.basename(path))[0], "channels": channels, "samplers": samplers}],
        "buffers": [{"byteLength": len(blob)}], "bufferViews": views, "accessors": accessors,
    }
    js = json.dumps(gltf, separators=(",", ":")).encode()
    js += b" " * (-len(js) % 4)
    total = 12 + 8 + len(js) + 8 + len(blob)
    with open(path, "wb") as f:
        f.write(struct.pack("<3I", 0x46546C67, 2, total))
        f.write(struct.pack("<2I", len(js), 0x4E4F534A) + js)
        f.write(struct.pack("<2I", len(blob), 0x004E4942) + bytes(blob))


# ------------------------------------------------------------------ head gestures over the idle
# A nod or head shake that moves only the head leaves the rest of the body frozen, which looks
# robotic beside clips made from motion capture. These are laid over the character's own idle
# clip instead: weight, arms, legs and fingers keep moving, and the chest follows the head a
# little late. The listening loop is the whole idle with an attentive head on top. Each is
# (seconds or None for the idle's own length and pace, (t, length) -> {bone: turn added to the idle's}).

def _dip(t, at, long):
    return 0.5 - 0.5 * math.cos(2 * math.pi * (t - at) / long) if 0 < t - at < long else 0.0


def _nod_over(t, _):
    d = lambda t: _dip(t, 0.25, 0.5) + 0.7 * _dip(t, 0.77, 0.55)
    e = _dip(t, 0.0, 2.2)
    return {"head": eul(x=0.15 * d(t), y=0.04 * e, z=0.05 * e), "neck": eul(x=0.06 * d(t - 0.03)),
            "upperChest": eul(x=0.03 * d(t - 0.08)), "chest": eul(x=0.02 * d(t - 0.12), z=-0.015 * e),
            "leftShoulder": eul(z=-0.02 * d(t - 0.1)), "rightShoulder": eul(z=0.02 * d(t - 0.1))}


def _shake_over(t, _):
    d = lambda t: math.sin(2 * math.pi * (t - 0.2) / 0.75) * _dip(t, 0.2, 1.9) if t > 0.2 else 0.0
    e = _dip(t, 0.0, 2.3)
    return {"head": eul(x=0.05 * e, y=0.32 * d(t)), "neck": eul(y=0.09 * d(t - 0.03)),
            "upperChest": eul(y=0.045 * d(t - 0.1)), "chest": eul(y=0.025 * d(t - 0.14), z=0.015 * e)}


def _listen_over(t, long):   # leaning in, head tilted, two small nods and a third by itself
    d = lambda t: _dip(t, 0.24 * long, 0.6) + 0.6 * _dip(t, 0.24 * long + 0.62, 0.6) + 0.8 * _dip(t, 0.7 * long, 0.75)
    e = _dip(t, 0.0, long)   # the tilt deepens and eases; it meets itself where the loop closes
    return {"head": eul(x=0.06 + 0.09 * d(t), y=-0.03, z=0.06 + 0.05 * e), "neck": eul(x=0.04 + 0.04 * d(t - 0.03), z=0.02),
            "upperChest": eul(x=0.02 + 0.015 * d(t - 0.08)), "spine": eul(x=0.03 + 0.015 * e)}


OVER_IDLE = {"nod": (2.2, _nod_over), "head_shake": (2.3, _shake_over), "listening": (None, _listen_over)}
IDLE_PACE = 1.5   # the idle runs this much faster under them: they are short, and idles drift slowly


def write_over(idle, path, seconds, turns):
    """Write `turns` added to the start of the looping clip `idle` as a clip of its own."""
    with open(idle, "rb") as f:
        b = f.read()
    n = struct.unpack_from("<I", b, 12)[0]
    g, data = json.loads(b[20:20 + n]), b[28 + n:]

    def read(i):
        a = g["accessors"][i]
        k = {"SCALAR": 1, "VEC3": 3, "VEC4": 4}[a["type"]]
        off = g["bufferViews"][a["bufferView"]].get("byteOffset", 0) + a.get("byteOffset", 0)
        flat = struct.unpack_from(f"<{a['count'] * k}f", data, off)
        return [flat[j:j + k] for j in range(0, len(flat), k)]

    pace = IDLE_PACE if seconds else 1.0
    seconds = seconds or read(g["animations"][0]["samplers"][0]["input"])[-1][0]
    times = [i / FPS for i in range(int(round(seconds * FPS)) + 1)]
    added = [turns(t, seconds) for t in times]
    bone = {v["node"]: k for k, v in g["extensions"]["VRMC_vrm_animation"]["humanoid"]["humanBones"].items()}
    blob, views, accessors = bytearray(), [], []

    def add(values, kind):
        flat = [c for v in values for c in v]
        views.append({"buffer": 0, "byteOffset": len(blob), "byteLength": 4 * len(flat)})
        blob.extend(struct.pack(f"<{len(flat)}f", *flat))
        accessors.append({"bufferView": len(views) - 1, "componentType": 5126, "count": len(values), "type": kind})
        return len(accessors) - 1

    t_acc = add([(t,) for t in times], "SCALAR")
    accessors[0].update(min=[times[0]], max=[times[-1]])
    samplers, channels = [], []
    for ch in g["animations"][0]["channels"]:
        s, turn = g["animations"][0]["samplers"][ch["sampler"]], ch["target"]["path"] == "rotation"
        at, vals = [x[0] for x in read(s["input"])], read(s["output"])
        out, j = [], 0
        for i, t in enumerate(times):
            u = t * pace
            u = min(u, at[-1]) if u < at[-1] + 1e-3 else u % at[-1]
            j = next(k for k in range(len(at) - 1) if u <= at[k + 1])
            f = max(0.0, (u - at[j]) / (at[j + 1] - at[j]))
            if turn:
                q = qmul(slerp(vals[j], vals[j + 1], f), added[i].get(bone.get(ch["target"]["node"]), I))
                out.append(tuple(-c for c in q) if out and sum(x * y for x, y in zip(q, out[-1])) < 0 else q)
            else:
                out.append(tuple(x + (y - x) * f for x, y in zip(vals[j], vals[j + 1])))
        samplers.append({"input": t_acc, "output": add([qnorm(q) for q in out] if turn else out, "VEC4" if turn else "VEC3"),
                         "interpolation": "LINEAR"})
        channels.append({"sampler": len(samplers) - 1, "target": ch["target"]})
    (g.get("extras") or {}).pop("fitted", None)   # fitclips' note on the idle's own frames
    g["animations"] = [{"name": os.path.splitext(os.path.basename(path))[0], "channels": channels, "samplers": samplers}]
    g.update(buffers=[{"byteLength": len(blob)}], bufferViews=views, accessors=accessors)
    js = json.dumps(g, separators=(",", ":")).encode()
    js += b" " * (-len(js) % 4)
    with open(path, "wb") as f:
        f.write(struct.pack("<3I", 0x46546C67, 2, 28 + len(js) + len(blob)))
        f.write(struct.pack("<2I", len(js), 0x4E4F534A) + js)
        f.write(struct.pack("<2I", len(blob), 0x004E4942) + bytes(blob))


def lay_over_idle(outdir, idle):
    """Redo the folder's hand-keyed head gestures and listening loop over its idle clip (a file name)."""
    src = os.path.join(outdir, idle)
    if not os.path.isfile(src):   # a pack whose idles aren't made yet
        src = os.path.join(outdir, "idle.vrma")
    for name, (seconds, turns) in OVER_IDLE.items():
        dst = os.path.join(outdir, f"{name}.vrma")
        if os.path.isfile(src) and os.path.isfile(dst) and not from_text(outdir, name):
            write_over(src, dst, seconds, turns)


MANIFEST = "openwebui.json"   # in voice-animations/: which clip goes where in Open WebUI


def from_text(outdir, cid):
    """True if <cid>.vrma was made by makevrma (Kimodo): its <cid>.json names the model."""
    try:
        with open(os.path.join(outdir, f"{cid}.json")) as f:
            return "model" in json.load(f)
    except (OSError, ValueError):
        return False


def read_manifest(outdir):
    try:
        with open(os.path.join(outdir, MANIFEST)) as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def write_manifest(outdir, states, gestures, pack=False):
    """states {state: clip id}, gestures [(clip id, description)]. pack=True marks a character
    pack's manifest (makepack), which makevrm then leaves alone."""
    m = {"states": {s: f"{c}.vrma" for s, c in states.items()},
         "gestures": [{"name": n, "description": d, "file": f"{n}.vrma"} for n, d in gestures][:16]}
    if pack:
        m["pack"] = True
    with open(os.path.join(outdir, MANIFEST), "w") as f:
        json.dump(m, f, indent=1, ensure_ascii=False)
    if "idle" in m["states"]:
        lay_over_idle(outdir, m["states"]["idle"])
    old = os.path.join(outdir, "gestures.json")   # the format before the manifest
    if os.path.exists(old):
        os.remove(old)
    return m


def make_all(outdir, arms_deg=74.0):
    """Write the hand-keyed clips to outdir and return its manifest. A clip of the same name
    made from text (a character pack's, via makevrma) is kept, and so is a pack's manifest:
    the pack decides which clip plays where, these fill in what it doesn't have."""
    os.makedirs(outdir, exist_ok=True)
    arms = math.radians(arms_deg)
    clips = {**{n: fn for n, fn in STATES.items()}, **{n: fn for n, (fn, _) in GESTURES.items()}}
    for name, fn in clips.items():
        if not from_text(outdir, name):
            write_vrma(os.path.join(outdir, f"{name}.vrma"), *fn(arms))
    m = read_manifest(outdir)
    if m and m.get("pack"):
        lay_over_idle(outdir, m["states"].get("idle", "idle.vrma"))
        return m
    return write_manifest(outdir, {n: n for n in STATES}, [(n, d) for n, (_, d) in GESTURES.items()])


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("outdir")
    ap.add_argument("--arms", type=float, default=74.0, help="arms hang this many degrees below horizontal (default 74; lower for bulky outfits)")
    a = ap.parse_args()
    m = make_all(a.outdir, a.arms)
    for st, f in m["states"].items():
        print(f"state    {st:11} {f}")
    for g in m["gestures"]:
        print(f"gesture  {g['name']:11} {g['file']}")
