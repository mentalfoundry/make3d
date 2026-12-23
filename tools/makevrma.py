#!/usr/bin/env python3
"""Text prompt -> VRM animation (.vrma) for VRM avatars (Utsuwa, three-vrm apps).

Uses NVIDIA Kimodo (SOMA RP v1.1, NVIDIA Open Model License: commercial use allowed)
through kimodo.cpp on Vulkan, then maps its 30-joint skeleton onto VRM humanoid bones
and writes a VRMC_vrm_animation glTF. Both skeletons rest in a T-pose facing +Z with the
character's left on +X, so local rotations carry over directly.

Prompts work best in plain physical wording: "a person waves with the right hand".
Kimodo makes at most 10 s per clip at 30 fps.

Examples:
  makevrma "a person waves with the right hand" --id wave --seconds 3
  makevrma "a person stands relaxed, shifting weight" --id idle_sway --seconds 8 --loop
  makevrma "a person nods twice" --id nod --preview knight      # + contact sheet on knight.vrm
  makevrma --batch clips.json --out-dir out/mira/voice-animations  # many clips, model loaded once

clips.json: [{"id": "wave", "prompt": "...", "seconds": 3, "loop": false, "seed": 1}, ...]

Output: <out-dir>/<id>.vrma (default ~/3d/out/animations/), plus <id>.json with the
settings. Ids: a letter, then a-z 0-9 _ (fits Open WebUI gestures and Utsuwa actions).
Limits: Open WebUI 10 MiB / 60 s / 16 gestures; Utsuwa 25 MB / 60 s.
"""
import argparse, array, json, math, os, re, shutil, struct, subprocess, sys, tempfile, time

TOOLS = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, TOOLS)
import progress  # noqa: E402

HOME3D = os.path.dirname(TOOLS)
OUT = os.path.join(HOME3D, "out")
KIMODO = os.path.expanduser(os.environ.get("KIMODO_DIR", "~/apps/kimodo.cpp"))
KMD_BIN = os.path.join(KIMODO, "build/release/kmd-generate")
MOTION_GGUF = os.environ.get("KIMODO_MOTION") or os.path.join(KIMODO, "models/kimodo-soma-rp-v1.1-f32.gguf")
TEXT_GGUF = os.environ.get("KIMODO_TEXT") or os.path.join(KIMODO, "Llama-3-Kimodo-Q8_0.gguf")
FPS = 30
MAX_FRAMES = 300          # Kimodo's limit: 10 s
# ids must suit both apps: Open WebUI gestures ^[a-z][a-z0-9_]{0,47}$, Utsuwa [a-z0-9_-]{1,64}
ID_RE = re.compile(r"^[a-z][a-z0-9_]{0,47}$")

# --- SOMA 30-joint skeleton (NVIDIA Kimodo, Apache-2.0 skeleton definition, as copied
# into kimodo.cpp demo/skeletons_extra.go). Parent-local rest offsets in metres.
SOMA = ["Hips", "Spine1", "Spine2", "Chest", "Neck1", "Neck2", "Head", "Jaw", "LeftEye", "RightEye",
        "LeftShoulder", "LeftArm", "LeftForeArm", "LeftHand", "LeftHandThumbEnd", "LeftHandMiddleEnd",
        "RightShoulder", "RightArm", "RightForeArm", "RightHand", "RightHandThumbEnd", "RightHandMiddleEnd",
        "LeftLeg", "LeftShin", "LeftFoot", "LeftToeBase", "RightLeg", "RightShin", "RightFoot", "RightToeBase"]
SOMA_OFFSETS = [
    (0, 0, 0), (-.00013727, .0500376256, -.00053726669), (-1.86574103e-9, .0712530139, -.000298248546),
    (-5.75188398e-9, .0755006305, -.00815970992), (-.00181676517, .263112953, -.00553348292),
    (-2.85102231e-8, .0770939664, .0230258546), (-4.5975437e-8, .0612891595, .0195370861),
    (2.63687901e-5, .0047559225, .0309494062), (.0320638079, .0538020513, .0758688308),
    (-.0322244017, .05361869, .0755823359), (.0162165175, .232371641, .0511341324),
    (.149198457, 2.19397873e-8, -.0550232576), (.287393078, 2.50268389e-9, -2.58787737e-5),
    (.270939812, -7.06625108e-9, 2.60897248e-5), (.122686267, -.0322017573, .0483306876),
    (.190119595, -.00312878387, -.000339570373), (-.0138011824, .231803086, .0521415786),
    (-.150371962, 1.17387901e-7, -.0554560437), (-.287366393, 1.87628082e-8, -2.59709359e-5),
    (-.271336198, -1.16767401e-9, 2.61269368e-5), (-.122642483, -.0321145448, .0480403904),
    (-.190005945, -.00306615542, -.0003157343), (.10043214, -.0843452671, .0259565473),
    (-1e-8, -.432217537, -.00802912805), (1e-8, -.421550959, -.0348152298), (0, -.0505947206, .132315294),
    (-.10047278, -.0829525995, .0262031695), (1e-8, -.433622059, -.00805555828),
    (2e-8, -.421173943, -.0347839785), (-3.42907669e-9, -.0507960932, .132841956)]
J = {n: i for i, n in enumerate(SOMA)}

# VRM bone -> (parent VRM bone, SOMA joints whose local rotations compose into it).
# SOMA has two neck joints; VRM has one neck + head, so Neck2 folds into head.
VRM_MAP = [
    ("hips", None, ["Hips"]), ("spine", "hips", ["Spine1"]), ("chest", "spine", ["Spine2"]),
    ("upperChest", "chest", ["Chest"]), ("neck", "upperChest", ["Neck1"]), ("head", "neck", ["Neck2", "Head"]),
    ("leftShoulder", "upperChest", ["LeftShoulder"]), ("leftUpperArm", "leftShoulder", ["LeftArm"]),
    ("leftLowerArm", "leftUpperArm", ["LeftForeArm"]), ("leftHand", "leftLowerArm", ["LeftHand"]),
    ("rightShoulder", "upperChest", ["RightShoulder"]), ("rightUpperArm", "rightShoulder", ["RightArm"]),
    ("rightLowerArm", "rightUpperArm", ["RightForeArm"]), ("rightHand", "rightLowerArm", ["RightHand"]),
    ("leftUpperLeg", "hips", ["LeftLeg"]), ("leftLowerLeg", "leftUpperLeg", ["LeftShin"]),
    ("leftFoot", "leftLowerLeg", ["LeftFoot"]), ("leftToes", "leftFoot", ["LeftToeBase"]),
    ("rightUpperLeg", "hips", ["RightLeg"]), ("rightLowerLeg", "rightUpperLeg", ["RightShin"]),
    ("rightFoot", "rightLowerLeg", ["RightFoot"]), ("rightToes", "rightFoot", ["RightToeBase"]),
]

# Relaxed hand: Kimodo doesn't animate fingers, and a T-pose rest leaves them flat.
# Degrees of curl per joint; fingers point along +X (left) / -X (right) in the VRM rest,
# palms down, so curling is a rotation about Z.
FINGER_CURL = {"Proximal": 18, "Intermediate": 28, "Distal": 16}
THUMB_CURL = {"Metacarpal": 8, "Proximal": 12, "Distal": 10}


# ---------- quaternions (x, y, z, w) ----------
def qmul(a, b):
    ax, ay, az, aw = a; bx, by, bz, bw = b
    return (aw * bx + ax * bw + ay * bz - az * by, aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw, aw * bw - ax * bx - ay * by - az * bz)


def qconj(q):
    return (-q[0], -q[1], -q[2], q[3])


def qrot(q, v):
    x, y, z, w = q
    tx, ty, tz = 2 * (y * v[2] - z * v[1]), 2 * (z * v[0] - x * v[2]), 2 * (x * v[1] - y * v[0])
    return (v[0] + w * tx + y * tz - z * ty, v[1] + w * ty + z * tx - x * tz, v[2] + w * tz + x * ty - y * tx)


def qaxis(axis, deg):
    h = math.radians(deg) / 2; s = math.sin(h)
    return (axis[0] * s, axis[1] * s, axis[2] * s, math.cos(h))


def qnorm(q):
    n = math.sqrt(sum(c * c for c in q)) or 1.0
    return tuple(c / n for c in q)


def slerp(a, b, t):
    d = sum(x * y for x, y in zip(a, b))
    if d < 0: b = tuple(-c for c in b); d = -d
    if d > 0.9995:
        return qnorm(tuple(x + (y - x) * t for x, y in zip(a, b)))
    th = math.acos(d); s = math.sin(th)
    wa, wb = math.sin((1 - t) * th) / s, math.sin(t * th) / s
    return tuple(wa * x + wb * y for x, y in zip(a, b))


def smoothstep(t):
    return t * t * (3 - 2 * t)


# ---------- Kimodo ----------
class Kimodo:
    """kmd-generate in --server mode: models load once, one line per clip."""

    def __init__(self):
        for p in (KMD_BIN, MOTION_GGUF, TEXT_GGUF):
            if not os.path.exists(p):
                sys.exit(f"missing {p}\nBuild kimodo.cpp and download weights first (see README: makevrma).")
        self.tmp = tempfile.mkdtemp(prefix="makevrma-")
        self.p = subprocess.Popen([KMD_BIN, "--server", MOTION_GGUF, TEXT_GGUF], stdin=subprocess.PIPE,
                                  stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, bufsize=1)

    def generate(self, prompt, frames, steps, seed):
        n = len(os.listdir(self.tmp))
        ptxt, odir = os.path.join(self.tmp, f"p{n}.txt"), os.path.join(self.tmp, f"m{n}")
        with open(ptxt, "w") as f:
            f.write(prompt)
        # transition frames (1-60) only matter between prompt segments; one segment here
        self.p.stdin.write(f"10\t{steps}\t{seed}\t{odir}\t{frames}\t{ptxt}\n"); self.p.stdin.flush()
        line = self.p.stdout.readline().strip()
        if not line.startswith("OK"):
            raise RuntimeError(f"kimodo: {line or 'no answer (crashed?)'}")
        _, nf, nj = line.split("\t")
        nf, nj = int(nf), int(nj)
        if nj != 30:
            raise RuntimeError(f"expected the 30-joint SOMA skeleton, got {nj} joints")
        rot, root = array.array("f"), array.array("f")
        with open(os.path.join(odir, "local_rotations_xyzw.f32"), "rb") as f:
            rot.frombytes(f.read())
        with open(os.path.join(odir, "root_positions.f32"), "rb") as f:
            root.frombytes(f.read())
        rots = [[tuple(rot[(t * 30 + j) * 4:(t * 30 + j) * 4 + 4]) for j in range(30)] for t in range(nf)]
        roots = [tuple(root[t * 3:t * 3 + 3]) for t in range(nf)]
        return rots, roots

    def close(self):
        try:
            self.p.stdin.close(); self.p.wait(timeout=30)
        except Exception:
            self.p.kill()
        shutil.rmtree(self.tmp, ignore_errors=True)


# ---------- motion -> VRM tracks ----------
def to_vrm(rots, roots, keep_root=False):
    """SOMA local rotations -> per-VRM-bone local rotations, hips translation."""
    T = len(rots)
    # Face +Z at the start: remove the hips' initial yaw from the root rotation and path.
    fwd = qrot(rots[0][J["Hips"]], (0, 0, 1))
    yaw = math.degrees(math.atan2(fwd[0], fwd[2]))
    fix = qaxis((0, 1, 0), -yaw)
    x0, z0 = roots[0][0], roots[0][2]
    tracks = {b: [] for b, _, _ in VRM_MAP}
    hips_t = []
    for t in range(T):
        for b, _, src in VRM_MAP:
            q = (0.0, 0.0, 0.0, 1.0)
            for s in src:
                q = qmul(q, rots[t][J[s]])
            if b == "hips":
                q = qmul(fix, q)
            tracks[b].append(qnorm(q))
        p = qrot(fix, (roots[t][0] - x0, roots[t][1], roots[t][2] - z0))
        hips_t.append(p if keep_root else (0.0, p[1], 0.0))
    return tracks, hips_t


def make_loop(tracks, hips_t, frames, blend):
    """Clip of `frames` from a motion `frames + blend` long, whose first `blend` frames
    fade from the tail, so the last frame flows into the first."""
    out_r = {b: [] for b in tracks}
    out_t = []
    for i in range(frames):
        if i < blend:
            w = smoothstep(i / blend)     # 0 -> tail (frame frames+i), 1 -> original
            for b in tracks:
                out_r[b].append(slerp(tracks[b][frames + i], tracks[b][i], w))
            a, c = hips_t[frames + i], hips_t[i]
            out_t.append(tuple(x + (y - x) * w for x, y in zip(a, c)))
        else:
            for b in tracks:
                out_r[b].append(tracks[b][i])
            out_t.append(hips_t[i])
    return out_r, out_t


def rest_offsets():
    """VRM bone -> parent-local rest translation (rest rotations are all identity)."""
    off = {}
    for b, parent, src in VRM_MAP:
        v = [0.0, 0.0, 0.0]
        # the bone sits at its first SOMA joint; folded joints (Neck2) add their offset
        for s in src[:1]:
            v = list(SOMA_OFFSETS[J[s]])
        if b == "head":
            v = [SOMA_OFFSETS[J["Neck2"]][k] + SOMA_OFFSETS[J["Head"]][k] for k in range(3)]
        off[b] = tuple(v)
    # Hips rest height: the rest skeleton's lowest point (toe) sits ~1 cm above the floor.
    low = min(world_rest()[n][1] for n in ("LeftToeBase", "RightToeBase"))
    off["hips"] = (0.0, -low + 0.012, 0.0)
    return off


def world_rest():
    pos = {}
    for i, n in enumerate(SOMA):
        par = SOMA_PARENTS[i]
        o = SOMA_OFFSETS[i]
        pos[n] = o if par < 0 else tuple(pos[SOMA[par]][k] + o[k] for k in range(3))
    return pos


SOMA_PARENTS = [-1, 0, 1, 2, 3, 4, 5, 6, 6, 6, 3, 10, 11, 12, 13, 13, 3, 16, 17, 18, 19, 19, 0, 22, 23, 24, 0, 26, 27, 28]


# ---------- VRMA writer ----------
def write_vrma(path, tracks, hips_t, fingers=True, title=""):
    off = rest_offsets()
    nodes, index = [], {}
    for b, parent, _ in VRM_MAP:
        index[b] = len(nodes)
        nodes.append({"name": b, "translation": list(off[b])})
    finger_nodes = []
    if fingers:
        for side, sgn in (("left", 1), ("right", -1)):
            hand = f"{side}Hand"
            # Rough finger layout in the hand's rest frame (metres); only rotations matter to
            # retargeting, but a sensible rest keeps the file valid for other tools.
            for f, parts, spread in (("Thumb", ("Metacarpal", "Proximal", "Distal"), 0.025),
                                     ("Index", ("Proximal", "Intermediate", "Distal"), 0.02),
                                     ("Middle", ("Proximal", "Intermediate", "Distal"), 0.0),
                                     ("Ring", ("Proximal", "Intermediate", "Distal"), -0.02),
                                     ("Little", ("Proximal", "Intermediate", "Distal"), -0.038)):
                parent = hand
                for k, part in enumerate(parts):
                    b = f"{side}{f}{part}"
                    t = (sgn * (0.085 if k == 0 and f != "Thumb" else 0.03), 0.0, spread if k == 0 else 0.0)
                    if f == "Thumb" and k == 0:
                        t = (sgn * 0.02, -0.01, 0.025)
                    index[b] = len(nodes)
                    nodes.append({"name": b, "translation": list(t)})
                    finger_nodes.append((b, parent, f, part, sgn))
                    parent = b
    children = {}
    for b, parent, _ in VRM_MAP:
        if parent:
            children.setdefault(parent, []).append(index[b])
    for b, parent, *_ in finger_nodes:
        children.setdefault(parent, []).append(index[b])
    for b, kids in children.items():
        nodes[index[b]]["children"] = kids

    T = len(hips_t)
    bin_ = bytearray()
    views, accs = [], []

    def add(data, comp, typ, count, minmax=None):
        while len(bin_) % 4:
            bin_.append(0)
        off_ = len(bin_)
        bin_.extend(data)
        views.append({"buffer": 0, "byteOffset": off_, "byteLength": len(data)})
        a = {"bufferView": len(views) - 1, "componentType": 5126, "count": count, "type": typ}
        if minmax:
            a["min"], a["max"] = minmax
        accs.append(a)
        return len(accs) - 1

    times = [i / FPS for i in range(T)]
    t_acc = add(array.array("f", times).tobytes(), 5126, "SCALAR", T, ([times[0]], [times[-1]]))
    samplers, channels = [], []

    def channel(node, path_, acc):
        samplers.append({"input": t_acc, "output": acc, "interpolation": "LINEAR"})
        channels.append({"sampler": len(samplers) - 1, "target": {"node": node, "path": path_}})

    for b, _, _ in VRM_MAP:
        flat = array.array("f", [c for q in tracks[b] for c in q])
        channel(index[b], "rotation", add(flat.tobytes(), 5126, "VEC4", T))
    flat = array.array("f", [c for p in hips_t for c in p])
    channel(index["hips"], "translation", add(flat.tobytes(), 5126, "VEC3", T))
    for b, _, f, part, sgn in finger_nodes:
        deg = (THUMB_CURL if f == "Thumb" else FINGER_CURL)[part]
        q = qaxis((0, 0, 1), -sgn * deg)
        flat = array.array("f", list(q) * T)
        channel(index[b], "rotation", add(flat.tobytes(), 5126, "VEC4", T))

    while len(bin_) % 4:
        bin_.append(0)
    gltf = {
        "asset": {"version": "2.0", "generator": "make3d makevrma (Kimodo SOMA RP v1.1)"},
        "extensionsUsed": ["VRMC_vrm_animation"],
        "extensions": {"VRMC_vrm_animation": {"specVersion": "1.0", "humanoid": {
            "humanBones": {b: {"node": index[b]} for b in index}}}},
        "scene": 0, "scenes": [{"nodes": [index["hips"]]}], "nodes": nodes,
        "animations": [{"name": title or os.path.splitext(os.path.basename(path))[0],
                        "samplers": samplers, "channels": channels}],
        "buffers": [{"byteLength": len(bin_)}], "bufferViews": views, "accessors": accs,
    }
    js = json.dumps(gltf, separators=(",", ":")).encode()
    js += b" " * ((4 - len(js) % 4) % 4)
    total = 12 + 8 + len(js) + 8 + len(bin_)
    with open(path, "wb") as f:
        f.write(struct.pack("<III", 0x46546C67, 2, total))
        f.write(struct.pack("<II", len(js), 0x4E4F534A)); f.write(js)
        f.write(struct.pack("<II", len(bin_), 0x004E4942)); f.write(bin_)
    return os.path.getsize(path)


# ---------- driver ----------
def make_clip(km, clip, out_dir, steps, fingers):
    cid = clip["id"]
    if not ID_RE.match(cid):
        raise ValueError(f"id {cid!r}: start with a letter, then up to 47 of a-z 0-9 _")
    seconds = float(clip.get("seconds", 4))
    loop = bool(clip.get("loop", False))
    frames = max(15, round(seconds * FPS))
    blend = min(30, frames // 4) if loop else 0
    if frames + blend > MAX_FRAMES:
        frames = MAX_FRAMES - blend
    seed = int(clip.get("seed", 1))
    t0 = time.time()
    rots, roots = km.generate(clip["prompt"], frames + blend, steps, seed)
    tracks, hips_t = to_vrm(rots, roots, keep_root=bool(clip.get("keep_root", False)))
    if loop:
        tracks, hips_t = make_loop(tracks, hips_t, frames, blend)
    path = os.path.join(out_dir, f"{cid}.vrma")
    size = write_vrma(path, tracks, hips_t, fingers=fingers, title=clip.get("name", cid))
    meta = {k: clip[k] for k in clip}
    meta.update(seconds=round(frames / FPS, 2), frames=frames, loop=loop, seed=seed, steps=steps,
                model="Kimodo-SOMA-RP-v1.1", bytes=size)
    with open(os.path.join(out_dir, f"{cid}.json"), "w") as f:
        json.dump(meta, f, indent=1)
    print(f"  {cid}.vrma  {frames / FPS:.1f}s{' loop' if loop else ''}  {size / 1024:.0f} KB  "
          f"({time.time() - t0:.1f}s)  \"{clip['prompt']}\"", flush=True)
    return path


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("prompt", nargs="?", help="what the person does, in plain physical words")
    ap.add_argument("--id", help="file name / Utsuwa action id (a-z 0-9 _ -); default from the prompt")
    ap.add_argument("--seconds", type=float, default=4, help="length, up to 10 (default 4)")
    ap.add_argument("--loop", action="store_true", help="blend the end into the start (idles)")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--keep-root", action="store_true", help="keep walking/travel (default: stays in place)")
    ap.add_argument("--batch", help="JSON list of clips (see top of file)")
    ap.add_argument("--out-dir", default=os.path.join(OUT, "animations"))
    ap.add_argument("--steps", type=int, default=100, help="diffusion steps (default 100)")
    ap.add_argument("--no-fingers", action="store_true", help="don't add the relaxed finger curl")
    ap.add_argument("--preview", metavar="VRM", help="render a contact sheet on this VRM (model name or path)")
    a = ap.parse_args()

    if a.batch:
        clips = json.load(open(a.batch))
    elif a.prompt:
        cid = a.id or re.sub(r"[^a-z0-9]+", "_", re.sub(r"^(a|the) (person|man|woman) ", "", a.prompt.lower())).strip("_")[:40]
        if not cid or not cid[0].isalpha():
            cid = "clip_" + cid
        clips = [{"id": cid, "prompt": a.prompt, "seconds": a.seconds, "loop": a.loop, "seed": a.seed,
                  "keep_root": a.keep_root}]
    else:
        ap.error("give a prompt or --batch")
    for c in clips:
        if not 0.5 <= float(c.get("seconds", 4)) <= 10:
            sys.exit(f"{c['id']}: seconds must be 0.5-10 (Kimodo's limit)")
    out_dir = os.path.abspath(os.path.expanduser(a.out_dir))
    os.makedirs(out_dir, exist_ok=True)

    print(f"== {len(clips)} animation(s) -> {out_dir}", flush=True)
    progress.report(0.02, "loading the motion model")
    km = Kimodo()
    made = []
    try:
        for i, c in enumerate(clips):
            progress.report(0.05 + 0.9 * i / len(clips), f"animation {i + 1}/{len(clips)}: {c['id']}")
            made.append(make_clip(km, c, out_dir, a.steps, not a.no_fingers))
    finally:
        km.close()
    if a.preview:
        progress.report(0.95, "rendering preview")
        import vrma_preview
        sheet = vrma_preview.render(a.preview, made, os.path.join(out_dir, "preview.png"))
        print(f"  preview: {sheet}")
    progress.report(1.0)


if __name__ == "__main__":
    main()
