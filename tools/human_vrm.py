"""Turn a template human (human_build.py) into a VRM 1.0 voice avatar.

The template body already has what vrm_export.py has to build for TRELLIS models: a T-pose rest,
Mixamo bone names, and real face shapes (the 52 ARKit ones and the Oculus visemes) carried onto
the eyes, teeth, tongue and lashes. So this maps those shapes to VRM's expressions:
  aa/ih/ou/ee/oh   the visemes (mouth, teeth and tongue move together)
  blink(Left/Right), happy, angry, sad, relaxed, surprised   ARKit combinations
  lookUp/Down/Left/Right   the eyes turn (VRM lookAt by expression), so the avatar's gaze can follow
and writes <name>.vrm plus <name>-vrm.png (T-pose; the face closed and saying "aa").

  ~/apps/blender/blender -b --factory-startup --python-exit-code 1 \
      --python ~/3d/tools/human_vrm.py -- MODEL_DIR [--name NAME] [--out FILE.vrm] [--author NAME]
      [--mouth 1.0] [--no-mouth] [--no-expressions] [--tex 2048]
"""
import argparse, math, os, re, sys, time
import bpy
import numpy as np
from mathutils import Vector

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vrmpack  # noqa: E402

argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
ap = argparse.ArgumentParser()
ap.add_argument("model_dir")
ap.add_argument("--name")
ap.add_argument("--out")
ap.add_argument("--author", default="make3d")
ap.add_argument("--mouth", type=float, default=1.0, help="scale of the mouth shapes (1 = as sculpted)")
ap.add_argument("--no-mouth", action="store_true")
ap.add_argument("--no-expressions", action="store_true", help="only the mouth shapes")
ap.add_argument("--tex", type=int, default=2048, help="largest texture size in the VRM")
a = ap.parse_args(argv)
mdir = os.path.abspath(a.model_dir)
name = a.name or os.path.basename(mdir.rstrip("/"))
out_vrm = os.path.abspath(a.out or os.path.join(mdir, f"{name}.vrm"))
T0 = time.time()


def log(msg):
    print(f"[vrm {time.time() - T0:5.1f}s] {msg}", flush=True)


bpy.ops.wm.open_mainfile(filepath=os.path.join(mdir, f"{name}.blend"))
rig = next(o for o in bpy.data.objects if o.type == "ARMATURE")
meshes = [o for o in bpy.data.objects if o.type == "MESH" and o.find_armature() is rig]

# ------------------------------------------------------------------ expressions -> shape mixes
EX = {
    "aa": {"viseme_aa": 1.0}, "ih": {"viseme_I": 1.0}, "ou": {"viseme_U": 1.0},
    "ee": {"viseme_E": 1.0}, "oh": {"viseme_O": 1.0},
    "blink": {"eyeBlinkLeft": 1.0, "eyeBlinkRight": 1.0},
    "blinkLeft": {"eyeBlinkLeft": 1.0}, "blinkRight": {"eyeBlinkRight": 1.0},
    # (a smile is in the cheeks and eyes as much as the mouth, which looks stretched when it does it alone)
    "happy": {"mouthSmileLeft": 0.55, "mouthSmileRight": 0.55, "mouthDimpleLeft": 0.2, "mouthDimpleRight": 0.2,
              "cheekSquintLeft": 0.7, "cheekSquintRight": 0.7, "eyeSquintLeft": 0.5, "eyeSquintRight": 0.5,
              "eyeBlinkLeft": 0.08, "eyeBlinkRight": 0.08},
    "angry": {"browDownLeft": 1.0, "browDownRight": 1.0, "mouthFrownLeft": 0.6, "mouthFrownRight": 0.6,
              "noseSneerLeft": 0.4, "noseSneerRight": 0.4, "eyeSquintLeft": 0.3, "eyeSquintRight": 0.3,
              "mouthPressLeft": 0.4, "mouthPressRight": 0.4},
    "sad": {"browInnerUp": 1.0, "mouthFrownLeft": 0.8, "mouthFrownRight": 0.8, "mouthShrugLower": 0.4,
            "eyeSquintLeft": 0.2, "eyeSquintRight": 0.2},
    "relaxed": {"mouthSmileLeft": 0.35, "mouthSmileRight": 0.35, "eyeBlinkLeft": 0.25,
                "eyeBlinkRight": 0.25, "browInnerUp": 0.15},
    "surprised": {"browInnerUp": 1.0, "browOuterUpLeft": 1.0, "browOuterUpRight": 1.0,
                  "eyeWideLeft": 1.0, "eyeWideRight": 1.0, "jawOpen": 0.3},
    # VRM: left/right are the avatar's own; ARKit's Left is the character's left eye too
    "lookLeft": {"eyeLookOutLeft": 1.0, "eyeLookInRight": 1.0},
    "lookRight": {"eyeLookInLeft": 1.0, "eyeLookOutRight": 1.0},
    "lookUp": {"eyeLookUpLeft": 1.0, "eyeLookUpRight": 1.0},
    "lookDown": {"eyeLookDownLeft": 1.0, "eyeLookDownRight": 1.0},
}
MOUTH = ("aa", "ih", "ou", "ee", "oh")
MOODS = ("happy", "angry", "sad", "relaxed", "surprised")
LOOKS = ("lookLeft", "lookRight", "lookUp", "lookDown")
wanted = [] if a.no_mouth else list(MOUTH)
if not a.no_mouth and not a.no_expressions:
    wanted += ["blink", "blinkLeft", "blinkRight", *MOODS, *LOOKS]
needed = {k for e in wanted for k in EX[e]}

# keep only the shape keys the expressions use (the rest would only bloat the file)
kept = {}
for o in meshes:
    keys = o.data.shape_keys
    if not keys:
        continue
    for kb in list(keys.key_blocks)[1:]:
        if kb.name not in needed:
            o.shape_key_remove(kb)
    if o.data.shape_keys and len(o.data.shape_keys.key_blocks) > 1:
        kept[o.name] = [kb.name for kb in o.data.shape_keys.key_blocks[1:]]
    elif o.data.shape_keys:
        o.shape_key_clear()
if a.mouth != 1.0:   # scale the mouth shapes (a wider or narrower "aa")
    for o in meshes:
        if not o.data.shape_keys:
            continue
        basis = np.zeros(len(o.data.vertices) * 3)
        o.data.shape_keys.key_blocks[0].data.foreach_get("co", basis)
        for kb in o.data.shape_keys.key_blocks[1:]:
            if kb.name.startswith("viseme_") or kb.name == "jawOpen":
                co = np.zeros_like(basis)
                kb.data.foreach_get("co", co)
                kb.data.foreach_set("co", basis + (co - basis) * a.mouth)
missing = sorted(needed - {k for v in kept.values() for k in v})
if missing:
    log(f"warning: no shape keys for {', '.join(missing)}")
log(f"shape keys kept: {sum(len(v) for v in kept.values())} on {len(kept)} meshes")

# ------------------------------------------------------------------ smaller textures
# Open WebUI also caps the total: 32 megapixels across all textures. Shrink what matters least
# first (teeth, tongue, eyes, then the outfit's normal and roughness maps), the face, skin and
# outfit colour last.
BUDGET = 28 * 1024 * 1024


def shrink(img, side):
    if max(img.size) > side:
        k = side / max(img.size)
        img.scale(max(1, int(img.size[0] * k)), max(1, int(img.size[1] * k)))
        img.pack()


used = {n.image for m in bpy.data.materials if m.node_tree for n in m.node_tree.nodes
        if n.type == "TEX_IMAGE" and n.image and m.users}
for img in used:
    shrink(img, a.tex)


def rank(img):
    n = img.name.lower()
    if any(k in n for k in ("teeth", "tongue", "eye", "lash")):
        return 0
    if any(k in n for k in ("normal", "metal", "rough", "beard")):
        return 1
    if "-face" in n or "skin" in n or "diffuse" in n and "lightskinned" in n:
        return 3
    return 2


for rk, side in ((0, 512), (1, 1024), (2, 1024), (3, 1024)):
    if sum(i.size[0] * i.size[1] for i in used) <= BUDGET:
        break
    for img in used:
        if rank(img) == rk:
            shrink(img, side)
log(f"textures: {len(used)}, {sum(i.size[0] * i.size[1] for i in used) / 2**20:.1f} megapixels")

# ------------------------------------------------------------------ on the floor, hips over the origin
bpy.context.view_layer.update()
deps = bpy.context.evaluated_depsgraph_get()
low = min((o.matrix_world @ v.co).z for o in meshes for v in o.evaluated_get(deps).data.vertices)
hips = rig.matrix_world @ rig.data.bones["Hips"].head_local
rig.location += Vector((-hips.x, -hips.y, -low))
bpy.context.view_layer.update()

# ------------------------------------------------------------------ export GLB, add VRMC_vrm
tmp = out_vrm + ".tmp.glb"
for o in bpy.context.view_layer.objects:
    o.select_set(o in meshes or o is rig)
bpy.context.view_layer.objects.active = rig
bpy.ops.export_scene.gltf(filepath=tmp, export_format="GLB", use_selection=True, export_animations=False,
                          export_morph=True, export_morph_normal=False, export_skins=True, export_yup=True,
                          export_apply=False, export_image_format="JPEG", export_jpeg_quality=88)
gl, bin_chunk = vrmpack.read_glb(tmp)
os.remove(tmp)
try:
    human = vrmpack.humanoid(gl)
except ValueError as e:
    sys.exit(str(e))

binds = {}   # shape key name -> [(node, index)] across every mesh that has it
for ni, n in enumerate(gl["nodes"]):
    if "mesh" not in n:
        continue
    for ti, t in enumerate(gl["meshes"][n["mesh"]].get("extras", {}).get("targetNames") or []):
        binds.setdefault(t, []).append((ni, ti))


def expr(name, **over):
    mb = [{"node": ni, "index": ti, "weight": round(w, 3)}
          for k, w in EX[name].items() for ni, ti in binds.get(k, [])]
    e = {"morphTargetBinds": mb, "isBinary": False,
         "overrideBlink": "none", "overrideLookAt": "none", "overrideMouth": "none"}
    e.update(over)
    return e


preset = {}
for e in wanted:
    if not any(k in binds for k in EX[e]):
        continue
    over = {}
    if e in MOODS:
        over["overrideBlink"] = "blend"   # moods narrow the eyes already
    if e in ("blink", "blinkLeft", "blinkRight"):
        over["overrideLookAt"] = "block"
    preset[e] = expr(e, **over)
vrm = {"specVersion": "1.0", "meta": vrmpack.meta(name, a.author), "humanoid": {"humanBones": human}}
if preset:
    vrm["expressions"] = {"preset": preset}
if all(k in preset for k in LOOKS):
    # where the eyes are, relative to the head bone (glTF axes: x, z up, -y forward)
    eyes = [o for o in meshes if "eyeLookUpLeft" in kept.get(o.name, [])]
    head = rig.matrix_world @ rig.data.bones["Head"].head_local
    if eyes:
        V = np.array([(eyes[0].matrix_world @ v.co)[:] for v in eyes[0].data.vertices])
        c = V.mean(0) - np.array(head[:])
        offset = [round(float(c[0]), 4), round(float(c[2]), 4), round(float(-c[1]), 4)]
    else:
        offset = [0.0, 0.06, 0.0]
    rng = lambda deg: {"inputMaxValue": deg, "outputScale": 1.0}
    vrm["lookAt"] = {"type": "expression", "offsetFromHeadBone": offset,
                     "rangeMapHorizontalInner": rng(30.0), "rangeMapHorizontalOuter": rng(30.0),
                     "rangeMapVerticalDown": rng(25.0), "rangeMapVerticalUp": rng(25.0)}
# skirt and hair chains (human_build: add_skirt_bones, hang_hair) -> VRM spring bones, with the
# legs and the back as colliders
node_of = {nd.get("name"): i for i, nd in enumerate(gl["nodes"])}
SPRINGS = {   # chain: (collider group, joint settings, [(bone, radius)])
    "Skirt": ("legs", {"hitRadius": 0.03, "stiffness": 0.8, "gravityPower": 0.4, "dragForce": 0.45},
              [("LeftUpLeg", 0.075), ("RightUpLeg", 0.075), ("LeftLeg", 0.055), ("RightLeg", 0.055)]),
    "Hair": ("back", {"hitRadius": 0.015, "stiffness": 1.0, "gravityPower": 0.15, "dragForce": 0.5},
             [("Spine", 0.08), ("Spine1", 0.08), ("Spine2", 0.08)])}
colliders, groups, springs = [], [], []
for kind, (gname, joint, capsules) in SPRINGS.items():
    chains = sorted({m.group(1) for m in (re.match(rf"({kind}\d+)_\d+$", n_ or "") for n_ in node_of) if m})
    if not chains:
        continue
    first = len(colliders)
    for bn, r in capsules:
        b = rig.data.bones.get(bn)
        if b and bn in node_of:   # capsule along the bone (its local +Y)
            colliders.append({"node": node_of[bn], "shape": {"capsule": {
                "offset": [0.0, 0.0, 0.0], "radius": r, "tail": [0.0, round(b.length, 4), 0.0]}}})
    if len(colliders) > first:
        groups.append({"name": gname, "colliders": list(range(first, len(colliders)))})
    for c in chains:
        joints = [{"node": node_of[f"{c}_{j}"], "gravityDir": [0.0, -1.0, 0.0], **joint}
                  for j in range(10) if f"{c}_{j}" in node_of]
        if joints:
            springs.append({"name": c.lower(), "joints": joints,
                            "colliderGroups": [len(groups) - 1] if len(colliders) > first else []})
    log(f"spring bones: {len(chains)} {kind.lower()} chains, {len(colliders) - first} colliders ({gname})")
if springs:
    gl.setdefault("extensionsUsed", [])
    if "VRMC_springBone" not in gl["extensionsUsed"]:
        gl["extensionsUsed"].append("VRMC_springBone")
    gl.setdefault("extensions", {})["VRMC_springBone"] = {
        "specVersion": "1.0", "colliders": colliders, "colliderGroups": groups, "springs": springs}
data = vrmpack.pack(gl, bin_chunk, vrm, generator="make3d human_vrm.py")
with open(out_vrm, "wb") as f:
    f.write(data)
mib = len(data) / 2 ** 20
log(f"wrote {out_vrm} ({mib:.1f} MiB, {len(human)} humanoid bones, {len(preset)} expressions)")
if len(data) > vrmpack.MAX_BYTES:
    log(f"warning: over Open WebUI's 25 MiB avatar limit; try --tex 1024")

# ------------------------------------------------------------------ check render
scene = bpy.context.scene
scene.render.engine = "BLENDER_EEVEE"
scene.view_settings.view_transform = "Standard"
world = bpy.data.worlds.new("vrm-w")
world.use_nodes = True
world.node_tree.nodes["Background"].inputs[0].default_value = (0.35, 0.35, 0.37, 1)
scene.world = world
for o in list(scene.objects):
    if o.type in {"LIGHT", "CAMERA"}:
        bpy.data.objects.remove(o, do_unlink=True)
for rot, energy in (((50, 0, 30), 3.0), ((60, 0, 210), 1.5)):
    sun = bpy.data.objects.new("sun", bpy.data.lights.new("sun", "SUN"))
    sun.data.energy = energy
    sun.rotation_euler = [math.radians(v) for v in rot]
    scene.collection.objects.link(sun)
cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam"))
cam.data.type = "ORTHO"
cam.rotation_euler = (math.radians(90), 0, 0)
scene.collection.objects.link(cam)
scene.camera = cam
bpy.context.view_layer.update()
deps = bpy.context.evaluated_depsgraph_get()
V = np.array([(o.matrix_world @ v.co)[:] for o in meshes for v in o.evaluated_get(deps).data.vertices])
lo, hi = V.min(0), V.max(0)
shots = []


def shot(path, cx, cz, size, res):
    scene.render.resolution_x = scene.render.resolution_y = res
    cam.data.ortho_scale = size
    cam.location = (cx, lo[1] - 5, cz)
    scene.render.filepath = path
    bpy.ops.render.render(write_still=True)
    shots.append(path)


def set_expr(e, v):
    for o in meshes:
        if o.data.shape_keys:
            for kb in o.data.shape_keys.key_blocks[1:]:
                kb.value = v * EX[e].get(kb.name, 0) if e else 0


shot(os.path.join(mdir, ".vrm-tpose.png"), (lo[0] + hi[0]) / 2, (lo[2] + hi[2]) / 2,
     max(hi[0] - lo[0], hi[2] - lo[2]) * 1.05, 900)
head = rig.matrix_world @ rig.pose.bones["Head"].head
fz, fs = (head.z + hi[2]) / 2, (hi[2] - head.z) * 1.15
face = "aa" in preset
if face:
    set_expr(None, 0)
    shot(os.path.join(mdir, ".vrm-closed.png"), 0, fz, fs, 450)
    set_expr("aa", 0.7)
    shot(os.path.join(mdir, ".vrm-open.png"), 0, fz, fs, 450)
    set_expr(None, 0)
imgs = [bpy.data.images.load(p) for p in shots]
W = 900 + (450 if face else 0)
sheet = np.zeros((900, W, 4), np.float32)


def paste(img, x0, y0):
    w, h = img.size
    sheet[y0:y0 + h, x0:x0 + w] = np.array(img.pixels[:], np.float32).reshape(h, w, 4)


paste(imgs[0], 0, 0)
if face:
    paste(imgs[2], 900, 0)
    paste(imgs[1], 900, 450)
out_img = bpy.data.images.new("vrm-sheet", W, 900, alpha=True)
out_img.pixels.foreach_set(sheet.ravel())
out_img.filepath_raw = os.path.join(mdir, f"{name}-vrm.png")
out_img.file_format = "PNG"
out_img.save()
for p in shots:
    os.remove(p)
print(f"VRM_DONE {out_vrm} bones={len(human)} mouth={'yes' if face else 'no'} mib={mib:.1f}")
