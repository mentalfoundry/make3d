"""Paint the concept picture's face onto a rigged make3d character's texture.

TRELLIS bakes faces soft: eyes often come out as lid outlines with skin inside, and brows and
lips smear. The concept picture the model was built from has the face sharp, so this renders
the model's face head-on, matches it to the concept with MediaPipe's face landmarks
(face_warp.py: each triangle of the concept's face moved onto the model's), and paints the
result into the base colour texture from the front: only surfaces facing the camera and not
hidden behind hair, feathered at the jawline and hairline, with the concept's colours shifted
to the model's skin tone. The original texture is kept (<name>-basecolor-orig.png) and every
run starts from it, so it can be redone or undone (--restore).

Saves the .blend and re-exports the .glb and .fbx. makevrm picks it up from the .blend.

  ~/apps/blender/blender -b --factory-startup --python-exit-code 1 \\
      --python ~/3d/tools/facepaint.py -- MODEL_DIR [--name NAME] [--image CONCEPT] [--restore]
"""
import argparse, json, math, os, subprocess, sys, time
import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
ap = argparse.ArgumentParser()
ap.add_argument("model_dir")
ap.add_argument("--name")
ap.add_argument("--image", help="the picture to take the face from (default: concept.png)")
ap.add_argument("--strength", type=float, default=1.0, help="0-1: how much of the concept's face to use")
ap.add_argument("--restore", action="store_true", help="put the original texture back")
a = ap.parse_args(argv)
mdir = os.path.abspath(os.path.expanduser(a.model_dir))
name = a.name or os.path.basename(mdir.rstrip("/"))
T0 = time.time()
VENV_PY = os.path.expanduser("~/3d/venv/bin/python")
TOOLS = os.path.dirname(os.path.abspath(__file__))


def log(msg):
    print(f"[face {time.time() - T0:5.1f}s] {msg}", flush=True)


def smoothstep(e0, e1, x):
    t = np.clip((x - e0) / (e1 - e0), 0.0, 1.0)
    return t * t * (3 - 2 * t)


blend = os.path.join(mdir, f"{name}.blend")
if not os.path.isfile(blend):
    sys.exit(f"no {blend}")
bpy.ops.wm.open_mainfile(filepath=blend)
rig = next((o for o in bpy.data.objects if o.type == "ARMATURE"), None)
body = next((o for o in bpy.data.objects if o.type == "MESH" and (rig is None or o.find_armature() is rig)), None)
if body is None:
    sys.exit("no mesh")
mat = body.active_material
tex = next((n.image for n in mat.node_tree.nodes if n.type == "TEX_IMAGE" and n.image
            and n.image.colorspace_settings.name == "sRGB"), None) if mat and mat.use_nodes else None
if tex is None:
    sys.exit("no base colour texture on the model")
W, H = tex.size
orig_png = os.path.join(mdir, f"{name}-basecolor-orig.png")


def load_pixels(path):
    img = bpy.data.images.load(path)
    px = np.array(img.pixels[:], np.float32).reshape(H, W, 4)
    bpy.data.images.remove(img)
    return px


def export():
    tex.pack()
    bpy.ops.object.select_all(action="DESELECT")
    for o in (body, rig):
        if o:
            o.select_set(True)
    bpy.context.view_layer.objects.active = rig or body
    bpy.ops.export_scene.gltf(filepath=os.path.join(mdir, f"{name}.glb"), export_format="GLB", use_selection=True)
    bpy.ops.export_scene.fbx(filepath=os.path.join(mdir, f"{name}.fbx"), use_selection=True, path_mode="COPY",
                             embed_textures=True, add_leaf_bones=False, apply_scale_options="FBX_SCALE_ALL")
    for o in list(bpy.data.objects):
        if o.type in {"LIGHT", "CAMERA"}:
            bpy.data.objects.remove(o, do_unlink=True)
    bpy.context.preferences.filepaths.save_version = 0
    bpy.ops.wm.save_as_mainfile(filepath=blend, compress=True)


if a.restore:
    if not os.path.isfile(orig_png):
        sys.exit("no original texture saved: the face was never painted")
    tex.pixels.foreach_set(load_pixels(orig_png).ravel())
    tex.update()
    export()
    log("original texture restored")
    print("FACE_DONE restored")
    sys.exit(0)

concept = os.path.expanduser(a.image) if a.image else next(
    (os.path.join(mdir, f"{b}{e}") for b in ("concept", "look-concept")   # look-concept: an outfit
     for e in (".png", ".jpg", ".jpeg", ".webp") if os.path.isfile(os.path.join(mdir, f"{b}{e}"))),
    os.path.join(mdir, "concept.png"))
if not os.path.isfile(concept):
    sys.exit(f"no {concept}: give the picture with --image")

# the original texture: saved once, and every run paints from it
if not os.path.isfile(orig_png):
    keep = bpy.data.images.new("orig", W, H, alpha=True)
    keep.pixels.foreach_set(np.array(tex.pixels[:], np.float32))
    keep.filepath_raw = orig_png
    keep.file_format = "PNG"
    keep.save()
    bpy.data.images.remove(keep)
    log(f"saved the original texture: {os.path.basename(orig_png)}")
base = load_pixels(orig_png)
tex.pixels.foreach_set(base.ravel())   # render from the original too

# ------------------------------------------------------------ where the face is
V = np.array([v.co[:] for v in body.data.vertices])
lo, hi = V.min(0), V.max(0)
height = hi[2] - lo[2]
jpath = os.path.join(mdir, f"{name}-joints.json")
if not os.path.isfile(jpath):
    sys.exit(f"no {jpath}: the face is found from the rigger's landmarks")
J = json.load(open(jpath))["body"]
S = max(hi[0] - lo[0], height) * 1.1
cx0, cz0 = (lo[0] + hi[0]) / 2, (lo[2] + hi[2]) / 2


def xz(*names):
    u = sum(J[n][0] for n in names) / len(names)
    v = sum(J[n][1] for n in names) / len(names)
    return cx0 + (u - 0.5) * S, cz0 + (0.5 - v) * S


mx, mz = xz("mouth_l", "mouth_r")
ez = xz("l_eye", "r_eye")[1]
d = ez - mz
if d <= 0.01 * height:
    sys.exit("couldn't place the face from the landmarks")
cx, cz, size = mx, mz + 0.6 * d, 5.0 * d     # the whole face, forehead to chin, with a margin

# ------------------------------------------------------------ front render of the face
scene = bpy.context.scene
scene.render.engine = "BLENDER_EEVEE"
scene.view_settings.view_transform = "Standard"
R = 768
scene.render.resolution_x = scene.render.resolution_y = R
scene.render.resolution_percentage = 100
scene.render.film_transparent = False
w = bpy.data.worlds.new("fp-w"); w.use_nodes = True
w.node_tree.nodes["Background"].inputs[0].default_value = (0.5, 0.5, 0.52, 1)
scene.world = w
for rot, energy in (((60, 0, 0), 3.0), ((70, 0, 40), 1.2), ((70, 0, -40), 1.2)):
    sun = bpy.data.objects.new("fp-sun", bpy.data.lights.new("fp-sun", "SUN"))
    sun.data.energy = energy
    sun.rotation_euler = [math.radians(v) for v in rot]
    scene.collection.objects.link(sun)
cam = bpy.data.objects.new("fp-cam", bpy.data.cameras.new("fp-cam"))
cam.data.type = "ORTHO"; cam.data.ortho_scale = size
cam.rotation_euler = (math.radians(90), 0, 0)
cam.location = (cx, lo[1] - 5 * height, cz)
scene.collection.objects.link(cam)
scene.camera = cam
render_png = os.path.join(mdir, ".face-render.png")
warp_png = os.path.join(mdir, ".face-warp.png")
scene.render.filepath = render_png
bpy.ops.render.render(write_still=True)
r = subprocess.run([VENV_PY, "-I", os.path.join(TOOLS, "face_warp.py"), concept, render_png, warp_png,
                    "--json", os.path.join(mdir, f"{name}-face.json")], capture_output=True, text=True, timeout=300)
try:
    res = json.loads(r.stdout.strip().splitlines()[-1])
except (ValueError, IndexError):
    res = {"ok": False, "error": (r.stderr or "face_warp.py printed nothing")[-400:]}
if not res.get("ok"):
    for p in (render_png, warp_png):
        if os.path.exists(p):
            os.remove(p)
    sys.exit(f"couldn't match the faces: {res.get('error')}")
log(f"concept face matched to the model ({res['face_px']} px across on a {R} px render)")
wimg = bpy.data.images.load(warp_png)
warp = np.array(wimg.pixels[:], np.float32).reshape(R, R, 4)[::-1]   # rows top-down, like the PNG
bpy.data.images.remove(wimg)
for p in (render_png, warp_png):
    os.remove(p)

# ------------------------------------------------------------ paint it into the texture
me = body.data
me.calc_loop_triangles()
tris = me.loop_triangles
uv = np.zeros(len(me.loops) * 2, np.float32)
me.uv_layers.active.data.foreach_get("uv", uv)
uv = uv.reshape(-1, 2)
bvh = BVHTree.FromPolygons([v.co.copy() for v in me.vertices], [p.vertices[:] for p in me.polygons])

frame = lambda x, z: ((x - cx) / size + 0.5, 0.5 - (z - cz) / size)   # world -> render (0-1, v down)
acc_new = np.zeros((H, W, 3), np.float32)
acc_w = np.zeros((H, W), np.float32)
painted = 0
for t in tris:
    vs = [V[i] for i in t.vertices]
    c = sum(vs) / 3
    fu, fv = frame(c[0], c[2])
    if not (0.02 < fu < 0.98 and 0.02 < fv < 0.98):
        continue
    n = t.normal
    facing = float(smoothstep(0.25, 0.6, -n[1]))   # the face looks down -Y
    if facing <= 0:
        continue
    hit = bvh.ray_cast(Vector((c[0], lo[1] - 1, c[2])), Vector((0, 1, 0)))
    if hit[2] != t.polygon_index:          # hidden behind hair, a hat, glasses...
        continue
    P = np.array(vs)
    T = np.array([uv[li] for li in t.loops]) * (W, H)   # texel space (x right, y up)
    x0, y0 = np.floor(T.min(0)).astype(int)
    x1, y1 = np.ceil(T.max(0)).astype(int)
    x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, W - 1), min(y1, H - 1)
    if x1 < x0 or y1 < y0:
        continue
    gx, gy = np.meshgrid(np.arange(x0, x1 + 1) + 0.5, np.arange(y0, y1 + 1) + 0.5)
    (ax, ay), (bx, by), (qx, qy) = T
    den = (by - qy) * (ax - qx) + (qx - bx) * (ay - qy)
    if abs(den) < 1e-9:
        continue
    l1 = ((by - qy) * (gx - qx) + (qx - bx) * (gy - qy)) / den
    l2 = ((qy - ay) * (gx - qx) + (ax - qx) * (gy - qy)) / den
    l3 = 1 - l1 - l2
    ins = (l1 >= -0.02) & (l2 >= -0.02) & (l3 >= -0.02)
    if not ins.any():
        continue
    wx = l1 * P[0, 0] + l2 * P[1, 0] + l3 * P[2, 0]
    wz = l1 * P[0, 2] + l2 * P[1, 2] + l3 * P[2, 2]
    ru, rv = frame(wx, wz)
    px = np.clip((ru * R).astype(int), 0, R - 1)
    py = np.clip((rv * R).astype(int), 0, R - 1)
    smp = warp[py, px]
    wt = smp[..., 3] * facing * ins
    if not (wt > 0).any():
        continue
    rows, cols = np.arange(y0, y1 + 1)[:, None], np.arange(x0, x1 + 1)[None, :]
    sel = wt > acc_w[rows, cols]
    acc_new[rows, cols] = np.where(sel[..., None], smp[..., :3], acc_new[rows, cols])
    acc_w[rows, cols] = np.where(sel, wt, acc_w[rows, cols])
    painted += 1

core = acc_w > 0.5
if core.sum() < 50:
    sys.exit("the face covers almost none of the texture; nothing painted")
# the concept's lighting and skin tone differ a little from the bake: match the averages
shift = base[..., :3][core].mean(0) - acc_new[core].mean(0)
new = np.clip(acc_new + shift, 0, 1)
wgt = (acc_w * max(0.0, min(a.strength, 1.0)))[..., None]
out = base.copy()
out[..., :3] = base[..., :3] * (1 - wgt) + new * wgt
tex.pixels.foreach_set(out.ravel())
tex.update()
log(f"painted {painted:,} triangles, {int((acc_w > 0.05).sum()):,} texels "
    f"(colour shift {', '.join(f'{v:+.2f}' for v in shift)})")
export()
log(f"saved {os.path.basename(blend)}, re-exported .glb and .fbx")
print(f"FACE_DONE texels={int((acc_w > 0.05).sum())}")
