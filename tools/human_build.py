"""Build a character from MakeHuman's template body (the MPFB add-on) to match a spec.

The template path: instead of guessing a whole character's shape from one picture (TRELLIS), a
proper human body is shaped to match it. The body has real anatomy, a clean mesh made to bend,
separate eyes, teeth, tongue, eyelashes and eyebrows, hair and clothes as their own meshes, a
Mixamo-named skeleton and the 52 ARKit face shapes plus lip-sync visemes.

  ~/apps/blender/blender -b --factory-startup --python-exit-code 1 \
      --python ~/3d/tools/human_build.py -- OUTDIR --spec SPEC.json [--name NAME] [--no-fit]

SPEC.json comes from human_spec.py (it can be edited by hand). Steps:
  1. body: sex, age, build, height and ancestry sliders; skin, eyes, brows, lashes, teeth,
     tongue, hair and clothes from MakeHuman's CC0 assets.
  2. face: the concept's face landmarks (MediaPipe) are matched by solving for ~100 of
     MakeHuman's face sliders (head shape, eyes, nose, mouth, chin, cheeks, brows).
  3. colours: the skin, hair, brows and irises are recoloured towards the spec's colours.
  4. face shapes: the ARKit set and the Oculus visemes, carried onto the eyes, teeth, tongue,
     lashes and brows so they move with the face.
  5. T-pose rest (what VRM players expect), helper geometry removed, plain glTF materials.
Writes OUTDIR/NAME.blend, NAME.glb, NAME.fbx, preview.png and NAME-human.json (what was built).
Prints HUMAN_DONE at the end.
"""
import argparse, json, math, os, subprocess, sys, time
import bpy
import bmesh
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
ap = argparse.ArgumentParser()
ap.add_argument("outdir")
ap.add_argument("--spec", required=True)
ap.add_argument("--name")
ap.add_argument("--no-fit", action="store_true", help="don't fit the face to the concept")
a = ap.parse_args(argv)
OUT = os.path.abspath(a.outdir)
NAME = a.name or os.path.basename(OUT.rstrip("/"))
SPEC = json.load(open(a.spec))
TOOLS = os.path.dirname(os.path.abspath(__file__))
VENV_PY = os.path.join(os.path.dirname(TOOLS), "venv", "bin", "python")
os.makedirs(OUT, exist_ok=True)
T0 = time.time()


def log(msg):
    print(f"[human {time.time() - T0:5.1f}s] {msg}", flush=True)


try:
    import addon_utils
    addon_utils.enable("bl_ext.user_default.mpfb", default_set=True)
    from bl_ext.user_default.mpfb.services.humanservice import HumanService
    from bl_ext.user_default.mpfb.services.targetservice import TargetService
    from bl_ext.user_default.mpfb.services.faceservice import FaceService
    from bl_ext.user_default.mpfb.services.objectservice import ObjectService
    from bl_ext.user_default.mpfb.services.locationservice import LocationService
except ImportError as e:
    sys.exit(f"the MPFB add-on isn't installed in this Blender ({e}); run setup.sh")

MPFB_DATA = LocationService.get_user_data()


def asset(kind, name, ext=".mhclo"):
    return f"{name}/{name}{ext}" if name else ""


def hexrgb(h, default=(0.5, 0.5, 0.5)):
    try:
        h = str(h).lstrip("#")
        return np.array([int(h[i:i + 2], 16) / 255 for i in (0, 2, 4)])
    except (ValueError, TypeError):
        return np.array(default)


def select_only(*objs, active=None):
    bpy.ops.object.mode_set(mode="OBJECT") if bpy.context.object and bpy.context.object.mode != "OBJECT" else None
    for o in bpy.context.view_layer.objects:
        o.select_set(False)
    for o in objs:
        o.select_set(True)
    bpy.context.view_layer.objects.active = active or (objs[0] if objs else None)


# ------------------------------------------------------------------ 1. body
for o in list(bpy.data.objects):
    bpy.data.objects.remove(o, do_unlink=True)
info = HumanService._create_default_human_info_dict()
info["name"] = NAME
info["phenotype"].update({k: v for k, v in SPEC["phenotype"].items() if k != "race"})
info["phenotype"]["race"] = SPEC["phenotype"]["race"]
info.update(
    rig="mixamo",
    eyes="high-poly/high-poly.mhclo",
    eyebrows=asset("eyebrows", SPEC.get("eyebrows")),
    eyelashes=asset("eyelashes", SPEC.get("eyelashes")),
    teeth="teeth_base/teeth_base.mhclo",
    tongue="tongue01/tongue01.mhclo",
    hair=asset("hair", SPEC.get("hair")),
    clothes=[asset("clothes", c) for c in SPEC.get("clothes", [])],
    skin_mhmat=asset("skins", SPEC.get("skin"), ".mhmat"),
    skin_material_type="MAKESKIN",
    eyes_material_type="MAKESKIN",
)
settings = HumanService.get_default_deserialization_settings()
settings["subdiv_levels"] = 0
body = HumanService.deserialize_from_dict(info, settings)
rig = ObjectService.find_object_of_type_amongst_nearest_relatives(body, "Skeleton")
parts = [o for o in bpy.data.objects if o.type == "MESH" and o is not body]
log(f"body: {SPEC['read'].get('sex')}, {SPEC['read'].get('age_years')}, {SPEC['read'].get('build')}; "
    f"{len(parts)} parts: {', '.join(o.name.split('.', 1)[-1] for o in parts)}")


def part(kind):
    for o in parts:
        if ObjectService.get_object_type(o) == kind:
            return o
    return None


eyes_obj = part("Eyes")
if eyes_obj and SPEC.get("eyes"):   # the eye texture nearest the concept's iris colour
    from bl_ext.user_default.mpfb.services.materialservice import MaterialService
    mhmat = os.path.join(MPFB_DATA, "eyes", "materials", SPEC["eyes"] + ".mhmat")
    if os.path.exists(mhmat):
        for slot in eyes_obj.material_slots:
            for n in slot.material.node_tree.nodes:
                if n.type == "TEX_IMAGE" and n.image:
                    img = os.path.join(MPFB_DATA, "eyes", "materials", SPEC["eyes"] + "_eye.png")
                    if os.path.exists(img):
                        n.image = bpy.data.images.load(img, check_existing=True)


# ------------------------------------------------------------------ helpers: renders, landmarks
scene = bpy.context.scene
scene.render.engine = "BLENDER_EEVEE"
scene.view_settings.view_transform = "Standard"
world = bpy.data.worlds.new("hb-world")
world.use_nodes = True
world.node_tree.nodes["Background"].inputs[0].default_value = (0.6, 0.6, 0.62, 1)
world.node_tree.nodes["Background"].inputs[1].default_value = 1.0
scene.world = world
cam = bpy.data.objects.new("hb-cam", bpy.data.cameras.new("hb-cam"))
cam.data.type = "ORTHO"
cam.rotation_euler = (math.radians(90), 0, 0)
scene.collection.objects.link(cam)
scene.camera = cam
lights = []
for rot, energy in (((55, 0, 25), 3.0), ((70, 0, -40), 1.6), ((60, 0, 200), 1.5)):
    sun = bpy.data.objects.new("hb-sun", bpy.data.lights.new("hb-sun", "SUN"))
    sun.data.energy = energy
    sun.rotation_euler = [math.radians(v) for v in rot]
    scene.collection.objects.link(sun)
    lights.append(sun)


def body_only_vertices():
    """Indices of the real skin vertices (MakeHuman's mesh also holds hidden helper geometry)."""
    g = body.vertex_groups.get("body")
    if not g:
        return np.arange(len(body.data.vertices))
    gi = g.index
    return np.array([v.index for v in body.data.vertices if any(x.group == gi for x in v.groups)])


def head_box():
    """(centre x, centre z, size) framing the face: from the top of the neck (the rig's Head
    bone) to the top of the skull."""
    V = world_verts(body)[body_only_vertices()]
    hb = rig.pose.bones.get("mixamorig:Head") or rig.pose.bones.get("Head")
    neck = (rig.matrix_world @ hb.head).z if hb else V[:, 2].max() - 0.22
    top = V[:, 2].max()
    return 0.0, (neck + top) / 2 + 0.01, (top - neck) * 1.3


def world_verts(o):
    """World positions of every vertex of o (shape keys applied; mask modifiers ignored, so
    the indices are the mesh's own)."""
    masks = [m for m in o.modifiers if m.type == "MASK" and m.show_viewport]
    for m in masks:
        m.show_viewport = False
    deps = bpy.context.evaluated_depsgraph_get()
    ev = o.evaluated_get(deps)
    me = ev.to_mesh()
    n = len(me.vertices)
    co = np.zeros(n * 3)
    me.vertices.foreach_get("co", co)
    ev.to_mesh_clear()
    for m in masks:
        m.show_viewport = True
    co = co.reshape(-1, 3)
    M = np.array(o.matrix_world)
    return co @ M[:3, :3].T + M[:3, 3]


def render(path, cx, cz, size, res=768, only=None):
    cam.data.ortho_scale = size
    cam.location = (cx, -5, cz)
    scene.render.resolution_x = scene.render.resolution_y = res
    hidden = []
    if only is not None:
        for o in bpy.data.objects:
            if o.type == "MESH" and o not in only and not o.hide_render:
                o.hide_render = True
                hidden.append(o)
    scene.render.filepath = path
    bpy.ops.render.render(write_still=True)
    for o in hidden:
        o.hide_render = False


def landmarks(*paths):
    r = subprocess.run([VENV_PY, os.path.join(TOOLS, "face_warp.py"), "--landmarks", *paths],
                       capture_output=True, text=True, timeout=600)
    try:
        return json.loads(r.stdout.strip().splitlines()[-1])
    except (ValueError, IndexError):
        log(f"landmarks failed: {r.stderr[-500:]}")
        return {p: None for p in paths}


# ------------------------------------------------------------------ colour helpers
def pixels(img):
    a_ = np.zeros(img.size[0] * img.size[1] * 4, np.float32)
    img.pixels.foreach_get(a_)
    return a_.reshape(img.size[1], img.size[0], 4)


def new_image(name, px):
    img = bpy.data.images.new(name, px.shape[1], px.shape[0], alpha=True)
    img.pixels.foreach_set(np.ascontiguousarray(px, np.float32).ravel())
    img.pack()
    return img


def lin(c):
    c = np.asarray(c, float)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def srgb(c):
    c = np.clip(c, 0, 1)
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * c ** (1 / 2.4) - 0.055)


def recolour(img, target, mode, amount=1.0):
    """A copy of img moved towards the sRGB colour target (Blender keeps 8-bit images' pixels
    in sRGB). 'tint' keeps the texture's light and dark detail but takes the target's colour
    (hair, brows); 'shift' scales the channels in linear light so the typical colour moves
    towards the target by `amount` (0-1; skin, where the concept's lighting is in its colour)."""
    px = pixels(img)
    rgb, alpha = px[..., :3], px[..., 3]
    m = alpha > 0.5
    if m.sum() < 100:
        return img
    target = np.asarray(target, float)
    if mode == "tint":
        lum = rgb @ np.array([0.2126, 0.7152, 0.0722])
        detail = lum / max(float(np.median(lum[m])), 1e-4)
        # a soft curve: strands keep their light and dark without clipping to flat colour
        new = np.clip(target[None, None, :] * (detail ** 0.7)[..., None], 0, 1)
        new = 0.85 * new + 0.15 * rgb   # a little of the original's colour variation
    else:
        ratio = (lin(target) / np.maximum(lin(np.median(rgb[m], 0)), 1e-4)) ** amount
        new = srgb(lin(rgb) * ratio)
    return new_image(img.name + "-recoloured", np.concatenate([new, alpha[..., None]], -1))


def iris_recolour(img, target):
    """Recolour the iris disc of a MakeHuman eye texture (its saturated, darker part)."""
    px = pixels(img)
    rgb = px[..., :3]
    mx, mn = rgb.max(-1), rgb.min(-1)
    sat = (mx - mn) / np.maximum(mx, 1e-4)
    lum = rgb @ np.array([0.2126, 0.7152, 0.0722])
    iris = np.clip((sat - 0.25) / 0.2, 0, 1) * np.clip((0.75 - lum) / 0.2, 0, 1)
    ref = float(np.median(lum[iris > 0.5])) if (iris > 0.5).sum() > 50 else 0.2
    col = np.clip(np.asarray(target)[None, None, :] * (lum / max(ref, 1e-4))[..., None], 0, 1)
    new = rgb * (1 - iris[..., None]) + col * iris[..., None]
    return new_image(img.name + "-iris", np.concatenate([new, px[..., 3:]], -1))


def find_image(mat, prefer=("diffuseTexture",)):
    """The base-colour image of an MPFB material (also inside node groups)."""
    def walk(tree):
        for n in tree.nodes:
            if n.type == "TEX_IMAGE" and n.image and (n.name in prefer or n.label in prefer):
                yield n.image
            if n.type == "GROUP" and n.node_tree:
                yield from walk(n.node_tree)
        for n in tree.nodes:
            if n.type == "TEX_IMAGE" and n.image and "normal" not in n.name.lower() \
                    and "bump" not in n.name.lower() and "ao" not in n.name.lower():
                yield n.image
    return next(walk(mat.node_tree), None)


def find_normal(mat):
    for n in mat.node_tree.nodes:
        if n.type == "TEX_IMAGE" and n.image and "normal" in n.name.lower():
            return n.image
    return None


# ------------------------------------------------------------------ 2. face fit
# Each MakeHuman face slider is a linear vertex offset, so the face landmarks of the model move
# linearly with the sliders: solve for the sliders that move them onto the concept's (aligned)
# landmarks, front view only (x and height). Pairs of incr/decr targets are one signed slider;
# left/right pairs move together (a symmetric face, which also ignores a slightly turned head).
FIT_GROUPS = ("head", "forehead", "eyebrows", "eyes", "nose", "mouth", "chin", "cheek", "ears", "neck")
SKIP_WORDS = ("measure-", "trans-forward", "trans-backward", "scale-depth", "-depth-", "volume", "hump",
              "greek", "nubian", "push1", "push2", "epicanthus", "compression", "flaring", "septum",
              "cleft", "dimples", "laugh-lines", "philtrum", "double", "lobe", "flap", "wing", "rot-",
              "eyefold", "bag", "-fat-", "head-age", "back-scale", "prominent", "prognathism",
              "nostrils-angle", "ear-shape", "ear-trans", "ear-scale", "neck-",
              # whole-head moves and sideways shifts: the alignment (and the mirror) take these
              "head-trans", "head-angle", "nose-trans-in", "nose-trans-out", "mouth-trans-in",
              "mouth-trans-out")


def candidate_targets():
    """[(name, [(target, sign)...])]: one fit variable per slider (signed) or symmetric pair."""
    tdir = LocationService.get_mpfb_data("targets")
    names = []
    for g in FIT_GROUPS:
        d = os.path.join(tdir, g)
        if os.path.isdir(d):
            names += [f[:-len(".target.gz")] for f in os.listdir(d) if f.endswith(".target.gz")]
    names = sorted(n for n in names if not any(w in n for w in SKIP_WORDS))
    have = set(names)
    vars_, used = [], set()
    for n in names:
        if n in used:
            continue
        group = []
        sides = [n]
        if n.startswith("l-") and "r-" + n[2:] in have:
            sides = [n, "r-" + n[2:]]
        elif n.startswith("r-") and "l-" + n[2:] in have:
            continue   # taken with its l- twin
        for s in sides:
            group.append((s, 1.0))
        for suf, opp in (("-incr", "-decr"), ("-up", "-down"), ("-in", "-out"), ("-convex", "-concave")):
            if n.endswith(suf):
                o = n[:-len(suf)] + opp
                if o in have:
                    group += [(s[:-len(suf)] + opp, -1.0) for s in sides]
                    used.update(s[:-len(suf)] + opp for s in sides)
        if n.endswith(("-decr", "-down", "-out", "-concave")):
            base = n.rsplit("-", 1)[0]
            if any(base + "-" + x in have for x in ("incr", "up", "in", "convex")):
                continue   # handled from the positive twin
        used.update(sides)
        vars_.append((n, group))
    return vars_


def fit_face(concept):
    cx, cz, size = head_box()
    rpath = os.path.join(OUT, f".{NAME}-fit.png")
    face_only = [o for o in [body, eyes_obj] if o]
    for m, _, _ in MASKS:
        m.show_viewport = m.show_render = True
    render(rpath, cx, cz, size, only=face_only)
    for m, _, _ in MASKS:
        m.show_viewport = m.show_render = False
    lm = landmarks(concept, rpath)
    if not os.environ.get("HB_DEBUG"):
        os.remove(rpath)
    lc, lr = lm.get(concept), lm.get(rpath)
    if not lc or not lr:
        log("face fit skipped: no face found " + ("in the concept" if not lc else "on the template"))
        return {}
    cimg = bpy.data.images.load(concept, check_existing=True)
    CW, CH = cimg.size
    lc = np.array(lc[:468]) * (CW, CH)
    lr = np.array(lr[:468])
    # render pixel -> world (x, z) on the ortho camera
    wx = cx + (lr[:, 0] - 0.5) * size
    wz = cz - (lr[:, 1] - 0.5) * size
    # landmark -> point on the body mesh (barycentric), by a ray from the camera
    # (the masks are off now, so evaluated vertex indices are the mesh's own)
    cur = world_verts(body)
    skin = np.zeros(len(cur), bool)
    skin[body_only_vertices()] = True
    polys = [list(p.vertices) for p in body.data.polygons if all(skin[i] for i in p.vertices)]
    tree = BVHTree.FromPolygons([Vector(c) for c in cur], polys)
    ok, tri = [], []
    for i in range(468):
        hit = tree.ray_cast(Vector((wx[i], -5, wz[i])), Vector((0, 1, 0)))
        if hit[0] is None:
            continue
        vi = polys[hit[2]]
        P = cur[vi]
        # weights of the hit on its polygon (inverse distance: close enough on small quads)
        d = np.linalg.norm(P - np.array(hit[0][:]), axis=1) + 1e-6
        w = (1 / d) / (1 / d).sum()
        ok.append(i)
        tri.append((vi, w))
    if len(ok) < 300:
        log(f"face fit skipped: only {len(ok)} landmarks hit the mesh")
        return {}
    ok = np.array(ok)

    def lm_pos(co):   # (len(ok), 2): x and z of each landmark for vertex positions co (N,3)
        out = np.zeros((len(ok), 2))
        for j, (vi, w) in enumerate(tri):
            p = (co[vi] * w[:, None]).sum(0)
            out[j] = p[0], p[2]
        return out

    basis = np.array([v.co[:] for v in body.data.vertices])
    M0 = lm_pos(cur)
    # concept landmarks (picture y down) -> aligned to the model by a similarity (Umeyama).
    # The sliders move left and right together, so the fit averages the two sides itself.
    C = np.stack([lc[ok, 0], -lc[ok, 1]], 1)
    mu_c, mu_m = C.mean(0), M0.mean(0)
    Cc, Mc = C - mu_c, M0 - mu_m
    U, S, Vt = np.linalg.svd(Mc.T @ Cc)
    R = U @ Vt
    s = S.sum() / (Cc ** 2).sum()
    Ca = (Cc @ R.T) * s + mu_m
    resid0 = Ca - M0
    # landmark weights: the eyes, brows, nose, lips and jaw line count more than the cheeks
    wts = np.ones(len(ok))
    KEY = {33, 133, 159, 145, 263, 362, 386, 374, 70, 105, 107, 336, 334, 300, 1, 4, 98, 327, 48, 278,
           61, 291, 0, 17, 13, 14, 37, 267, 84, 314, 152, 172, 397, 234, 454, 10, 58, 288, 136, 365}
    OVAL = {10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377,
            148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109}
    for j, i in enumerate(ok):
        if i in KEY:
            wts[j] = 3.0
        elif i in OVAL:   # the face's outline: often under hair, and it shifts with the view
            wts[j] = 0.4
    # the effect of each candidate slider on the landmarks
    vars_ = candidate_targets()
    cols, kept = [], []
    for vname, group in vars_:
        D = np.zeros_like(basis)
        for tname, sign in group:
            path = TargetService.target_full_path(tname)
            if not path:
                continue
            k = TargetService.load_target(body, path, weight=0.0, name="fit-tmp")
            co = np.zeros(len(basis) * 3)
            k.data.foreach_get("co", co)
            D += sign * (co.reshape(-1, 3) - basis) * body.matrix_world.to_scale()[0]
            body.shape_key_remove(k)
        col = lm_pos(cur + D) - M0
        if np.abs(col).max() > 1e-5:
            cols.append(col.ravel())
            kept.append((vname, group))
    A = np.stack(cols, 1) * np.repeat(wts, 2)[:, None]
    b = resid0.ravel() * np.repeat(wts, 2)
    # Ridge least squares with box bounds (clamp and re-solve). Each slider's penalty is
    # relative to its own effect: weak sliders (eye size, lip shape) are as free as strong ones.
    lam = 0.08 * (A ** 2).sum(0)
    lo, hi = -1.0, 1.0
    x = np.zeros(A.shape[1])
    free = np.ones(A.shape[1], bool)
    for _ in range(12):
        Af = A[:, free]
        rhs = b - A[:, ~free] @ x[~free]
        x[free] = np.linalg.solve(Af.T @ Af + np.diag(lam[free]), Af.T @ rhs)
        out = free & ((x < lo) | (x > hi))
        if not out.any():
            break
        x = np.clip(x, lo, hi)
        free &= ~out
    before = np.sqrt((resid0 ** 2).sum(1)).mean()
    after = np.sqrt(((resid0.ravel() - (A / np.repeat(wts, 2)[:, None]) @ x).reshape(-1, 2) ** 2).sum(1)).mean()
    if os.environ.get("HB_DEBUG"):
        np.savez(os.path.join(OUT, "fit-debug.npz"), M0=M0, Ca=Ca, A=A, b=b, x=x, wts=wts, ok=ok,
                 names=np.array([k[0] for k in kept]))
    values = {}
    for (vname, group), v in zip(kept, x):
        if abs(v) < 0.02:
            continue
        for tname, sign in group:
            val = v * sign
            if val > 0:
                values[tname] = round(float(val), 3)
    for tname, val in values.items():
        TargetService.load_target(body, TargetService.target_full_path(tname), weight=val, name=tname)
    log(f"face fitted to the concept: {len(values)} sliders, landmark error "
        f"{before * 1000:.1f} -> {after * 1000:.1f} mm")
    return values


def smoothstep(e0, e1, x):
    t = np.clip((x - e0) / (e1 - e0), 0, 1)
    return t * t * (3 - 2 * t)


def paint_face(concept):
    """Give the front of the face its own texture, painted from the concept (or face portrait).
    MakeHuman's skin texture spends ~180 pixels on the face; this one spends ~900. A front
    render of the fitted head finds the landmarks; face_warp.py warps the concept onto that
    view and composites it over the body's own skin seen from the same camera (an unlit
    render), easing its colour into the skin's towards the edges. The face's polygons then get
    UVs straight from that front view and a "face" material with the result. The rest of the
    skin is shifted to the concept's tone, so the two meet without a seam.
    Returns (skin image, face image) or None."""
    mat = body.material_slots[0].material if body.material_slots else None
    img = find_image(mat) if mat else None
    if img is None:
        log("face paint skipped: no skin texture")
        return None
    cx, cz, size = head_box()
    R = 2048
    rpath, bpath, wpath = (os.path.join(OUT, f".{NAME}-{k}.png") for k in ("paint", "base", "warp"))
    render(rpath, cx, cz, size, res=R, only=[o for o in (body, eyes_obj) if o])
    # the skin unlit: an emission copy of its texture, Standard view (texture values come out as-is)
    flat = bpy.data.materials.new("hb-flat")
    flat.use_nodes = True
    nt = flat.node_tree
    nt.nodes.clear()
    tex = nt.nodes.new("ShaderNodeTexImage")
    tex.image = img
    em = nt.nodes.new("ShaderNodeEmission")
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    nt.links.new(tex.outputs["Color"], em.inputs["Color"])
    nt.links.new(em.outputs[0], out.inputs[0])
    saved = [s_.material for s_ in body.material_slots]
    for s_ in body.material_slots:
        s_.material = flat
    try:
        render(bpath, cx, cz, size, res=R, only=[body])
    finally:
        for s_, m in zip(body.material_slots, saved):
            s_.material = m
        bpy.data.materials.remove(flat)
    r = subprocess.run([VENV_PY, "-I", os.path.join(TOOLS, "face_warp.py"), concept, rpath, wpath,
                        "--strict", "--base", bpath] + (["--glasses"] if SPEC.get("glasses") else []),
                       capture_output=True, text=True, timeout=600)
    try:
        res = json.loads(r.stdout.strip().splitlines()[-1])
    except (ValueError, IndexError):
        res = {"ok": False, "error": r.stderr[-300:]}
    for f in (rpath, bpath):
        os.remove(f)
    if not res.get("ok"):
        log(f"face paint skipped: {res.get('error')}")
        return None
    loaded = bpy.data.images.load(wpath)
    face_px = pixels(loaded)
    bpy.data.images.remove(loaded)
    os.remove(wpath)
    use = face_px[..., 3][::-1].copy()   # rows top-down: where the face texture is meant for
    face_px[..., 3] = 1.0
    face_img = new_image(f"{NAME}-face", face_px)

    # the rest of the skin takes the concept's tone (the same shift face_warp gave its base)
    ratio = np.array(res["skin_ratio"])
    base = pixels(img)
    base[..., :3] = srgb(lin(base[..., :3]) * ratio)
    skin_img = new_image(img.name + "-tone", base)

    # which polygons use the face texture: visible, facing the camera, inside its "use" area
    cur = world_verts(body)
    skin = np.zeros(len(cur), bool)
    skin[body_only_vertices()] = True
    me = body.data
    polys = [p.index for p in me.polygons if all(skin[i] for i in p.vertices)]
    bvh = BVHTree.FromPolygons([Vector(c) for c in cur], [me.polygons[i].vertices[:] for i in polys])
    fu = (cur[:, 0] - cx) / size + 0.5
    fv = 0.5 - (cur[:, 2] - cz) / size
    inside = (fu > 0.01) & (fu < 0.99) & (fv > 0.01) & (fv < 0.99)
    px_u = np.clip((fu * R).astype(int), 0, R - 1)
    px_v = np.clip((fv * R).astype(int), 0, R - 1)
    vsel = inside & (use[px_v, px_u] > 0.5) & skin
    chosen = []
    for k, pi in enumerate(polys):
        p = me.polygons[pi]
        vi = list(p.vertices)
        if not vsel[vi].all():
            continue
        P = cur[vi]
        n = np.cross(P[1] - P[0], P[2] - P[0])
        n /= max(np.linalg.norm(n), 1e-12)
        if -n[1] < 0.3:   # turned away: a front projection would smear across it
            continue
        c = P.mean(0)
        hit = bvh.ray_cast(Vector((c[0], -5, c[2])), Vector((0, 1, 0)))
        if hit[2] is None or polys[hit[2]] != pi:
            continue
        chosen.append(pi)
    if len(chosen) < 200:
        log(f"face paint skipped: only {len(chosen)} face polygons can take the texture")
        return None
    face_mat = mat.copy()
    face_mat.name = f"{NAME}-face"
    face_mat["m3d_face"] = True
    me.materials.append(face_mat)
    mi = len(me.materials) - 1
    uv = me.uv_layers.active.data
    for pi in chosen:
        p = me.polygons[pi]
        p.material_index = mi
        for li, vi in zip(p.loop_indices, p.vertices):
            uv[li].uv = (float(fu[vi]), float(1 - fv[vi]))
    log(f"face painted from the concept: its own {R}px texture on {len(chosen):,} polygons; "
        f"skin tone x{', '.join(f'{v:.2f}' for v in ratio)}")
    return skin_img, face_img


face_values = {}
SKIN_IMG = FACE_IMG = None
# the face is fitted to, and painted from, the face portrait when there is one
concept = SPEC.get("face") if SPEC.get("face") and os.path.exists(SPEC["face"]) else SPEC.get("concept")
if SPEC.get("fit_face", True) and not a.no_fit and concept and os.path.exists(concept):
    MASKS = masks = [(m, m.show_viewport, m.show_render) for m in body.modifiers if m.type == "MASK"]
    for m, _, _ in masks:
        m.show_viewport = m.show_render = False
    for o in parts:   # hair, brows and lashes would hide the landmarks the fit needs
        o.hide_render = True
    try:
        face_values = fit_face(concept)
    finally:
        for m, v, r in masks:
            m.show_viewport, m.show_render = v, r
        for o in parts:
            o.hide_render = False
    HumanService.refit(body)   # the eyes, teeth, brows... follow the new face
if SPEC.get("paint_face", True) and concept and os.path.exists(concept):
    hidden = [o for o in parts if o is not eyes_obj]
    for o in hidden:
        o.hide_render = True
    try:
        painted = paint_face(concept)
    finally:
        for o in hidden:
            o.hide_render = False
    if painted:
        SKIN_IMG, FACE_IMG = painted
        # the painted face has its own brows: a brow mesh on top doubles them
        brows = part("Eyebrows")
        if brows:
            parts.remove(brows)
            bpy.data.objects.remove(brows, do_unlink=True)
            log("eyebrows: painted (the brow mesh is left off)")

# ------------------------------------------------------------------ 3. bake the shape, face shapes
for o in [body] + parts:
    if o.data.shape_keys:
        TargetService.bake_targets(o)
HumanService.refit(body)
FaceService.load_targets(body, load_microsoft_visemes=False, load_meta_visemes=True, load_arkit_faceunits=True)
FaceService.interpolate_targets(body)
nkeys = len(body.data.shape_keys.key_blocks) - 1 if body.data.shape_keys else 0
log(f"face shapes: {nkeys} (ARKit + visemes), carried onto "
    f"{sum(1 for o in parts if o.data.shape_keys and len(o.data.shape_keys.key_blocks) > 1)} parts")

# ------------------------------------------------------------------ 4. bone names, T-pose rest
for b in rig.data.bones:
    if b.name.startswith("mixamorig:"):
        b.name = b.name[len("mixamorig:"):]
for o in [body] + parts:   # MPFB's vertex groups keep the prefix when the bones aren't the parent's
    for g in o.vertex_groups:
        if g.name.startswith("mixamorig:"):
            g.name = g.name[len("mixamorig:"):]
rig.name = f"{NAME}-rig"
body.name = NAME

select_only(rig, active=rig)
bpy.ops.object.mode_set(mode="POSE")
for side, sx in (("Left", 1), ("Right", -1)):
    for bn in (f"{side}Arm", f"{side}ForeArm", f"{side}Hand"):
        pb = rig.pose.bones.get(bn)
        if not pb:
            continue
        bpy.context.view_layer.update()
        head = rig.matrix_world @ pb.head
        tail = rig.matrix_world @ pb.tail
        d = (tail - head).normalized()
        want = Vector((sx, 0, 0))
        q = d.rotation_difference(want)
        M = pb.matrix.copy()
        loc = M.to_translation()
        R = (q.to_matrix().to_4x4() @ M.to_3x3().to_4x4())
        R.translation = loc
        pb.matrix = R
bpy.context.view_layer.update()
bpy.ops.object.mode_set(mode="OBJECT")
# carry every mesh (and each of its shape keys) into the pose, then make the pose the rest pose
deps = bpy.context.evaluated_depsgraph_get()
for o in [body] + parts:
    mods = [(m, m.show_viewport) for m in o.modifiers if m.type != "ARMATURE"]
    for m, _ in mods:
        m.show_viewport = False
    keys = o.data.shape_keys.key_blocks if o.data.shape_keys else []
    vals = [k.value for k in keys]
    for k in keys:
        k.value = 0
    bpy.context.view_layer.update()
    deps = bpy.context.evaluated_depsgraph_get()
    ev = o.evaluated_get(deps)
    me = ev.to_mesh()
    posed = np.zeros(len(me.vertices) * 3)
    me.vertices.foreach_get("co", posed)
    ev.to_mesh_clear()
    rest = np.zeros(len(o.data.vertices) * 3)
    o.data.vertices.foreach_get("co", rest)
    if len(posed) != len(rest):
        log(f"warning: {o.name}: vertex count changed in the pose; left as it was")
        continue
    delta = posed - rest
    o.data.vertices.foreach_set("co", rest + delta)
    for k in keys:
        kc = np.zeros(len(rest))
        k.data.foreach_get("co", kc)
        k.data.foreach_set("co", kc + delta)
    for k, v in zip(keys, vals):
        k.value = v
    for m, v in mods:
        m.show_viewport = v
    o.data.update()
select_only(rig, active=rig)
bpy.ops.object.mode_set(mode="POSE")
bpy.ops.pose.armature_apply(selected=False)
bpy.ops.object.mode_set(mode="OBJECT")
log("T-pose rest")

# ------------------------------------------------------------------ 5. plain materials
def plain_material(mat, base, normal=None, rough=0.6, alpha=None, spec=0.4):
    """Replace a material with Principled BSDF + textures: what glTF (and VRM) carry.
    alpha: None (opaque), "clip" (cut-out at 0.5: hair cards, which sort badly when blended)
    or "blend" (thin see-through strips: brows, lashes)."""
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    nt.links.new(bsdf.outputs[0], out.inputs[0])
    bsdf.inputs["Roughness"].default_value = rough
    if "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = spec
    if base is not None:
        tex = nt.nodes.new("ShaderNodeTexImage")
        tex.image = base
        nt.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
        if alpha == "clip":   # Math Round = glTF alphaMode MASK, cutoff 0.5
            rnd = nt.nodes.new("ShaderNodeMath")
            rnd.operation = "ROUND"
            nt.links.new(tex.outputs["Alpha"], rnd.inputs[0])
            nt.links.new(rnd.outputs[0], bsdf.inputs["Alpha"])
        elif alpha:
            nt.links.new(tex.outputs["Alpha"], bsdf.inputs["Alpha"])
    if normal is not None:
        normal.colorspace_settings.name = "Non-Color"
        nt_ = nt.nodes.new("ShaderNodeTexImage")
        nt_.image = normal
        nm = nt.nodes.new("ShaderNodeNormalMap")
        nt.links.new(nt_.outputs["Color"], nm.inputs["Color"])
        nt.links.new(nm.outputs["Normal"], bsdf.inputs["Normal"])
    if alpha:
        if hasattr(mat, "surface_render_method"):
            mat.surface_render_method = "BLENDED" if alpha == "blend" else "DITHERED"
        mat.use_backface_culling = False
    else:
        if hasattr(mat, "surface_render_method"):
            mat.surface_render_method = "DITHERED"
        mat.use_backface_culling = True
    return mat


hair_rgb = hexrgb(SPEC.get("hair_color"), (0.25, 0.17, 0.11))
for o in [body] + parts:
    kind = "Basemesh" if o is body else ObjectService.get_object_type(o)
    for slot in o.material_slots:
        mat = slot.material
        if not mat or not mat.node_tree:
            continue
        base, normal = find_image(mat), find_normal(mat)
        if kind == "Basemesh":
            if mat.get("m3d_face") and FACE_IMG is not None:
                base = FACE_IMG
            elif SKIN_IMG is not None:
                base = SKIN_IMG
            elif base is not None and SPEC.get("skin_color"):
                base = recolour(base, hexrgb(SPEC["skin_color"]), "shift", amount=0.45)
            plain_material(mat, base, None, rough=0.55, spec=0.35)
        elif kind == "Eyes":
            if base is not None and SPEC.get("eyes_color"):
                base = iris_recolour(base, hexrgb(SPEC["eyes_color"]))
            plain_material(mat, base, None, rough=0.12, spec=0.6)
        elif kind in ("Hair", "Eyebrows", "Eyelashes"):
            if base is not None and kind != "Eyelashes":
                base = recolour(base, hair_rgb * (0.8 if kind == "Eyebrows" else 1.0), "tint")
            plain_material(mat, base, normal, rough=0.65 if kind == "Hair" else 0.8,
                           alpha="clip" if kind == "Hair" else "blend", spec=0.3)
        elif kind in ("Teeth", "Tongue"):
            plain_material(mat, base, None, rough=0.35, spec=0.5)
        else:
            plain_material(mat, base, normal, rough=0.75, alpha=False, spec=0.3)
for img in bpy.data.images:
    if img.source == "FILE" and not img.packed_file and img.users:
        try:
            img.pack()
        except RuntimeError:
            pass
log("materials: plain Principled, colours from the spec")

# the eyes' clear cornea shell maps to a transparent part of the texture: remove those faces
if eyes_obj and eyes_obj.material_slots and eyes_obj.data.uv_layers:
    img = find_image(eyes_obj.material_slots[0].material)
    if img is not None:
        px = pixels(img)
        uv = eyes_obj.data.uv_layers.active.data
        drop = []
        for p in eyes_obj.data.polygons:
            u = sum(uv[i].uv[0] for i in p.loop_indices) / p.loop_total
            v = sum(uv[i].uv[1] for i in p.loop_indices) / p.loop_total
            x = min(px.shape[1] - 1, max(0, int(u * px.shape[1])))
            y = min(px.shape[0] - 1, max(0, int(v * px.shape[0])))
            if px[y, x, 3] < 0.5:
                drop.append(p.index)
        if drop and len(drop) < len(eyes_obj.data.polygons):
            bm = bmesh.new()
            bm.from_mesh(eyes_obj.data)
            bm.faces.ensure_lookup_table()
            bmesh.ops.delete(bm, geom=[bm.faces[i] for i in drop], context="FACES")
            bm.to_mesh(eyes_obj.data)
            bm.free()
            log(f"eyes: removed the {len(drop)}-face cornea shell")

# ------------------------------------------------------------------ 6. remove what the masks hide
for o in [body] + parts:
    masks = [m for m in o.modifiers if m.type == "MASK" and m.vertex_group]
    if not masks:
        continue
    keep = np.ones(len(o.data.vertices), bool)
    for m in masks:
        g = o.vertex_groups.get(m.vertex_group)
        inside = np.zeros(len(o.data.vertices), bool)
        if g:
            gi = g.index
            for v in o.data.vertices:
                for x in v.groups:
                    if x.group == gi and x.weight > (m.threshold if hasattr(m, "threshold") else 0):
                        inside[v.index] = True
        keep &= ~inside if m.invert_vertex_group else inside
    bm = bmesh.new()
    bm.from_mesh(o.data)
    bm.verts.ensure_lookup_table()
    bmesh.ops.delete(bm, geom=[bm.verts[i] for i in np.where(~keep)[0]], context="VERTS")
    bm.to_mesh(o.data)
    bm.free()
    for m in masks:
        o.modifiers.remove(m)
    log(f"{o.name}: removed {int((~keep).sum()):,} hidden vertices")

# drop the helper vertex groups MakeHuman keeps (they bloat the export)
for o in [body] + parts:
    for g in list(o.vertex_groups):
        if g.name not in rig.data.bones:
            o.vertex_groups.remove(g)
    for m in o.modifiers:
        if m.type == "ARMATURE":
            m.object = rig
    if o.parent is not rig:
        o.parent = rig
        o.matrix_parent_inverse = rig.matrix_world.inverted()
for o in list(bpy.data.objects):
    if o.name.startswith("hb-"):
        bpy.data.objects.remove(o, do_unlink=True)

# ------------------------------------------------------------------ 7. save and export
meshes = [body] + parts
tris = sum(sum(len(p.vertices) - 2 for p in o.data.polygons) for o in meshes)
blend = os.path.join(OUT, f"{NAME}.blend")
bpy.ops.wm.save_as_mainfile(filepath=blend, compress=True)
if os.path.exists(blend + "1"):   # Blender's backup of the previous build
    os.remove(blend + "1")
select_only(*meshes, rig, active=rig)
bpy.ops.export_scene.gltf(filepath=os.path.join(OUT, f"{NAME}.glb"), export_format="GLB",
                          use_selection=True, export_animations=False, export_morph=True,
                          export_morph_normal=False, export_skins=True, export_yup=True,
                          export_image_format="JPEG", export_jpeg_quality=92)   # (PNG where alpha is needed)
try:
    bpy.ops.export_scene.fbx(filepath=os.path.join(OUT, f"{NAME}.fbx"), use_selection=True,
                             add_leaf_bones=False, path_mode="COPY", embed_textures=True,
                             bake_anim=False, use_armature_deform_only=True)
except Exception as e:   # FBX is a convenience; the .glb and .blend are what the pipeline uses
    log(f"FBX export failed: {e}")
json.dump({"spec": SPEC, "face_sliders": face_values, "triangles": tris,
           "parts": [o.name for o in parts], "shape_keys": nkeys},
          open(os.path.join(OUT, f"{NAME}-human.json"), "w"), indent=1)
log(f"wrote {NAME}.blend/.glb/.fbx: {tris:,} triangles in {len(meshes)} meshes")
print("HUMAN_DONE", flush=True)
