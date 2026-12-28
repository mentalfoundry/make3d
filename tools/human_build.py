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
from mathutils import Matrix, Vector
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
sys.path.insert(0, TOOLS)
import human_hair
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
# loose hair of chin length or more is grown (human_hair.py); other cuts, and fringes, are MakeHuman's
HAIR_READ = (SPEC.get("read") or {}).get("hair") or {}
GROW_HAIR = bool(SPEC.get("hair") in ("long01", "bob01") and not SPEC.get("hair_from_outfit")
                 and SPEC.get("hair_grown", True) and not HAIR_READ.get("fringe")
                 and HAIR_READ.get("length") in ("chin", "shoulder", "long")
                 and HAIR_READ.get("style") in ("straight", "wavy", "curly"))
info.update(
    rig="mixamo",
    eyes="high-poly/high-poly.mhclo",
    eyebrows=asset("eyebrows", SPEC.get("eyebrows")),
    eyelashes=asset("eyelashes", SPEC.get("eyelashes")),
    teeth="teeth_base/teeth_base.mhclo",
    tongue="tongue01/tongue01.mhclo",
    hair="" if SPEC.get("hair_from_outfit") or GROW_HAIR else asset("hair", SPEC.get("hair")),   # (or TRELLIS's: fit_outfit)
    clothes=[asset("clothes", c) for c in SPEC.get("clothes", [])],
    skin_mhmat=asset("skins", SPEC.get("skin"), ".mhmat"),
    skin_material_type="MAKESKIN",
    eyes_material_type="MAKESKIN",
    targets=SPEC.get("targets") or [],   # species and ears (human_spec.SPECIES), before the rig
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
    """Recolour the two iris discs of a MakeHuman eye texture (every one has them in the same place),
    keeping their light and dark detail."""
    px = pixels(img)                                      # (bottom row first)
    rgb = px[..., :3]
    h, w = rgb.shape[:2]
    lum = rgb @ np.array([0.2126, 0.7152, 0.0722])
    yy, xx = np.mgrid[:h, :w]
    new = rgb.copy()
    for u, v in ((0.707, 0.705), (0.293, 0.299)):
        d = np.hypot(xx / w - u, yy / h - v) / 0.113
        disc = (d > 0.35) & (d < 0.85)
        ref = max(float(np.median(lum[disc])), 1e-3)
        col = np.clip(np.asarray(target)[None, None, :] * ((lum / ref) ** 0.8)[..., None], 0, 1)
        m = np.clip((1.04 - d) / 0.08, 0, 1)[..., None]
        new = new * (1 - m) + col * m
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


FRONT_FIT = {}      # what fit_face learned, for fit_profile: landmark -> point on the mesh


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
    FRONT_FIT.update(ok=ok, tri=tri, basis=basis)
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


def fit_profile(side):
    """Give the face the outline of the side picture (face_profile.py), keeping its front view."""
    import face_profile
    jpath = os.path.join(OUT, f".{NAME}-side.json")
    r = subprocess.run([VENV_PY, os.path.join(TOOLS, "face_profile.py"), side, jpath]
                       + (["--debug", os.path.join(OUT, "side-debug.png")] if os.environ.get("HB_DEBUG") else []),
                       capture_output=True, text=True, timeout=600)
    try:
        pic = json.load(open(jpath))
        os.remove(jpath)
    except (OSError, ValueError):
        pic = {"ok": False, "error": r.stderr[-300:]}
    if not pic.get("ok") or not FRONT_FIT:
        log(f"side fit skipped: {pic.get('error') or 'no front fit to go with it'}")
        return None
    cur = world_verts(body)
    skin = np.zeros(len(cur), bool)
    skin[body_only_vertices()] = True
    cx, cz, size = head_box()
    near = skin & (cur[:, 2] > cz - size * 0.62)
    polys = [list(p.vertices) for p in body.data.polygons if all(near[i] for i in p.vertices)]
    data = dict(V=cur, polys=polys, front=(FRONT_FIT["ok"], FRONT_FIT["tri"]), pic=pic)
    if os.environ.get("HB_DEBUG"):
        import pickle
        pickle.dump(data, open(os.path.join(OUT, "side-debug.pkl"), "wb"))
    res = face_profile.solve(**data)
    move = res["move"]       # (every vertex: the eyes, teeth and lashes are placed by helpers near the skin)
    key = body.shape_key_add(name="side-profile", from_mix=False)
    co = np.zeros(len(cur) * 3)
    key.data.foreach_get("co", co)
    back = np.linalg.inv(np.array(body.matrix_world)[:3, :3])
    key.data.foreach_set("co", co + (move @ back.T).ravel())
    key.value = 1.0
    log(res["text"])
    return res


OUTLINE = [152, 377, 400, 378, 379, 365, 397, 288, 361, 323, 454]     # chin to ear, one side ...
OUTLINE_R = [152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234]     # ... and the other


def jaw_edge(degs, mid, reach):
    """Where the model's jaw ends as seen from the front: along rays from the mouth (degrees from
    straight down, both sides alike), the first place the surface turns out of sight. mid: the
    mouth's (x, z); reach: how far to look, per ray. Metres from mid, nan where there's no edge."""
    cur = world_verts(body)
    skin = np.zeros(len(cur), bool)
    skin[body_only_vertices()] = True
    near = skin & (np.abs(cur[:, 2] - mid[1]) < 0.16)
    bvh = BVHTree.FromPolygons([Vector(c) for c in cur], [list(p.vertices) for p in body.data.polygons if all(near[i] for i in p.vertices)])
    out = []
    for a_, far in zip(np.radians(degs), reach):
        found = []
        for s_ in (-1, 1):
            rs = np.arange(0.6 * far, 1.35 * far, 0.0007)
            y = np.full(len(rs), np.nan)
            for k, r in enumerate(rs):
                hit = bvh.ray_cast(Vector((mid[0] + s_ * r * np.sin(a_), -5, mid[1] - r * np.cos(a_))), Vector((0, 1, 0)))
                if hit[0] is not None:
                    y[k] = hit[0].y
            y = np.where(np.isnan(y), 9.0, y)
            steep = (y[3:] - y[:-3]) / 0.0021 > 5               # (all but edge on, or a step back to the neck)
            if steep.any():
                found.append(rs[steep.argmax()])
        out.append(np.mean(found) if found else np.nan)
    return np.array(out)


def fit_jaw(concept, rounds=2):
    """Bring the jaw to the picture's outline as seen from the front. The landmark fit only matches the
    oval the finder draws, and the model's flesh can stand well outside of that."""
    lc = landmarks(concept).get(concept)
    if not lc or not FRONT_FIT:
        return
    img = bpy.data.images.load(concept, check_existing=True)
    C = np.array(lc[:468]) * img.size[:] * (1, -1)
    ok, tri = list(FRONT_FIT["ok"]), FRONT_FIT["tri"]
    hold = [i for i in (1, 2, 4, 5, 195, 197, 168, 6, 33, 133, 362, 263, 61, 291, 0, 17) if i in ok]
    cur = world_verts(body)
    M = np.array([(cur[tri[ok.index(i)][0]] * tri[ok.index(i)][1][:, None]).sum(0) for i in hold])[:, [0, 2]]
    a0, b0 = C[hold].mean(0), M.mean(0)
    U, D_, Vt = np.linalg.svd((M - b0).T @ (C[hold] - a0))
    s = D_.sum() / ((C[hold] - a0) ** 2).sum()
    T = (C - a0) @ (U @ Vt).T * s + b0
    mid = np.array([0.0, T[[61, 291], 1].mean()])
    pts = (np.abs(T[OUTLINE] - (T[[61, 291], 0].mean(), 0)) + np.abs(T[OUTLINE_R] - (T[[61, 291], 0].mean(), 0))) / 2     # both sides alike
    pts[:, 1] = (T[OUTLINE, 1] + T[OUTLINE_R, 1]) / 2 - mid[1]
    ang = np.degrees(np.arctan2(pts[:, 0], -pts[:, 1]))
    degs = np.arange(0, 100, 4.0)
    goal = np.interp(degs, ang, np.hypot(*pts.T))
    key = body.shape_key_add(name="jaw-line", from_mix=False)
    key.value = 1.0
    back = np.linalg.inv(np.array(body.matrix_world)[:3, :3])
    soft = np.zeros(len(cur), bool)
    soft[body_only_vertices()] = True
    off = []
    for k in range(rounds + 1):
        have = jaw_edge(degs, mid, goal)
        if k == 0 and SIDE_FIT:      # how long the chin is, the side picture tells as well: halfway between the two
            low = 0.5 * (1 - smoothstep(16, 40, degs))
            goal = np.where(np.isnan(have), goal, goal + (have - goal) * low)
        d = goal - have
        off.append(np.nanmean(np.abs(d)))
        if os.environ.get("HB_DEBUG"):
            print("JAW", [(int(a_), round(g * 1000, 1), round(h * 1000, 1)) for a_, g, h in zip(degs, goal, have)])
        if k == rounds:
            break
        seen = ~np.isnan(d)
        d = np.interp(degs, degs[seen], np.clip(d[seen], -0.012, 0.0015))
        d = np.convolve(np.pad(d, 2, "edge"), np.array([1, 2, 3, 2, 1]) / 9, "valid")
        edge = np.interp(degs, degs[seen], have[seen])
        cur = world_verts(body)
        x, z = cur[:, 0] - mid[0], cur[:, 2] - mid[1]
        r = np.hypot(x, z)
        a_ = np.degrees(np.arctan2(np.abs(x), -z))
        e = np.interp(a_, degs, edge)
        # nothing at the mouth, all of it at the edge, and less and less behind it, down the neck
        w = smoothstep(0.45, 1.0, r / np.maximum(e, 1e-6)) * (1 - smoothstep(1.15, 1.9, r / np.maximum(e, 1e-6)))
        w *= 1 - smoothstep(72, 98, a_)                       # (up to the ear)
        deep = cur[:, 1] - cur[soft & (np.abs(cur[:, 2] - mid[1]) < 0.03), 1].min()
        w *= 1 - smoothstep(0.10, 0.15, deep)                 # (not the back of the neck)
        move = np.zeros_like(cur)
        g = np.interp(a_, degs, d) * w
        move[:, 0], move[:, 2] = g * x / np.maximum(r, 1e-6), g * z / np.maximum(r, 1e-6)
        co = np.zeros(len(cur) * 3)
        key.data.foreach_get("co", co)
        key.data.foreach_set("co", co + (move @ back.T).ravel())
    log(f"jaw: its edge from the front {off[0] * 1000:.1f} -> {off[-1] * 1000:.1f} mm off the picture's")


LIDS = {"R": ([33, 7, 163, 144, 145, 153, 154, 155, 133], [246, 161, 160, 159, 158, 157, 173]),     # lower, upper
        "L": ([263, 249, 390, 373, 374, 380, 381, 382, 362], [466, 388, 387, 386, 385, 384, 398])}
IRIS = 0.47        # the iris in MakeHuman's eye texture, across, as part of the eyeball's width
EYE_FIT = {}       # what fit_eyes learned, for the blink: side -> height of the open eye (x, upper z, lower z)


def fit_eyes(concept, rounds=3):
    """Shape the eyes like the picture's: the lids' outline moved onto its landmarks, the eyeball
    sized and placed by its iris. MakeHuman's sliders only get near (open too wide, irises too
    large). Both eyes get the average of the two. The model is drawn, measured and moved a few times."""
    rpath = os.path.join(OUT, f".{NAME}-eyes.png")
    cx, cz, size = head_box()
    lc = landmarks(concept).get(concept)
    if not lc or len(lc) < 478:
        log("eye shape skipped: no face found in the picture")
        return
    img = bpy.data.images.load(concept, check_existing=True)
    C = np.array(lc) * img.size[:] * (1, -1)
    groups = {g.name: g.index for g in body.vertex_groups}
    member = {}
    for v in body.data.vertices:
        for g in v.groups:
            if g.weight > 0.5:
                member.setdefault(g.group, []).append(v.index)
    of = lambda n: np.array(member.get(groups.get(n, -1), []), int)
    balls = {"R": of("helper-r-eye"), "L": of("helper-l-eye")}
    lashes = np.concatenate([of(f"helper-{s}-eyelashes-{k}") for s in "lr" for k in (1, 2)]).astype(int)
    if any(len(b) < 8 for b in balls.values()):
        log("eye shape skipped: the body has no eye helpers")
        return
    soft = np.zeros(len(body.data.vertices), bool)
    soft[body_only_vertices()] = True
    soft[lashes] = True
    lids = LIDS["R"][0] + LIDS["R"][1] + LIDS["L"][0] + LIDS["L"][1]
    irises = {"R": range(468, 473), "L": range(473, 478)}
    # the rest of the face lines the two up: not the eyes, the brows (the model has none) or the jaw's outline
    brows = {70, 63, 105, 66, 107, 55, 65, 52, 53, 46, 300, 293, 334, 296, 336, 285, 295, 282, 283, 276}
    outline = {10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377, 152, 148, 176, 149,
               150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109}
    hold = [i for i in range(468) if i not in brows and i not in outline]
    masks_ = [m for m in body.modifiers if m.type == "MASK"]
    key = body.shape_key_add(name="eye-shape", from_mix=False)
    key.value = 1.0
    back = np.linalg.inv(np.array(body.matrix_world)[:3, :3])
    says = []

    def look():
        HumanService.refit(body)
        for m in masks_:
            m.show_viewport = m.show_render = True
        render(rpath, cx, cz, size, res=1024, only=[body, eyes_obj])
        for m in masks_:
            m.show_viewport = m.show_render = False
        lr = landmarks(rpath).get(rpath)
        os.remove(rpath)
        return None if not lr else np.stack([cx + (np.array(lr)[:, 0] - 0.5) * size, cz - (np.array(lr)[:, 1] - 0.5) * size], 1)

    def shape(P):      # what's compared: the eye's width, how open it is, the iris (in mm)
        g = lambda a_, b_: np.hypot(*(P[a_] - P[b_])) * 1000
        return [(g(33, 133) + g(263, 362)) / 2, (g(159, 145) + g(386, 374)) / 2, (g(469, 471) + g(474, 476)) / 2]

    twin = dict(zip(LIDS["R"][0] + LIDS["R"][1], LIDS["L"][0] + LIDS["L"][1]))
    twin.update({b: a_ for a_, b in twin.items()})
    for k in range(rounds + 1):
        M = look()
        if M is None:
            log("eye shape: the model's face wasn't found; left as it is")
            break
        a0, b0 = C[hold].mean(0), M[hold].mean(0)
        U, D_, Vt = np.linalg.svd((M[hold] - b0).T @ (C[hold] - a0))
        s = D_.sum() / ((C[hold] - a0) ** 2).sum()
        T = (C - a0) @ (U @ Vt).T * s + b0
        says.append(shape(M))
        if k == 0:
            goal = shape(T)
        for side, (lo, up) in LIDS.items():
            o = {"R": (145, 159), "L": (374, 386)}[side]
            EYE_FIT[side] = (M[o[1], 0], M[o[1], 1], M[o[0], 1])
        if k == rounds:
            fill_sockets({"R": T[[55, 65, 52, 53, 46]], "L": T[[285, 295, 282, 283, 276]]})
            break
        d = np.zeros((468, 2))
        for i in lids:
            d[i] = T[i] - M[i]
        d[lids] = [(d[i] + d[twin[i]] * (-1, 1)) / 2 for i in lids]          # (both sides alike)
        for side in "RL":      # (along the lids the moves run evenly: no creases)
            ring = LIDS[side][0] + LIDS[side][1][::-1]
            for _ in range(2):
                d[ring] = (np.roll(d[ring], 1, 0) + 2 * d[ring] + np.roll(d[ring], -1, 0)) / 4
        d[lids] *= np.minimum(1, 0.004 / np.maximum(np.hypot(*d[lids].T), 1e-9))[:, None]
        cur = world_verts(body)
        width = lambda P, s_: np.hypot(*(P[irises[s_][1]] - P[irises[s_][3]]))
        # (the finder takes any iris for an average one: the model's own is a known part of its ball)
        if os.environ.get("HB_DEBUG"):
            print("BALL", [np.ptp(cur[b], 0) for b in balls.values()])
        have = IRIS * np.mean([np.ptp(cur[b][:, 0]) for b in balls.values()])
        grow = np.clip((width(T, "R") + width(T, "L")) / 2 / have, 0.85, 1.15)
        dc = {s_: T[irises[s_][0]] - M[irises[s_][0]] for s_ in "RL"}
        dc = {"R": (dc["R"] + dc["L"] * (-1, 1)) / 2, "L": (dc["L"] + dc["R"] * (-1, 1)) / 2}
        new = cur.copy()
        for side, ball in balls.items():
            c = (cur[ball].max(0) + cur[ball].min(0)) / 2
            r = np.ptp(cur[ball][:, 0]) / 2
            step = np.array([dc[side][0], 0, dc[side][1]])
            step *= min(1, 0.003 / max(np.linalg.norm(step), 1e-9))
            # (its front stays where it was, so a smaller ball doesn't sink into the head)
            c2 = c + step + (0, -(1 - grow) * r, 0)
            new[ball] = (cur[ball] - c) * grow + c2
            pts = LIDS[side][0] + LIDS[side][1]
            near = np.where(soft & (np.abs(cur[:, 0] - c[0]) < 0.04) & (np.abs(cur[:, 2] - c[2]) < 0.035)
                            & (cur[:, 1] < c[1] + 0.6 * r))[0]
            v = cur[near][:, [0, 2]]
            gap = np.hypot(*(v[:, None] - M[pts][None]).transpose(2, 0, 1))
            w = np.exp(-(gap / 0.004) ** 2) + 1e-12 / (gap + 1e-4) ** 2
            move = (w[..., None] * d[pts][None]).sum(1) / w.sum(1)[:, None]
            move *= (1 - smoothstep(0.003, 0.016, gap.min(1)))[:, None]
            p = cur[near].copy()
            p[:, [0, 2]] += move
            # the lids go on lying on the ball
            rho = np.linalg.norm(cur[near] - c, axis=1)
            rho2 = rho + (grow - 1) * r
            flat = ((p[:, [0, 2]] - c2[[0, 2]]) ** 2).sum(1)
            onball = c2[1] - np.sqrt(np.maximum(rho2 ** 2 - flat, (0.3 * r) ** 2))
            f = (1 - smoothstep(1.15, 1.5, rho / r)) * (cur[near][:, 1] < c[1] - 0.2 * r) * (1 - smoothstep(0.003, 0.016, gap.min(1)))
            p[:, 1] += (onball - p[:, 1]) * f
            new[near] = p
            if k == rounds - 1 and len(lashes):      # the lower lashes: half as long (MakeHuman's stand out like bristles)
                low = lashes[(np.abs(cur[lashes, 0] - c[0]) < 0.04) & (new[lashes, 2] < (M[pts, 1].min() + M[pts, 1].max()) / 2)]
                real = np.array([i for i in near if i not in set(lashes)])
                if len(low) and len(real):
                    root = real[np.linalg.norm(new[low][:, None] - new[real][None], axis=2).argmin(1)]
                    new[low] = new[root] + (new[low] - new[root]) * 0.5
        co = np.zeros(len(cur) * 3)
        key.data.foreach_get("co", co)
        key.data.foreach_set("co", co + ((new - cur) @ back.T).ravel())
    if len(says) > 1:
        say = lambda t: f"{t[0]:.1f} wide, {t[1]:.1f} open, iris {t[2]:.1f}"
        log(f"eyes shaped like the picture's (mm): {say(says[0])} -> {say(says[-1])}; the picture: {say(goal)}")


def fill_sockets(brow):
    """MakeHuman's eyes lie in hollows that shade grey from the brow to the lid; a full upper lid
    runs almost straight from one to the other. brow: side -> its lower edge, (x, z) points."""
    cur = world_verts(body)
    skin = np.array(sorted(body_only_vertices()))
    skin = skin[np.abs(cur[skin, 2] - EYE_FIT["R"][1]) < 0.06]
    skin = skin[cur[skin, 1] < cur[skin, 1].min() + 0.09]
    polys = [list(p.vertices) for p in body.data.polygons]
    ok = set(skin)
    bvh = BVHTree.FromPolygons([Vector(c) for c in cur], [p for p in polys if all(i in ok for i in p)])
    def front(x, z):
        hit = bvh.ray_cast(Vector((x, -5, z)), Vector((0, 1, 0)))
        return hit[0].y if hit[0] is not None else None
    move, most = np.zeros_like(cur), 0.0
    for side, line in brow.items():
        line = line[np.argsort(line[:, 0])]
        x_, up, lo = EYE_FIT[side]
        x0, x1 = line[:, 0].min() - 0.004, line[:, 0].max() + 0.004
        for i in skin:
            x, y, z = cur[i]
            if not (x0 < x < x1 and up - 0.012 < z < up + 0.035):
                continue
            top = float(np.interp(x, line[:, 0], line[:, 1])) + 0.002
            # the lid's edge over this x: highest in the eye's middle
            low = up + 0.0015 - 0.35 * (up - lo) * min(1, abs(x - x_) / 0.016) ** 2
            if not low < z < top:
                continue
            here, a_, b_ = front(x, z), front(x, low), front(x, top)
            if None in (here, a_, b_) or abs(here - y) > 0.002:     # (only what's seen, not the folds behind)
                continue
            t = (z - low) / (top - low)
            deep = y - (a_ + (b_ - a_) * t)
            if deep > 0:
                f = 0.75 * smoothstep(x0, x0 + 0.008, x) * smoothstep(-x1, -x1 + 0.008, -x)
                move[i, 1] = -min(deep, 0.007) * f
    # evenly, over the neighbours
    nb = [[] for _ in range(len(cur))]
    for e in body.data.edges:
        a_, b_ = e.vertices
        nb[a_].append(b_)
        nb[b_].append(a_)
    act = np.unique(np.concatenate([np.where(move[:, 1] < 0)[0]] + [nb[i] for i in np.where(move[:, 1] < 0)[0]]).astype(int)) \
        if (move[:, 1] < 0).any() else np.array([], int)
    act = np.array([i for i in act if i in ok], int)
    for _ in range(3):
        m2 = move.copy()
        for i in act:
            m2[i, 1] = 0.5 * move[i, 1] + 0.5 * np.mean([move[j, 1] for j in nb[i]])
        move = m2
    key = body.shape_key_add(name="full-lids", from_mix=False)
    co = np.zeros(len(cur) * 3)
    key.data.foreach_get("co", co)
    back = np.linalg.inv(np.array(body.matrix_world)[:3, :3])
    key.data.foreach_set("co", co + (move @ back.T).ravel())
    key.value = 1.0
    log(f"eye sockets filled under the brows by up to {-move[:, 1].min() * 1000:.1f} mm")


def fit_blink():
    """The blink closes the eye as it is now: MakeHuman's lids travel as far as its own eye is open."""
    keys = body.data.shape_keys
    if not EYE_FIT or not keys:
        return
    basis = np.zeros(len(body.data.vertices) * 3)
    keys.reference_key.data.foreach_get("co", basis)
    W = np.array(body.matrix_world)
    B = basis.reshape(-1, 3) @ W[:3, :3].T + W[:3, 3]
    skin = np.zeros(len(B), bool)
    skin[body_only_vertices()] = True
    for side, name in (("L", "eyeBlinkLeft"), ("R", "eyeBlinkRight")):
        kb = keys.key_blocks.get(name)
        if kb is None:
            continue
        x, up, lo = EYE_FIT[side]
        co = np.zeros(len(basis))
        kb.data.foreach_get("co", co)
        d = (co - basis).reshape(-1, 3) @ W[:3, :3].T
        mid = skin & (np.abs(B[:, 0] - x) < 0.004) & (np.abs(B[:, 2] - (up + lo) / 2) < 0.02)
        down, rise = -d[mid, 2].min(), max(d[mid, 2].max(), 0)
        if down < 0.002:
            continue
        k = float(np.clip((up - lo + 0.002) / (down + rise), 0.4, 1.4))
        kb.data.foreach_set("co", basis + (co - basis) * k)
        log(f"{name}: the eye is {(up - lo) * 1000:.1f} mm open, its lids travel {(down + rise) * 1000:.1f} mm: x{k:.2f}")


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
        # (with the eyeballs: the empty sockets are red, and that would run into the skin around them)
        render(bpath, cx, cz, size, res=R, only=[o for o in (body, eyes_obj) if o])
    finally:
        for s_, m in zip(body.material_slots, saved):
            s_.material = m
        bpy.data.materials.remove(flat)
    r = subprocess.run([VENV_PY, "-I", os.path.join(TOOLS, "face_warp.py"), concept, rpath, wpath,
                        "--strict", "--base", bpath]
                       + (["--photo"] if concept == SPEC.get("front") else [])
                       + (["--skin", ",".join(str(int(v * 255)) for v in hexrgb(SPEC["skin_color"]))]
                          if SPEC.get("beard") and SPEC.get("skin_color") else [])
                       + (["--no-lower"] if (SPEC.get("beard") or {}).get("length") in ("short", "long") else []),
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
    # the sides of the nose and the nostrils are too steep for that, and would stand out as patches
    # of plain skin: small islands there, with the painted face all around them, join in
    taken, by_edge = set(chosen), {}
    for pi in polys:
        if pi not in taken:
            for e in me.polygons[pi].edge_keys:
                by_edge.setdefault(e, []).append(pi)
    front = np.unique([v for pi in chosen for v in me.polygons[pi].vertices])
    mid = front[np.abs(cur[front, 0]) < 0.01]
    tip = cur[mid[cur[mid, 1].argmin()]]
    seen, sides = set(), 0
    for pi in polys:
        if pi in taken or pi in seen:
            continue
        isle, todo = [], [pi]
        seen.add(pi)
        while todo:
            q = todo.pop()
            isle.append(q)
            for e in me.polygons[q].edge_keys:
                for o in by_edge[e]:
                    if o not in seen:
                        seen.add(o)
                        todo.append(o)
        vi = np.unique([v for q in isle for v in me.polygons[q].vertices])
        d = cur[vi] - tip
        if len(isle) < 150 and np.abs(d[:, 0]).max() < 0.035 and np.abs(d[:, 2]).max() < 0.035 and d[:, 1].max() < 0.045:
            chosen += isle
            sides += len(isle)
    log(f"nose: {sides} steep polygons take the face paint too")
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


def cornea():
    """The faces of the eyes' clear outer shell (a see-through part of the texture)."""
    img = find_image(eyes_obj.material_slots[0].material) if eyes_obj and eyes_obj.material_slots else None
    if img is None or not eyes_obj.data.uv_layers:
        return []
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
    return drop if len(drop) < len(eyes_obj.data.polygons) else []


# the shell can draw as a cover over the eyes: hidden, so the landmarks are found on real irises
drop = cornea()
if drop:
    clear = set(drop)
    seen_ = sorted({v for p in eyes_obj.data.polygons if p.index not in clear for v in p.vertices})
    eyes_obj.vertex_groups.new(name="eye-seen").add(seen_, 1.0, "REPLACE")
    m_ = eyes_obj.modifiers.new("cornea", "MASK")
    m_.vertex_group = "eye-seen"

face_values, SIDE_FIT = {}, None
SKIN_IMG = FACE_IMG = None
# the face is fitted to, and painted from, the face portrait when there is one
# (or to a real photo from the front, the best there is)
concept = next((SPEC[k] for k in ("front", "face") if SPEC.get(k) and os.path.exists(SPEC[k])), SPEC.get("concept"))
if SPEC.get("fit_face", True) and not a.no_fit and concept and os.path.exists(concept):
    MASKS = masks = [(m, m.show_viewport, m.show_render) for m in body.modifiers if m.type == "MASK"]
    for m, _, _ in masks:
        m.show_viewport = m.show_render = False
    for o in parts:   # hair, brows and lashes would hide the landmarks the fit needs (it does need the eyes)
        o.hide_render = o is not eyes_obj
    try:
        face_values = fit_face(concept)
        if SPEC.get("side") and os.path.exists(SPEC["side"]):
            SIDE_FIT = fit_profile(SPEC["side"])
        if FRONT_FIT and concept == SPEC.get("front"):
            fit_jaw(concept)
        if FRONT_FIT and eyes_obj and concept == SPEC.get("front"):     # (a drawn portrait's eyes aren't that exact)
            fit_eyes(concept)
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
fit_blink()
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



def make_glasses(g):
    """Glasses as an accessory: rims shaped like the concept's, a bridge over the nose and arms
    back to the ears, built around this face (eyeballs, nose and the sides of the head) and
    rigid on the Head bone. The face portrait was drawn without them."""
    E = world_verts(eyes_obj)
    halves = [E[E[:, 0] > 0], E[E[:, 0] < 0]]   # the character's left eye is at +x
    if any(len(h) < 20 for h in halves):
        log("glasses skipped: no eyeballs to place them by")
        return None
    cen = [h.mean(0) for h in halves]
    ipd = abs(cen[0][0] - cen[1][0])
    front = min(h[:, 1].min() for h in halves)
    shape = g.get("shape", "rectangular")
    w, h, n = {"round": (0.7, 0.7, 2.0), "oval": (0.78, 0.56, 2.0), "aviator": (0.82, 0.72, 2.4),
               "cat-eye": (0.8, 0.54, 3.5)}.get(shape, (0.78, 0.52, 4.0))
    a_, b_ = w * ipd / 2, h * ipd / 2
    cur = world_verts(body)
    skin = np.zeros(len(cur), bool)
    skin[body_only_vertices()] = True
    polys = [list(p.vertices) for p in body.data.polygons if all(skin[i] for i in p.vertices)]
    bvh = BVHTree.FromPolygons([Vector(c) for c in cur], polys)

    def surface_y(x, z):   # the face's front at (x, z)
        hit = bvh.ray_cast(Vector((x, -5, z)), Vector((0, 1, 0)))
        return hit[0].y if hit[0] is not None else front

    rims = []
    for side, c in ((1, cen[0]), (-1, cen[1])):
        cx_, cz_ = c[0] + side * 0.03 * ipd, c[2] - 0.06 * ipd
        pts = []
        for t in np.linspace(0, 2 * np.pi, 48, endpoint=False):
            ct, st = np.cos(t), np.sin(t)
            x = a_ * np.sign(ct) * abs(ct) ** (2 / n)
            z = b_ * np.sign(st) * abs(st) ** (2 / n)
            outer = x * side > 0
            if shape == "cat-eye" and outer and z > 0:
                z += 0.35 * b_ * (x * side / a_) ** 2        # the upper outer corner sweeps up
            if shape == "aviator" and z < 0:
                z *= 1.15 + 0.25 * (x * side / a_)            # deeper towards the outside
            pts.append((cx_ + x, cz_ + z))
        rims.append(pts)
    # one plane in front of the eyes and clear of the skin under every rim point
    y = min(front - 0.011, min(surface_y(x, z) for r in rims for x, z in r) - 0.004)
    wrap = lambda x: y + 0.10 * max(0.0, abs(x) - 0.55 * ipd)   # the outer ends follow the face back
    paths = [[(x, wrap(x), z) for x, z in r] + [(r[0][0], wrap(r[0][0]), r[0][1])] for r in rims]
    # bridge: inner tops of the rims, over the nose
    zb = (cen[0][2] + cen[1][2]) / 2 + 0.1 * ipd
    xs = np.linspace(-0.5 * ipd + a_ * 0.95, 0.5 * ipd - a_ * 0.95, 7) if a_ * 0.95 < 0.5 * ipd else np.linspace(-0.08 * ipd, 0.08 * ipd, 7)
    paths.append([(x, min(y, surface_y(x, zb) - 0.004), zb + 0.02 * ipd * (1 - (2 * x / max(np.ptp(xs), 1e-4)) ** 2))
                  for x in xs])
    # arms: from each rim's outer top corner back along the side of the head to behind the ear
    hb = rig.data.bones.get("Head")
    ear_y = (rig.matrix_world @ hb.head_local).y + 0.025 if hb else y + 0.11
    for side, r in ((1, rims[0]), (-1, rims[1])):
        x0, z0 = max(r, key=lambda p: p[0] * side + 0.3 * p[1])
        arm = []
        for k, yy in enumerate(np.linspace(wrap(x0), ear_y, 10)):
            hit = bvh.ray_cast(Vector((side * 1.0, yy, z0)), Vector((-side, 0, 0)))
            x = (hit[0].x + side * 0.004) if hit[0] is not None else x0
            arm.append((side * max(abs(x), abs(x0)) if k == 0 else x, yy, z0))
        arm.append((arm[-1][0], ear_y + 0.012, z0 - 0.03))   # down behind the ear
        paths.append(arm)
    metal = "metal" in g.get("frame", "")
    cd = bpy.data.curves.new("glasses", "CURVE")
    cd.dimensions = "3D"
    cd.bevel_depth = 0.0011 if metal else 0.0022
    cd.bevel_resolution = 2
    cd.use_fill_caps = True
    for pth in paths:
        sp = cd.splines.new("POLY")
        sp.points.add(len(pth) - 1)
        for p_, (x, yy, z) in zip(sp.points, pth):
            p_.co = (x, yy, z, 1)
    cobj = bpy.data.objects.new("glasses-curve", cd)
    scene.collection.objects.link(cobj)
    bpy.context.view_layer.update()
    me = bpy.data.meshes.new_from_object(cobj.evaluated_get(bpy.context.evaluated_depsgraph_get()))
    bpy.data.objects.remove(cobj, do_unlink=True)
    bpy.data.curves.remove(cd)
    obj = bpy.data.objects.new(f"{NAME}.glasses", me)
    scene.collection.objects.link(obj)
    obj["m3d_glasses"] = True
    mat = bpy.data.materials.new(f"{NAME}-glasses")
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = (*lin(hexrgb(g.get("color"), (0.08, 0.08, 0.08))), 1)
    bsdf.inputs["Metallic"].default_value = 0.9 if metal else 0.0
    bsdf.inputs["Roughness"].default_value = 0.3
    me.materials.append(mat)
    for p_ in me.polygons:
        p_.use_smooth = True
    vg = obj.vertex_groups.new(name="Head")
    vg.add(list(range(len(me.vertices))), 1.0, "REPLACE")
    mod = obj.modifiers.new("Armature", "ARMATURE")
    mod.object = rig
    obj.parent = rig
    obj.matrix_parent_inverse = rig.matrix_world.inverted()
    log(f"glasses: {g.get('frame', 'plastic')} {shape} frames, {len(me.polygons):,} faces, on the Head bone")
    return obj


def rgb_to_lab(c):
    """sRGB 0-1 (N,3) -> CIE Lab (N,3)."""
    c = lin(np.asarray(c, float))
    M = np.array([[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722], [0.0193, 0.1192, 0.9505]])
    xyz = c @ M.T / np.array([0.9505, 1.0, 1.089])
    f = np.where(xyz > 0.008856, np.cbrt(xyz), 7.787 * xyz + 16 / 116)
    return np.stack([116 * f[:, 1] - 16, 500 * (f[:, 0] - f[:, 1]), 200 * (f[:, 1] - f[:, 2])], 1)


def let_out(V, me, cur, use, bvh, clear=0.004):
    """Cloth vertices V moved out of the body `cur` (its vertices in `use`; bvh: the skin's
    surface) by a smooth field. Returns the new positions and how many moved over 1 mm."""
    ed = np.zeros(len(body.data.edges) * 2, int)
    body.data.edges.foreach_get("vertices", ed)
    ed = ed.reshape(-1, 2)
    ed = ed[use[ed].all(1)]
    deg = np.maximum(np.bincount(ed.ravel(), minlength=len(cur)), 1)

    def spread(X):   # one step of averaging over the skin
        out = np.zeros_like(X)
        np.add.at(out, ed[:, 0], X[ed[:, 1]])
        np.add.at(out, ed[:, 1], X[ed[:, 0]])
        return (X + out / deg.reshape((-1,) + (1,) * (X.ndim - 1))) / 2
    N = np.zeros((len(cur), 3))
    body.data.vertices.foreach_get("normal", N.ravel())
    for _ in range(25):   # smooth normals: neighbours push the same way
        N = spread(N)
        N /= np.maximum(np.linalg.norm(N, axis=1), 1e-9)[:, None]
    ids = np.where(use)[0]
    B, Bn = cur[ids], N[ids]
    # how deep the cloth may be looked for: to the middle of the limb or trunk
    half = np.full(len(ids), 0.12)
    for k_, i in enumerate(ids):
        hit = bvh.ray_cast(Vector(cur[i] - N[i] * 0.004), Vector(-N[i]), 0.4)
        if hit[0] is not None:
            half[k_] = min(0.12, 0.45 * hit[3])
    half = np.minimum(half, 0.08)
    polys = [p.vertices[:] for p in me.polygons]
    start = V.copy()
    show = None
    for _ in range(3):
        tree = BVHTree.FromPolygons([Vector(c) for c in V], polys)
        need = np.zeros(len(cur))
        bare = use.copy()
        for k_, i in enumerate(ids):
            n_ = Vector(N[i])
            o_ = Vector(cur[i]) + n_ * clear
            if tree.ray_cast(o_, n_, 0.12)[0] is not None:
                bare[i] = False
                continue     # cloth over it already (what lies deeper is under that)
            hit = tree.ray_cast(o_, -n_, half[k_])
            if hit[0] is not None and abs(hit[1].dot(n_)) > 0.3:
                need[i] = hit[3]
                bare[i] = False
        if show is None:   # skin under cloth goes, so room only matters next to skin that stays on show
            m_ = bare.astype(float)
            for _ in range(6):    # (not next to specks of it, between folds)
                m_ = spread(m_)
            bare &= m_ > 0.5
            O = cur[bare]
            show = np.zeros(len(cur))
            for a_ in range(0, len(ids) if len(O) else 0, 1000):
                q_ = B[a_:a_ + 1000]
                d_ = np.sqrt(np.maximum((q_ ** 2).sum(1)[:, None] + (O ** 2).sum(1)[None] - 2 * q_ @ O.T, 0).min(1))
                show[ids[a_:a_ + 1000]] = np.clip((0.07 - d_) / 0.05, 0, 1)
        need *= show
        if need.max() < 0.002:
            break
        F = need.copy()
        for _ in range(2):   # a little beyond where it's needed...
            np.maximum.at(F, ed[:, 0], F[ed[:, 1]].copy())
            np.maximum.at(F, ed[:, 1], F[ed[:, 0]].copy())
        for _ in range(12):   # ...and fading out
            F = spread(F)
        Fb = F[ids]
        VN = np.zeros_like(V)
        me.vertices.foreach_set("co", V.ravel())
        me.update()
        me.vertices.foreach_get("normal", VN.ravel())
        D = np.zeros_like(V)
        for a_ in range(0, len(V), 1000):
            v_ = V[a_:a_ + 1000]
            d2 = (v_ ** 2).sum(1)[:, None] + (B ** 2).sum(1)[None] - 2 * v_ @ B.T
            near_ = np.maximum(d2.min(1), 0)[:, None]
            w = np.exp(-(d2 - near_) / (2 * (0.015 ** 2 + 0.15 * near_)))
            w *= 0.02 + np.clip(VN[a_:a_ + 1000] @ Bn.T, 0, 1)     # the skin on the cloth's own side
            D[a_:a_ + 1000] = (w * Fb) @ Bn / np.maximum(w.sum(1), 1e-12)[:, None]
        D2 = np.zeros_like(D)
        for a_ in range(0, len(V), 1000):   # layers lying together move together
            v_ = V[a_:a_ + 1000]
            w = np.exp(-np.maximum((v_ ** 2).sum(1)[:, None] + (V ** 2).sum(1)[None] - 2 * v_ @ V.T, 0) / (2 * 0.012 ** 2))
            D2[a_:a_ + 1000] = w @ D / w.sum(1)[:, None]
        V = V + D2
        log(f"outfit: let out, up to {np.linalg.norm(D2, axis=1).max() * 100:.1f} cm (skin over cloth by up to {need.max() * 100:.1f} cm, at {int((need > 0.005).sum())} points by {np.median(need[need > 0.005]) * 100 if (need > 0.005).any() else 0:.1f} cm)")
    return V, int((np.linalg.norm(V - start, axis=1) > 0.001).sum())


def draw_in(V, cur, bvh, room=0.014):
    """A sleeveless top drawn in to the chest and back, from the waist up: made for a thicker or a
    stooping figure it stands off them, a hump behind the neck. Straight forward or back, by
    height and width, all layers alike."""
    z_of = lambda b: (rig.matrix_world @ rig.data.bones[b].head_local).z
    z0, z1, zn = z_of("Spine"), z_of("Spine2"), z_of("Neck")
    wide = abs((rig.matrix_world @ rig.data.bones["LeftArm"].head_local).x)
    DX, DZ = 0.02, 0.02
    zs, xs = np.arange(z0, V[:, 2].max() + 2 * DZ, DZ), np.arange(-wide - DX, wide + 2 * DX, DX)
    skin = {}
    for s in (-1, 1):       # how far the body reaches, in front and behind
        Y = np.full((len(zs), len(xs)), np.nan)
        for i, z in enumerate(zs):
            for j, x in enumerate(xs):
                hit = bvh.ray_cast(Vector((x, s * 1.0, min(z, zn - 0.02))), Vector((0, -s, 0)), 2.0)
                if hit[0] is not None:
                    Y[i, j] = s * hit[0].y
        for i in range(1, len(zs)):      # (over the shoulders: as just below)
            Y[i] = np.where(np.isnan(Y[i]), Y[i - 1], Y[i])
        skin[s] = Y
    mid = (skin[1] - skin[-1]) / 2
    fz, fx = (V[:, 2] - z0) / DZ, (V[:, 0] - xs[0]) / DX
    inside = (fz > 0) & (fz < len(zs) - 1) & (fx > 0) & (fx < len(xs) - 1)
    zi, xi = np.clip(np.round(fz).astype(int), 0, len(zs) - 1), np.clip(np.round(fx).astype(int), 0, len(xs) - 1)
    m_ = np.nan_to_num(mid[zi, xi])
    out, most = V.copy(), 0.0
    for s in (-1, 1):
        on = inside & (s * (V[:, 1] - m_) > 0.02)
        near = np.full(mid.shape, np.inf)
        np.minimum.at(near, (zi[on], xi[on]), s * V[on, 1])
        ok = np.isfinite(near) & ~np.isnan(skin[s])
        if not ok.any():
            continue
        G = np.where(ok, np.clip(np.where(ok, near, 0) - np.nan_to_num(skin[s]) - room, 0, 0.16), 0)
        W = ok.astype(float)
        for _ in range(8):
            for ax in (0, 1):
                pad = lambda A: np.pad(A, [(1, 1) if k == ax else (0, 0) for k in (0, 1)], "edge")
                sm = lambda A: (np.take(pad(A), range(0, A.shape[ax]), ax) + 2 * A + np.take(pad(A), range(2, A.shape[ax] + 2), ax)) / 4
                G, W = sm(G * W) / np.maximum(sm(W), 1e-9), np.minimum(sm(W) * 2, 1)
        a, b = np.clip(fz, 0, len(zs) - 1.001), np.clip(fx, 0, len(xs) - 1.001)
        i, j = a.astype(int), b.astype(int)
        a, b = a - i, b - j
        g = (G[i, j] * (1 - b) + G[i, j + 1] * b) * (1 - a) + (G[i + 1, j] * (1 - b) + G[i + 1, j + 1] * b) * a
        g = g * smoothstep(z0, z1, V[:, 2]) * smoothstep(0.0, 0.06, s * (V[:, 1] - m_)) * smoothstep(wide + 0.02, wide - 0.02, np.abs(V[:, 0]))
        g = np.where(inside, g, 0)
        out[:, 1] -= s * g
        most = max(most, g.max())
    log(f"outfit: the top drawn in to the chest and back, by up to {most * 100:.1f} cm")
    return out


def move_with_skin(t_mesh, cur, bvh, polys):
    """A sleeveless top's shoulders take the weights of the skin right under them: hung on the
    spine alone, the chest and shoulders come through them when the arms move."""
    me = t_mesh.data
    V = np.array([(t_mesh.matrix_world @ v.co)[:] for v in me.vertices])
    names = [b.name for b in rig.data.bones]
    col = {n: i for i, n in enumerate(names)}
    say = {"Head": "Spine2", "Neck": "Spine2"}       # (a collar stays put when the head turns)

    def table(o):
        W, gn = np.zeros((len(o.data.vertices), len(names))), {g.index: g.name for g in o.vertex_groups}
        for v in o.data.vertices:
            for g in v.groups:
                n = gn.get(g.group)
                if n in col:
                    W[v.index, col[n]] += g.weight
        return W / np.maximum(W.sum(1), 1e-9)[:, None]
    S, W = table(body), table(t_mesh)
    for a_, b_ in say.items():
        if a_ in col and b_ in col:
            S[:, col[b_]] += S[:, col[a_]]
            S[:, col[a_]] = 0
    z1 = (rig.matrix_world @ rig.data.bones["Spine2"].head_local).z
    fore = [i for n, i in col.items() if "ForeArm" in n or "Hand" in n]
    k = smoothstep(z1 - 0.10, z1 + 0.02, V[:, 2]) * (W[:, fore].sum(1) < 0.1)
    T = W.copy()
    for i in np.where(k > 0)[0]:
        loc, _, f, d = bvh.find_nearest(Vector(V[i]))
        if loc is None:
            continue
        q = polys[f]
        w = 1 / np.maximum(np.linalg.norm(cur[q] - np.array(loc), axis=1), 1e-4)
        T[i] = w @ S[q] / w.sum()
        k[i] *= np.clip((0.10 - d) / 0.05, 0, 1)
    E = np.array([e.vertices[:] for e in me.edges])
    deg = np.maximum(np.bincount(E.ravel(), minlength=len(V)), 1)[:, None]
    N = W * (1 - k)[:, None] + T * k[:, None]
    for _ in range(6):
        A = np.zeros_like(N)
        np.add.at(A, E[:, 0], N[E[:, 1]])
        np.add.at(A, E[:, 1], N[E[:, 0]])
        N = np.where(k[:, None] > 0, (N + A / deg) / 2, N)
    ids = np.where(k > 0)[0]
    for n, c in col.items():
        g = t_mesh.vertex_groups.get(n)
        if g is None and N[ids, c].max(initial=0) > 1e-3:
            g = t_mesh.vertex_groups.new(name=n)
        if g is not None:
            for i in ids:
                if N[i, c] > 1e-3:
                    g.add([int(i)], float(N[i, c]), "REPLACE")
                elif W[i, c] > 0:
                    g.remove([int(i)])
    log(f"outfit: {len(ids):,} vertices of the top move with the skin under them")


def off_arms(t_mesh, t_rig, lab):
    """TRELLIS's rig hangs whatever is beside an arm on it (a pouch by the hand, a vest's side):
    in a T-pose that is torn off the clothes. When the arms are bare, no cloth but what goes
    round an arm (a bracer) hangs on them; it goes to the trunk. Returns whether there are sleeves,
    and TRELLIS's skin colour (Lab)."""
    me = t_mesh.data
    V = np.array([(t_mesh.matrix_world @ v.co)[:] for v in me.vertices])
    gi = {g.name: g.index for g in t_mesh.vertex_groups}
    W = np.zeros((len(V), len(t_mesh.vertex_groups)))
    for v in me.vertices:
        for g in v.groups:
            W[v.index, g.group] = g.weight
    seg = lambda n: [np.array((t_rig.matrix_world @ q)[:]) for q in
                     (t_rig.data.bones[n].head_local, t_rig.data.bones[n].tail_local)]

    def away(n):   # distance of every vertex from a bone
        a_, b_ = seg(n)
        t_ = np.clip((V - a_) @ (b_ - a_) / max((b_ - a_) @ (b_ - a_), 1e-9), 0, 1)
        return np.linalg.norm(V - a_ - t_[:, None] * (b_ - a_), axis=1)
    trunk = [n for n in ("Hips", "Spine", "Spine1", "Spine2") if n in gi and n in t_rig.data.bones]
    if not trunk:
        return True, rgb_to_lab(hexrgb(SPEC.get("skin_color"), (0.85, 0.68, 0.58))[None])[0]
    T = np.stack([1 / np.maximum(away(n), 1e-3) ** 4 for n in trunk], 1)
    T /= T.sum(1)[:, None]
    want = rgb_to_lab(hexrgb(SPEC.get("skin_color"), (0.85, 0.68, 0.58))[None])[0]
    cn = {n: W[:, [g for k, g in gi.items() if n in k]].sum(1) for n in ("Hand", "Head")}
    F = np.array([p.vertices[:3] for p in me.polygons])
    refs = [np.median(lab[m_], 0) for m_ in (w_[F].min(1) > 0.6 for w_ in cn.values()) if m_.sum() > 30]
    tone = min(refs, key=lambda c: np.linalg.norm((c - want) * (0.4, 1, 1))) if refs else want
    skin_f = np.linalg.norm((lab - tone) * (0.7, 1, 1), axis=1) < 18
    up = np.zeros(len(F), bool)       # the middle of the upper arms: bare? (seen from outside:
    tree = BVHTree.FromPolygons([Vector(c) for c in V], [p.vertices[:] for p in me.polygons])   # there's an arm in a sleeve)
    for n in ("LeftArm", "RightArm"):
        if n in gi and n in t_rig.data.bones:
            a_, b_ = seg(n)
            t_ = (V[F].mean(1) - a_) @ (b_ - a_) / max((b_ - a_) @ (b_ - a_), 1e-9)
            size = np.ptp(V[:, 2])
            for i in np.where((W[F, gi[n]].min(1) > 0.6) & (t_ > 0.35) & (t_ < 0.95))[0]:
                c_ = V[F[i]].mean(0)
                d_ = Vector(c_ - a_ - t_[i] * (b_ - a_)).normalized()
                up[i] = tree.ray_cast(Vector(c_) + d_ * 0.001 * size, d_, 0.08 * size)[0] is None
    bare = skin_f[up].mean() if up.sum() > 30 else 0
    log(f"outfit: upper arms {bare:.0%} skin: {'no sleeves' if bare > 0.6 else 'sleeves'}")
    if bare <= 0.6:
        return True, tone
    cloth = np.zeros(len(V), bool)
    cloth[F[~skin_f].ravel()] = True
    for _ in range(2):    # (and its edge, half skin by colour)
        cloth[F[cloth[F].any(1)].ravel()] = True
    piece = np.arange(len(V))      # connected pieces of cloth
    Fc = F[cloth[F].all(1)]
    while True:
        low = piece[Fc].min(1)
        new = piece.copy()
        for k in range(3):
            np.minimum.at(new, Fc[:, k], low)
        if (new == piece).all():
            break
        piece = new
    n_off = 0
    for side in ("Left", "Right"):
        parts = [n for n in ("Arm", "ForeArm", "Hand") if side + n in gi and side + n in t_rig.data.bones]
        near_, rad = [], []
        for n in parts:
            d = away(side + n)
            own = W[:, gi[side + n]] > 0.7
            if own.sum() < 30:
                continue
            near_.append(d)
            rad.append(np.median(d[own]) * (1.3 if n == "Hand" else 1.0))
        if not near_:
            continue
        far = np.min([d / max(r, 1e-4) for d, r in zip(near_, rad)], 0)     # in arm's thicknesses
        cols = [g for n, g in gi.items() if n.startswith(side) and any(k in n for k in ("Arm", "Hand"))]
        lower = sum(W[:, gi[side + n]] for n in ("ForeArm", "Hand") if side + n in gi)
        on_it = np.bincount(piece, (lower > 0.5) & (far < 1.8), len(V)) / np.maximum(np.bincount(piece, minlength=len(V)), 1)
        f = np.where(cloth & (on_it[piece] < 0.7), 1.0, 0.0)
        moved = W[:, cols].sum(1) * f
        n_off += int((moved > 0.3).sum())
        W[:, cols] *= (1 - f)[:, None]
        W[:, [gi[n] for n in trunk]] += moved[:, None] * T
    for g in t_mesh.vertex_groups:
        old = {v.index for v in me.vertices if any(x.group == g.index for x in v.groups)}
        for i in np.where(W[:, g.index] > 1e-4)[0]:
            g.add([int(i)], float(W[i, g.index]), "REPLACE")
        g.remove([i for i in old if W[i, g.index] <= 1e-4])
    log(f"outfit: {n_off:,} vertices beside the arms put back on the trunk")
    return False, tone


def slimming(t_mesh, t_rig, room):
    """Per bone, how much the clothes are taken in across it: a stocky TRELLIS figure's hang
    around the template's body like hoops. Clothes up to `room` times as wide as the body stay as they are."""
    fams = {"trunk": ["Hips", "Spine", "Spine1", "Spine2"], "Arm": ["LeftArm", "RightArm"],
            "ForeArm": ["LeftForeArm", "RightForeArm"], "UpLeg": ["LeftUpLeg", "RightUpLeg"], "Leg": ["LeftLeg", "RightLeg"]}

    def girth(ob, arm, names, idx=None):
        gi = {g.index for g in ob.vertex_groups if g.name in names}
        out = []
        for n in names:
            b_ = arm.data.bones.get(n)
            g_ = ob.vertex_groups.get(n)
            if not b_ or not g_:
                continue
            a_, c_ = (np.array((arm.matrix_world @ q)[:]) for q in (b_.head_local, b_.tail_local))
            u = (c_ - a_) / max(np.linalg.norm(c_ - a_), 1e-9)
            use = gi if "Hips" in names else {g_.index}
            pts = np.array([(ob.matrix_world @ v.co)[:] for v in ob.data.vertices if (idx is None or v.index in idx)
                            and sum(x.weight for x in v.groups if x.group in use) > 0.7])
            if len(pts) < 30:
                continue
            t_ = (pts - a_) @ u / np.linalg.norm(c_ - a_)
            pts = pts[(t_ > (0.5 if names[0].endswith(("tLeg", "tUpLeg")) else 0)) & (t_ < 1)]
            if len(pts) < 20:
                continue
            if "Hips" in names:
                out.append((np.quantile(pts[:, 0], 0.96) - np.quantile(pts[:, 0], 0.04)) / 2)
            else:
                q_ = pts - a_ - np.outer((pts - a_) @ u, u)
                out.append(np.quantile(np.linalg.norm(q_ - np.median(q_, 0), axis=1), 0.75))
        return float(np.median(out)) if out else None
    skin = set(int(i) for i in body_only_vertices())
    res = {}
    for f_, names in fams.items():
        a_, b_ = girth(t_mesh, t_rig, names), girth(body, rig, names, skin)
        if a_ and b_:
            k = min(1.0, max(0.8 if f_ == "Leg" else 0.55, (1.35 if "Leg" in f_ else room) * b_ / a_))
            res.update({n: k for n in names})
    log("outfit: taken in across: " + ", ".join(f"{f_} x{res[n_[0]]:.2f}" for f_, n_ in fams.items() if n_[0] in res))
    return res


def mend(bm, was_hair, face_id, lay, dcloth, trunk_z):
    """Holes hair left in the cloth are filled (with the colour of the cloth beside them), and
    every cut edge, a zigzag of whole triangles, is smoothed along itself."""
    uv = bm.loops.layers.uv.active
    left, filled = {e for e in bm.edges if e.is_boundary}, 0
    while left:   # round each hole in turn (two that touch at a corner are two)
        first = l_ = next(iter(left)).link_loops[0]
        ring_ = []
        while len(ring_) < 400:
            ring_.append(l_)
            left.discard(l_.edge)
            l_ = l_.link_loop_next
            for _ in range(60):
                if l_.edge.is_boundary:
                    break
                l_ = l_.link_loop_radial_next.link_loop_next
            if l_ is first or not l_.edge.is_boundary or l_.edge not in left:
                break
        vs = [l_.vert for l_ in ring_]
        if l_ is not first or not 3 <= len(vs) < 120:
            continue
        size_ = sum(l_.edge.calc_length() for l_ in ring_)
        mid_ = sum((v.co for v in vs), Vector()) / len(vs)
        front = size_ < 0.3 and abs(mid_.x) < 0.13 and trunk_z[0] < mid_.z < trunk_z[1]   # (or a hole in the front or back)
        if size_ > 0.7 or not (front or np.mean([v[was_hair] for v in vs]) >= 0.4):
            continue
        src = {f for v in vs for f in v.link_faces}
        for _ in range(3):
            src |= {f for g in list(src) for v in g.verts for f in v.link_faces}
        best = min(src, key=lambda f: dcloth[f[face_id]])
        spot = sum((l_[uv].uv for l_ in best.loops), Vector((0, 0))) / len(best.loops)
        try:
            new = [bm.faces.new(vs[::-1])]
        except ValueError:      # (a hole that touches itself at a corner)
            new = bmesh.ops.holes_fill(bm, edges=[l_.edge for l_ in ring_], sides=0)["faces"]
        if not new:
            continue
        for f in bmesh.ops.triangulate(bm, faces=new)["faces"]:
            f[face_id] = best[face_id]
            f.smooth = True
            f.material_index = best.material_index
            for l_ in f.loops:
                l_[uv].uv = spot
        filled += 1
    edge = {}
    for e in bm.edges:
        if e.is_boundary and not any(f[lay] for f in e.link_faces):
            for a_, b_ in (e.verts, reversed(e.verts)):
                edge.setdefault(a_, []).append(b_)
    for _ in range(8):
        to = {v: v.co.lerp((n_[0].co + n_[1].co) / 2, 0.5) for v, n_ in edge.items() if len(n_) == 2}
        for v, c in to.items():
            v.co = c
    log(f"outfit: {filled} holes under the hair mended")


def hug(V, me, bvh, room=0.006):
    """A strapless bodice pressed to the body, from the waist up: TRELLIS makes its cups a thick shell
    that stands off the chest and ends in a step. What lies over the skin keeps its order but comes
    closer, the most along its open edges."""
    z_of = lambda b: (rig.matrix_world @ rig.data.bones[b].head_local).z
    z0, z1 = z_of("Spine"), z_of("Spine1")
    count = {}
    for p in me.polygons:
        for e in p.edge_keys:
            count[e] = count.get(e, 0) + 1
    rim = np.array(sorted({v for e, n in count.items() if n == 1 for v in e}), int)
    rim = rim[V[rim, 2] > z1] if len(rim) else rim
    ids = np.where(V[:, 2] > z0)[0]
    move = np.zeros((len(ids), 3))
    for k_, i in enumerate(ids):
        loc, nrm, _, d = bvh.find_nearest(Vector(V[i]), 0.12)
        if loc is None or (Vector(V[i]) - loc).dot(nrm) <= 0 or d <= room:
            continue
        b = np.sqrt(((V[rim] - V[i]) ** 2).sum(1).min()) if len(rim) else 1.0
        keep = 0.12 + 0.33 * float(smoothstep(0.0, 0.05, b))
        move[k_] = np.array((loc - Vector(V[i]))[:]) / d * (d - room) * (1 - keep)
    P, out = V[ids], np.zeros_like(move)
    for a_ in range(0, len(ids), 1000):       # neighbours, and layers lying together, move together
        q_ = P[a_:a_ + 1000]
        w = np.exp(-np.maximum((q_ ** 2).sum(1)[:, None] + (P ** 2).sum(1)[None] - 2 * q_ @ P.T, 0) / (2 * 0.008 ** 2))
        out[a_:a_ + 1000] = w @ move / w.sum(1)[:, None]
    out *= smoothstep(z0, z1, P[:, 2])[:, None]
    V = V.copy()
    V[ids] += out
    log(f"outfit: the bodice pressed to the body, by up to {np.linalg.norm(out, axis=1).max() * 100:.1f} cm")
    return V


def close_sides(t_mesh, cur, bn, use, dcloth_spot):
    """A strapless bodice whose sides TRELLIS left out (long hair hung over them): its top edge
    is carried round under the arms, from the front to the back, with a piece cut from the
    template's own skin a few mm out. Returns whether anything was added."""
    J = {n: rig.matrix_world @ rig.data.bones[n].head_local for n in ("LeftArm", "RightArm", "Spine2") if n in rig.data.bones}
    if len(J) < 3:
        return False
    me = t_mesh.data
    tree = BVHTree.FromPolygons([v.co[:] for v in me.vertices], [p.vertices[:] for p in me.polygons])
    trunk = {g.index for g in body.vertex_groups if g.name in ("Hips", "Spine", "Spine1", "Spine2", "Neck")
             or g.name.endswith(("Shoulder", "Arm"))}
    arms = {g.index for g in body.vertex_groups if g.name.endswith(("ForeArm", "Hand"))}
    chest = np.array([use[v.index] and sum(x.weight for x in v.groups if x.group in trunk) > 0.5
                      and not any(x.group in arms for x in v.groups) for v in body.data.vertices])
    pit = min(J["LeftArm"].z, J["RightArm"].z)
    upper = {g.index for g in body.vertex_groups if g.name in ("LeftArm", "RightArm")}
    chest &= np.array([sum(x.weight for x in v.groups if x.group in upper) < 0.5 for v in body.data.vertices])
    chest &= np.abs(cur[:, 0]) < abs(J["LeftArm"].x) + 0.01
    ctr = (cur[chest & (np.abs(cur[:, 2] - pit + 0.12) < 0.05)][:, 1])
    cy = (ctr.min() + ctr.max()) / 2
    NB = 72
    top = np.full(NB, np.nan)       # the cloth's top edge at each direction, 0 = front
    for b_ in range(NB):
        a_ = b_ / NB * 2 * math.pi
        d_ = Vector((math.sin(a_), -math.cos(a_), 0))
        for z in np.arange(pit + 0.1, pit - 0.3, -0.006):
            if tree.ray_cast(Vector((0, cy, z)) + d_ * 0.32, -d_, 0.3)[0] is not None:
                top[b_] = z
                break
    if np.isnan(top).any() or top.max() > pit - 0.02:
        return False       # straps, sleeves, or no top at all
    line = top.copy()
    wide, depth = np.zeros(NB, bool), np.full(NB, 0.05)
    for sgn in (1, -1):
        at = lambda lo, hi: [(sgn * k_) % NB for k_ in range(int(lo / 5), int(hi / 5) + 1)]
        front, back = at(20, 50), at(140, 170)
        i0 = max(front, key=lambda k_: top[k_])
        i1 = max(back, key=lambda k_: top[k_])
        k0, k1 = (sgn * i0) % NB, (sgn * i1) % NB
        for k_ in range(k0, k1 + 1):
            f_ = (k_ - k0) / (k1 - k0)
            f_ = f_ * f_ * (3 - 2 * f_)
            j_ = (sgn * k_) % NB
            wide[j_] = k_ > k0 + 1      # (it starts behind the front piece)
            line[j_] = max(line[j_], top[i0] * (1 - f_) + top[i1] * f_)
        for k_ in range(k0 - 5, k0 + 2):       # and a little way under it, just below its top: no gap beside it
            j_ = (sgn * k_) % NB
            wide[j_] = True
            line[j_] = min(top[max(0, k_ - 1) * sgn % NB], top[j_], top[(k_ + 1) * sgn % NB]) - 0.008
            if k_ > k0 - 3:                    # (the notch between the two is filled)
                line[j_] = max(line[j_], top[i0] - 0.012)
            depth[j_] = 0.09
    if (line - top).max() < 0.015:
        return False
    th = (np.arctan2(cur[:, 0], -(cur[:, 1] - cy)) % (2 * math.pi)) / (2 * math.pi) * NB
    i_ = np.floor(th).astype(int) % NB
    f_ = th - np.floor(th)
    lz = line[i_] * (1 - f_) + line[(i_ + 1) % NB] * f_
    lt = np.minimum(np.minimum(top[i_], top[(i_ + 1) % NB]), np.minimum(top[(i_ - 2) % NB], top[(i_ + 3) % NB]))
    inb = chest & wide[i_] & (cur[:, 2] > lt - depth[i_])
    faces = [list(p.vertices) for p in body.data.polygons
             if all(inb[v] for v in p.vertices) and all(cur[v, 2] <= lz[v] + 0.022 for v in p.vertices)]
    if not faces:
        return False
    ids = sorted({v for f in faces for v in f})
    pos = {v: k_ for k_, v in enumerate(ids)}
    P_ = cur[ids] + bn[ids] * 0.005
    P_[:, 2] = np.minimum(P_[:, 2], np.maximum(lz[ids], lt[ids] - depth[i_[ids]]))     # cut straight along the line
    nbr = {}       # its edge is a zigzag of whole faces: smooth it along itself
    cnt = {}
    for f in faces:
        for a_, c_ in zip(f, f[1:] + f[:1]):
            cnt[tuple(sorted((a_, c_)))] = cnt.get(tuple(sorted((a_, c_))), 0) + 1
    for (a_, c_), n_ in cnt.items():
        if n_ == 1:
            nbr.setdefault(pos[a_], []).append(pos[c_])
            nbr.setdefault(pos[c_], []).append(pos[a_])
    for _ in range(12):
        Q_ = P_.copy()
        for k_, two in nbr.items():
            if len(two) == 2:
                Q_[k_] = (P_[k_] + (P_[two[0]] + P_[two[1]]) / 2) / 2
        P_ = Q_
    pm = bpy.data.meshes.new("sides")
    pm.from_pydata([tuple(c) for c in P_], [], [[pos[v] for v in f] for f in faces])
    for p in pm.polygons:
        p.use_smooth = True
    uv = pm.uv_layers.new(name=me.uv_layers.active.name)
    for l_ in uv.data:
        l_.uv = dcloth_spot
    pm.materials.append(me.materials[0])
    po = bpy.data.objects.new("sides", pm)
    scene.collection.objects.link(po)
    names = {g.index: g.name for g in body.vertex_groups if g.name in rig.data.bones}
    for v in ids:
        for x in body.data.vertices[v].groups:
            n_ = names.get(x.group)
            if n_ and x.weight > 0:
                (po.vertex_groups.get(n_) or po.vertex_groups.new(name=n_)).add([pos[v]], x.weight, "REPLACE")
    select_only(t_mesh, po, active=t_mesh)
    bpy.ops.object.join()
    log(f"outfit: the bodice carried round under the arms ({len(faces)} faces, up to {(line - top).max() * 100:.0f} cm)")
    return True


def legs_under(skirt, use, cur, bn, obvh, me, px):
    """The body inside a skirt or gown, from the hips down: seen from low down, or when the cloth
    swings, there are legs in it. They are drawn in a little where the cloth is close, so they
    don't come through it in motion, and from mid-thigh up they wear plain shorts in the skirt's
    colour. Returns the vertices to keep."""
    hz0, hem = skirt[2], skirt[4]
    gi_ = {g.index for g in body.vertex_groups if g.name == "Hips"
           or g.name.endswith(("UpLeg", "Leg", "Foot", "ToeBase"))}
    bones_ = {g.index for g in body.vertex_groups if g.name in rig.data.bones}
    under = np.array([use[v.index] and sum(x.weight for x in v.groups if x.group in gi_) >      # (they don't add up to 1:
                      0.5 * sum(x.weight for x in v.groups if x.group in bones_) for v in body.data.vertices])   # 0.4 on the feet)
    to_floor = hem < skirt[3] + 0.05
    # not the hips themselves, where the cloth is fitted, nor the ankles in their boots
    under &= cur[:, 2] < hz0 - 0.1
    if not to_floor:
        ankle = max((rig.matrix_world @ rig.data.bones[b].head_local).z for b in ("LeftFoot", "RightFoot"))
        under &= cur[:, 2] > (hem + ankle) / 2
        for i in np.where(under & (cur[:, 2] < hem - 0.02))[0]:
            if obvh.find_nearest(Vector(cur[i]), 0.03)[0] is not None:
                under[i] = False
    # how far in: a clearance of 2.5 cm, at most 2 cm (less where the leg is thin)
    ids = np.where(under)[0]
    ROOM, MOST = 0.025, 0.02      # (more where the cloth is pulled in under the skin)
    inn = np.zeros(len(cur))
    skinb = BVHTree.FromPolygons([Vector(c) for c in cur], [list(p.vertices) for p in body.data.polygons
                                                            if all(use[i] for i in p.vertices)])
    for i in ids:
        n = Vector(bn[i])
        hit = obvh.ray_cast(Vector(cur[i]) - n * 0.01, n, ROOM + 0.01)
        if hit[0] is not None:
            thick = skinb.ray_cast(Vector(cur[i]) - n * 0.004, -n, 0.4)[3] or 0.02
            inn[i] = min(ROOM + 0.01 - hit[3], MOST, 0.2 * thick)
        hit = obvh.ray_cast(Vector(cur[i]), -n, 0.04)
        if hit[0] is not None and hit[1].dot(n) > 0.3:
            inn[i] = hit[3] + 0.01
    ed = np.zeros(len(body.data.edges) * 2, int)
    body.data.edges.foreach_get("vertices", ed)
    ed = ed.reshape(-1, 2)
    ed = ed[under[ed].all(1)]
    num = np.maximum(np.bincount(ed.ravel(), minlength=len(cur)), 1)
    least = np.where(inn > MOST, inn, 0)
    for k in range(12):     # spread, then smoothed: no dents
        nb = np.zeros(len(cur))
        if k < 3:
            np.maximum.at(nb, ed[:, 0], inn[ed[:, 1]])
            np.maximum.at(nb, ed[:, 1], inn[ed[:, 0]])
            inn = np.maximum(inn, 0.9 * nb)
        else:
            np.add.at(nb, ed[:, 0], inn[ed[:, 1]])
            np.add.at(nb, ed[:, 1], inn[ed[:, 0]])
            inn = np.where(under, np.maximum((inn + nb / num) / 2, least), 0)
    # (below the hem the leg is on show: its own shape)
    inn *= 1 if to_floor else np.clip((cur[:, 2] - hem) / 0.08, 0, 1)
    D = -(bn * inn[:, None])
    # toes that reach out past a gown's hem: a shorter foot (nothing of it shows but from below)
    for side in ("Left", "Right") if to_floor else ():
        fg = {g.index for g in body.vertex_groups if g.name in (side + "Foot", side + "ToeBase")}
        ft = np.array([v.index for v in body.data.vertices if under[v.index] and any(x.group in fg and x.weight > 0.05 for x in v.groups)], int)
        if not len(ft):
            continue
        an = rig.matrix_world @ rig.data.bones[side + "Foot"].head_local
        for k in (1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4):
            Q = cur[ft] + D[ft]
            Q[:, :2] = np.array(an[:2]) + (Q[:, :2] - np.array(an[:2])) * np.array((math.sqrt(k), k))
            out_ = 0
            for q in Q[::3]:     # cloth in front of it, whichever way one looks (straight on, from the side, down)
                r_ = Vector((q[0] - skirt[0], q[1] - skirt[1], 0)).normalized()
                o_ = Vector((q[0], q[1], max(q[2], skirt[3] + 0.015)))
                ways = [r_] + [w_ for w_ in (Vector((0, -1, 0)), Vector((0, 1, 0)), Vector((1, 0, 0)), Vector((-1, 0, 0))) if w_.dot(r_) > 0.4]
                out_ += any(obvh.ray_cast(o_ + d_ * 0.004, (d_ + Vector((0, 0, up_))).normalized(), 0.7)[0] is None
                            for d_ in ways for up_ in (0, 0.35))
            if out_ <= 0.01 * len(Q[::3]):
                break
        w = np.clip((an.z + 0.06 - cur[ft, 2]) / 0.06, 0, 1)[:, None]     # eased in up the ankle
        D[ft] += (Q - cur[ft] - D[ft]) * w
        if k < 1:
            log(f"outfit: {side.lower()} foot at x{k} under the gown")
    D = D @ np.array(body.matrix_world.inverted().to_3x3()).T
    for blk in (list(body.data.shape_keys.key_blocks) if body.data.shape_keys else [body.data]):
        data = blk.data if body.data.shape_keys else blk.vertices
        co = np.zeros(len(cur) * 3)
        data.foreach_get("co", co)
        data.foreach_set("co", co + D.ravel())
    if body.data.shape_keys:
        co = np.zeros(len(cur) * 3)
        body.data.vertices.foreach_get("co", co)
        body.data.vertices.foreach_set("co", co + D.ravel())
    body.data.update()
    # the shorts
    sk = np.zeros(len(me.vertices), np.int32)
    me.attributes["m3d_skirt"].data.foreach_get("value", sk)
    uvl, (H, W) = me.uv_layers.active.data, px.shape[:2]
    cols = []
    for p in list(me.polygons)[::7]:
        if sk[list(p.vertices)].all():
            u, v = np.mean([uvl[i].uv[:] for i in p.loop_indices], 0)
            cols.append(px[min(H - 1, max(0, int(v * H))), min(W - 1, max(0, int(u * W))), :3])
    col = np.median(cols, 0) if cols else np.array((0.1, 0.1, 0.1))
    knee = min((rig.matrix_world @ rig.data.bones[b].head_local).z for b in ("LeftLeg", "RightLeg"))
    leg = knee + 0.5 * (hz0 - knee)
    mat = bpy.data.materials.new(f"{NAME}-shorts")
    mat.use_nodes = True
    px_ = np.ones((8, 8, 4), np.float32)
    px_[..., :3] = col * 0.8
    mat["m3d_plain"] = True
    plain_material(mat, new_image(f"{NAME}-shorts", px_), rough=0.8, spec=0.2)
    body.data.materials.append(mat)
    mi, n_ = len(body.data.materials) - 1, 0
    for p in body.data.polygons:
        vs = list(p.vertices)
        if under[vs].any() and cur[vs, 2].mean() > leg:
            p.material_index = mi
            n_ += 1
    at = body.data.attributes.new("m3d_under", "INT", "POINT")      # for add_skirt_bones
    at.data.foreach_set("value", under.astype(np.int32))
    log(f"outfit: legs kept under the skirt ({len(ids):,} vertices, drawn in up to {inn.max() * 100:.1f} cm), "
        f"shorts from {leg:.2f} m up ({n_:,} faces)")
    return under


def fit_outfit(path):
    """The concept's own clothes, from a rigged TRELLIS model of the same picture (make3d's
    usual path): its skeleton has the same Mixamo bones, so each bone is moved onto the
    template body's (position, direction, length) and its skin weights carry the mesh along.
    Then everything that is skin (by colour, lying on the body) or head and hair is dropped,
    what's left is pushed just outside the body, the body under it is removed, and it takes
    the body's skin weights. Returns the outfit object, or None."""
    with bpy.data.libraries.load(path) as (src, dst):
        dst.objects = list(src.objects)
    objs = [o for o in dst.objects if o is not None]
    t_rig = next((o for o in objs if o.type == "ARMATURE"), None)
    t_mesh = next((o for o in objs if o.type == "MESH" and o.find_armature() is t_rig), None)
    if not t_rig or not t_mesh:
        log("outfit skipped: no rigged mesh in " + os.path.basename(path))
        return None
    for o in objs:
        if o not in (t_rig, t_mesh):
            bpy.data.objects.remove(o, do_unlink=True)
    scene.collection.objects.link(t_rig)
    scene.collection.objects.link(t_mesh)
    me = t_mesh.data
    img = None
    for s_ in t_mesh.material_slots:
        if s_.material and s_.material.node_tree:
            for n in s_.material.node_tree.nodes:
                if n.type == "TEX_IMAGE" and n.image and n.image.colorspace_settings.name == "sRGB":
                    img = n.image
    if img is None:
        log("outfit skipped: the TRELLIS model has no colour texture")
        bpy.data.objects.remove(t_mesh, do_unlink=True)
        bpy.data.objects.remove(t_rig, do_unlink=True)
        return None
    px = pixels(img)
    H, W = px.shape[:2]
    uvl = me.uv_layers.active.data
    P = me.polygons
    nP = len(P)
    col = np.zeros((nP, 3))
    spot_uv = np.zeros((nP, 2))
    for p in P:
        u = sum(uvl[i].uv[0] for i in p.loop_indices) / p.loop_total
        v = sum(uvl[i].uv[1] for i in p.loop_indices) / p.loop_total
        spot_uv[p.index] = (u, v)
        col[p.index] = px[min(H - 1, max(0, int(v * H))), min(W - 1, max(0, int(u * W))), :3]
    sleeves, tone = off_arms(t_mesh, t_rig, rgb_to_lab(col))
    # --- 1. bone by bone onto the template skeleton (linear blend skinning with its weights)
    slim = slimming(t_mesh, t_rig, 1.4 if sleeves else 1.15)
    Mb = {}
    for b in t_rig.data.bones:
        hb = rig.data.bones.get(b.name)
        if not hb:
            continue
        h1, t1 = t_rig.matrix_world @ b.head_local, t_rig.matrix_world @ b.tail_local
        h2, t2 = rig.matrix_world @ hb.head_local, rig.matrix_world @ hb.tail_local
        d1, d2 = (t1 - h1), (t2 - h2)
        if d1.length < 1e-6 or d2.length < 1e-6:
            continue
        R = np.array(d1.normalized().rotation_difference(d2.normalized()).to_matrix())
        k = min(1.6, max(0.6, d2.length / d1.length))
        u = np.array(d2.normalized()[:])
        kp = slim.get(b.name, 1.0)
        A = (kp * np.eye(3) + (k - kp) * np.outer(u, u)) @ R     # rotate, stretch along the bone, take in across it
        Mb[b.name] = (A, np.array(h1[:]), np.array(h2[:]))
    me = t_mesh.data
    V = np.array([(t_mesh.matrix_world @ v.co)[:] for v in me.vertices])
    # Depth: MakeHuman's spine runs near the back, rig.py's through the middle, so joint on joint
    # puts the clothes centimetres behind the body. Each bone goes by the middle of what's around
    # it instead, front to back (looking past TRELLIS's hair).
    raw_bvh = BVHTree.FromPolygons([Vector(c) for c in V], [p.vertices[:] for p in P])
    cur0 = world_verts(body)
    skin0 = set(int(i) for i in body_only_vertices())
    skin_bvh = BVHTree.FromPolygons([Vector(c) for c in cur0], [p.vertices[:] for p in body.data.polygons
                                                                if all(i in skin0 for i in p.vertices)])
    lab0 = rgb_to_lab(col)
    pz = np.array([V[p.vertices[0], 2] for p in P])
    hairs = [rgb_to_lab(hexrgb(SPEC.get("hair_color"), (0.3, 0.2, 0.1))[None])[0],
             np.median(lab0[pz > np.quantile(V[:, 2], 0.995)], 0)]
    hairy = np.min([np.linalg.norm(lab0 - h_, axis=1) for h_ in hairs], 0)
    high = pz > V[:, 2].min() + 0.55 * np.ptp(V[:, 2])     # (black boots aren't black hair)
    maybe_hair = high & (hairy < 22)
    hairy = high & (hairy < 16)

    def middle(tree, x, z, skip=None):
        ys = []
        for s_ in (-1, 1):
            o_ = Vector((x, 5.0 * s_, z))
            for _ in range(12):
                hit = tree.ray_cast(o_, Vector((0, -s_, 0)), 10)
                if hit[0] is None:
                    return None
                if skip is None or not skip[hit[2]]:
                    break
                o_ = hit[0] + Vector((0, -s_ * 1e-4, 0))
            ys.append(hit[0].y)
        return sum(ys) / 2 if ys[0] < ys[1] else None

    def off_middle(tree, a_, b_, skip=None):   # from the middle of a bone to the middle of the body
        ds = [m_ - q.y for q in (a_ + (b_ - a_) * f_ for f_ in (0.2, 0.35, 0.5, 0.65, 0.8))
              if (m_ := middle(tree, q.x, q.z, skip)) is not None]
        return float(np.median(ds)) if len(ds) >= 3 else None
    shifts = {}
    for n_, (A_, h1_, h2_) in list(Mb.items()):
        if n_ == "Head" or any(k in n_ for k in ("Hand", "Foot", "Toe")):
            continue
        tb1, hb1 = t_rig.data.bones[n_], rig.data.bones[n_]
        o1 = off_middle(raw_bvh, t_rig.matrix_world @ tb1.head_local, t_rig.matrix_world @ tb1.tail_local, hairy)
        o2 = off_middle(skin_bvh, rig.matrix_world @ hb1.head_local, rig.matrix_world @ hb1.tail_local)
        if o1 is not None and o2 is not None and abs(o2 - o1) < 0.2:
            shifts[n_] = o2 - slim.get(n_, 1.0) * o1
    for n_ in [n for n in Mb if n.startswith("Left")]:   # both sides alike (a hand or a fold can fool one)
        m_ = "Right" + n_[4:]
        two = [shifts[q] for q in (n_, m_) if q in shifts]
        if two and m_ in Mb:
            shifts[n_] = shifts[m_] = sum(two) / len(two)
    chain = [n for n in ("Hips", "Spine", "Spine1", "Spine2") if n in Mb]
    got = [n for n in chain if n in shifts]
    if got:   # the trunk bends smoothly: fill the gaps, even out
        x_ = np.interp(range(len(chain)), [chain.index(n) for n in got], [shifts[n] for n in got])
        x3 = np.convolve(np.pad(x_, 1, mode="edge"), (0.25, 0.5, 0.25), "valid")
        shifts.update({n: float(v) for n, v in zip(chain, x3)})
    for n_, d_ in shifts.items():
        A_, h1_, h2_ = Mb[n_]
        Mb[n_] = (A_, h1_, h2_ + np.array((0, d_, 0)))
    # legs: the shift changes from hip to knee to ankle, and the foot goes with the ankle
    leg_at = {}
    for side in ("Left", "Right"):
        if not all(side + q in Mb for q in ("UpLeg", "Leg")):
            continue
        for q, bn_, t_ in (("hip", "UpLeg", 0.3), ("knee", "UpLeg", 0.95), ("knee", "Leg", 0.1), ("ankle", "Leg", 0.9)):
            pts = []
            for tree, arm_, sk_ in ((raw_bvh, t_rig, hairy), (skin_bvh, rig, None)):
                b_ = arm_.data.bones[side + bn_]
                a_, c_ = arm_.matrix_world @ b_.head_local, arm_.matrix_world @ b_.tail_local
                p_ = a_ + (c_ - a_) * t_
                m_ = middle(tree, p_.x, p_.z, sk_)
                pts.append(None if m_ is None else m_ - p_.y)
            if None not in pts and abs(pts[1] - pts[0]) < 0.35:
                leg_at.setdefault(q, []).append(pts[1] - slim.get(side + bn_, 1.0) * pts[0])
    if "ankle" in leg_at:
        leg_at.setdefault("hip", [shifts.get("Hips", 0)])
        leg_at.setdefault("knee", [(np.median(leg_at["hip"]) + np.median(leg_at["ankle"])) / 2])
        leg_at = {q: float(np.median(d_)) for q, d_ in leg_at.items()}
        for side in ("Left", "Right"):
            for bn_, q0, q1 in (("UpLeg", "hip", "knee"), ("Leg", "knee", "ankle")):
                A_, h1_, h2_ = Mb[side + bn_]
                b_ = t_rig.data.bones[side + bn_]
                ax = np.array((t_rig.matrix_world @ b_.tail_local - t_rig.matrix_world @ b_.head_local)[:])
                lean = np.outer((0, leg_at[q1] - leg_at[q0], 0), ax / max(ax @ ax, 1e-9))
                Mb[side + bn_] = (A_ + lean, h1_, h2_ - np.array((0, shifts.get(side + bn_, 0), 0)) + np.array((0, leg_at[q0], 0)))
                shifts[side + bn_] = leg_at[q0]
        shifts["ankles"] = leg_at["ankle"]
    log("outfit: moved front to back (cm): " + ", ".join(f"{n_} {d_ * 100:+.1f}" for n_, d_ in shifts.items()))
    # The head is nearly rigid: map it by the eyes (rig.py's joints file has TRELLIS's, from its
    # front render) onto the template's eyeballs, with one uniform scale. Stretching it along
    # the Head bone puts hair and hats too high, too low or off to the side.
    jpath = os.path.join(os.path.dirname(path), os.path.splitext(os.path.basename(path))[0] + "-joints.json")
    if os.path.isfile(jpath) and eyes_obj and "Head" in Mb:
        try:
            J = json.load(open(jpath))["body"]
            lo_, hi_ = V.min(0), V.max(0)
            S_ = max(hi_[0] - lo_[0], hi_[2] - lo_[2]) * 1.1
            cx_, cz_ = (lo_[0] + hi_[0]) / 2, (lo_[2] + hi_[2]) / 2
            te = [np.array((cx_ + (J[k][0] - 0.5) * S_, 0.0, cz_ + (0.5 - J[k][1]) * S_)) for k in ("l_eye", "r_eye")]
            tb = BVHTree.FromPolygons([Vector(c) for c in V], [p.vertices[:] for p in me.polygons])
            for e_ in te:
                hit = tb.ray_cast(Vector((e_[0], lo_[1] - 1, e_[2])), Vector((0, 1, 0)))
                e_[1] = hit[0].y + 0.012 if hit[0] is not None else (lo_[1] + hi_[1]) / 2
            E_ = world_verts(eyes_obj)
            me_ = [E_[E_[:, 0] > 0].mean(0), E_[E_[:, 0] < 0].mean(0)]
            k_ = np.linalg.norm(me_[0] - me_[1]) / max(np.linalg.norm(te[0] - te[1]), 1e-4)
            if 0.5 < k_ < 2.0:
                Mb["Head"] = (np.eye(3) * k_, (te[0] + te[1]) / 2, (me_[0] + me_[1]) / 2)
                log(f"outfit: head matched by the eyes (scale {k_:.2f})")
        except (KeyError, ValueError, IndexError) as e:
            log(f"outfit: head kept on its bone ({e})")
    # Feet: from ankle to ankle, turned the way the template's point but never tilted (TRELLIS's
    # foot bones slope by the heel, and tilted a boot off its sole), with the sole on the floor.
    tz_, hz_ = V[:, 2].min(), world_verts(body)[:, 2].min()
    for side in ("Left", "Right"):
        if side + "Foot" not in Mb or side + "UpLeg" not in Mb:
            continue
        f1, f2 = t_rig.data.bones[side + "Foot"], rig.data.bones[side + "Foot"]
        d1 = t_rig.matrix_world @ f1.tail_local - t_rig.matrix_world @ f1.head_local
        d2 = rig.matrix_world @ f2.tail_local - rig.matrix_world @ f2.head_local
        yaw = math.atan2(d2.y, d2.x) - math.atan2(d1.y, d1.x)
        h1, h2 = Mb[side + "Foot"][1:]
        k = (Mb[side + "UpLeg"][2][2] - hz_) / max(Mb[side + "UpLeg"][1][2] - tz_, 1e-3)   # by leg length
        h2 = h2 + np.array((0, shifts.get("ankles", 0), 0))
        A = np.diag((k, k, (h2[2] - hz_ - 0.003) / max(h1[2] - tz_, 1e-3))) @ np.array(Matrix.Rotation(yaw, 3, "Z"))
        Mb[side + "Foot"] = (A, h1, h2)
        if side + "ToeBase" in Mb:
            Mb[side + "ToeBase"] = (A, h1, h2)
    acc, wsum = np.zeros_like(V), np.zeros(len(V))
    gname = {g.index: g.name for g in t_mesh.vertex_groups}
    for v in me.vertices:
        for g in v.groups:
            m = Mb.get(gname.get(g.group))
            if m is None or g.weight <= 0:
                continue
            A, h1, h2 = m
            acc[v.index] += g.weight * ((V[v.index] - h1) @ A.T + h2)
            wsum[v.index] += g.weight
    hips = Mb.get("Hips")
    none = wsum < 1e-6
    if hips is not None and none.any():
        A, h1, h2 = hips
        acc[none] = (V[none] - h1) @ A.T + h2
        wsum[none] = 1
    V2 = acc / wsum[:, None]
    # clothes hang from the shoulders: a figure with high shoulders leaves them floating above
    # the template's, so what's above the chest is lowered onto them
    on_shoulders = False
    sb_ = {n: rig.data.bones.get(n) for n in ("Spine2", "LeftArm", "RightArm")}
    if all(sb_.values()):
        z0_ = (rig.matrix_world @ sb_["Spine2"].head_local).z - 0.05
        plain = (np.linalg.norm((lab0 - tone) * (0.7, 1, 1), axis=1) >= 18) & ~maybe_hair
        mt = BVHTree.FromPolygons([Vector(c) for c in V2], [p.vertices[:] for p in P])
        tops, tries = [], 0
        down = Vector((0, 0, -1))
        for side in ("LeftArm", "RightArm"):
            j_ = rig.matrix_world @ sb_[side].head_local
            for f_ in (0.6, 0.75):
                for dy in (-0.04, 0, 0.04):
                    o_ = Vector((j_.x * f_, j_.y + dy, 3.0))
                    c_, b_ = mt.ray_cast(o_, down, 3.0), skin_bvh.ray_cast(o_, down, 3.0)
                    tries += 1
                    # (bare shoulders: nothing hangs from them)
                    if c_[0] is not None and b_[0] is not None and plain[c_[2]] and min(c_[0].z, b_[0].z) > z0_ + 0.05:
                        tops.append((b_[0].z + 0.012 - z0_) / (c_[0].z - z0_))
        log(f"outfit: cloth on the shoulders at {len(tops)} of {tries} spots" + (f", x{np.median(tops):.2f}" if tops else ""))
        tops = tops if len(tops) > 0.4 * tries else []
        on_shoulders = bool(tops) and not sleeves
        s_ = float(np.median(tops)) if tops else 1.0
        if 0.5 < s_ < 0.95:
            up_ = np.clip((V2[:, 2] - z0_) / 0.05, 0, 1) * np.maximum(V2[:, 2] - z0_, 0)
            tw = np.zeros(len(V2))
            for v in me.vertices:
                tw[v.index] = sum(g.weight for g in v.groups if gname.get(g.group, "").startswith(("Spine", "Neck", "LeftSh", "RightSh")))
            V2[:, 2] -= up_ * (1 - s_) * np.clip(tw / wsum, 0, 1)
            log(f"outfit: lowered onto the shoulders (x{s_:.2f} above the chest)")
    # --- 1b. on TRELLIS's own undistorted mesh: which faces can be seen from outside, and is
    # there a skirt. (After the mapping, layers a few mm apart cross and neither can be told.)
    raw_h = max(V[:, 2].max() - V[:, 2].min(), 1e-6)
    sky = [Vector((math.cos(a_) * math.cos(e_), math.sin(a_) * math.cos(e_), math.sin(e_)))
           for e_ in (0.0, 0.45, -0.2) for a_ in np.linspace(0, 2 * math.pi, 12, endpoint=False) + e_]
    seen_out = np.zeros(len(me.polygons), bool)
    seen_level = np.zeros(len(me.polygons), bool)     # ...without looking up from below
    for p in me.polygons:
        c_, n_ = p.center, p.normal
        c_, n_ = t_mesh.matrix_world @ c_, (t_mesh.matrix_world.to_3x3() @ n_).normalized()
        free = 0
        for d_ in sky:   # (from whichever side of the face the ray leaves: some patches are flipped)
            o_ = c_ + n_ * (0.0008 * raw_h if d_.dot(n_) > 0 else -0.0008 * raw_h)
            if raw_bvh.ray_cast(o_, d_, 2 * raw_h)[0] is None:
                free += 1
                seen_level[p.index] |= d_.z >= 0
                if free == 2:
                    seen_out[p.index] = True
                    break
    skirt = None
    is_skirt = np.zeros(len(V), bool)

    def add_soles(z):   # shoe soles are seen from below (a skirt's lining would be too: only at the feet)
        for p in me.polygons:
            c_ = t_mesh.matrix_world @ p.center
            if not seen_out[p.index] and c_.z < z:
                n_ = (t_mesh.matrix_world.to_3x3() @ p.normal).normalized()
                o_ = c_ + n_ * (-0.0008 if n_.z > 0 else 0.0008) * raw_h
                seen_out[p.index] = raw_bvh.ray_cast(o_, Vector((0, 0, -1)), raw_h)[0] is None
    ankle = {}
    tb_, hb_ = t_rig.data.bones, rig.data.bones
    TW, HW = t_rig.matrix_world, rig.matrix_world
    if all(n in tb_ and n in hb_ for n in ("LeftUpLeg", "RightUpLeg", "LeftLeg", "RightLeg", "LeftFoot", "RightFoot")):
        jt = {n: TW @ tb_[n].head_local for n in ("LeftUpLeg", "RightUpLeg", "LeftLeg", "RightLeg", "LeftFoot", "RightFoot")}
        jh = {n: HW @ hb_[n].head_local for n in jt}
        body_z0 = world_verts(body)[:, 2].min()
        ankle = {"Left": jh["LeftFoot"].z, "Right": jh["RightFoot"].z}
        tcx, tcy, tz0 = ((jt["LeftUpLeg"][k] + jt["RightUpLeg"][k]) / 2 for k in range(3))
        hcx, hcy, hz0 = ((jh["LeftUpLeg"][k] + jh["RightUpLeg"][k]) / 2 for k in range(3))
        hcy += shifts.get("Hips", 0)      # (with the waist of whatever is worn over it)
        tk = (jt["LeftLeg"].z + jt["RightLeg"].z) / 2
        tfl = V[:, 2].min()

        def closed(z):   # cloth in front of the gap between the legs, and behind it
            return all(raw_bvh.ray_cast(Vector((tcx + dx * raw_h, tcy - s_ * raw_h, z)), Vector((0, s_, 0)), raw_h)[0]
                       is not None for dx in (-0.006, 0, 0.006) for s_ in (1, -1))
        if np.mean([closed(tk + dz * raw_h) for dz in (-0.02, -0.01, 0, 0.01, 0.02)]) > 0.7:
            zhem = tk
            while zhem > tfl + 0.012 * raw_h and closed(zhem - 0.005 * raw_h):
                zhem -= 0.005 * raw_h
            to_floor = zhem - tfl < 0.05 * raw_h
            zcut = -1e9 if to_floor else zhem - 0.035 * raw_h
            legw = np.zeros(len(V))     # only what TRELLIS hung on the hips and legs (not hands)
            LEGB = {"Hips"} | {a_ + b_ for a_ in ("Left", "Right") for b_ in ("UpLeg", "Leg", "Foot", "ToeBase")}
            for v in me.vertices:
                legw[v.index] = sum(g.weight for g in v.groups if gname.get(g.group) in LEGB)
            legw /= np.maximum(wsum, 1e-6)
            # The skirt moves as one piece from the hips, to the template's height and hip width:
            # TRELLIS's leg weights on it are patchy and crossed, and would fold it up.
            kz = (hz0 - body_z0) / max(tz0 - tfl, 1e-3)
            kx = min(1.5, max(0.7, abs(jh["LeftUpLeg"].x - jh["RightUpLeg"].x) /
                              max(abs(jt["LeftUpLeg"].x - jt["RightUpLeg"].x), 1e-3)))
            Vs = np.stack(((V[:, 0] - tcx) * kx + hcx, (V[:, 1] - tcy) * kx + hcy, (V[:, 2] - tz0) * kz + hz0), 1)
            r_ = np.clip((tz0 - V[:, 2]) * kz / 0.2, 0, 1)
            r_ = r_ * r_ * (3 - 2 * r_) * np.clip((legw - 0.4) / 0.3, 0, 1) * (V[:, 2] > zcut)
            V2 = V2 * (1 - r_[:, None]) + Vs * r_[:, None]
            is_skirt = (r_ > 0) & (V[:, 2] > zcut)
            skirt = (hcx, hcy, hz0, body_z0, (zhem - tz0) * kz + hz0)
            for p in me.polygons:   # its lining shows only from under the hem
                if seen_out[p.index] and not seen_level[p.index] and is_skirt[list(p.vertices)].all():
                    seen_out[p.index] = False
            log(f"outfit: a skirt, moved as one piece (width x{kx:.2f}, height x{kz:.2f}), hem at {skirt[4]:.2f} m")
    if ankle and not (skirt and skirt[4] < min(ankle.values())):
        add_soles(min(jt["LeftFoot"].z, jt["RightFoot"].z))
    me.vertices.foreach_set("co", V2.ravel())
    t_mesh.parent = None
    t_mesh.matrix_world = Matrix()   # V2 is in world space
    me.update()
    bpy.data.objects.remove(t_rig, do_unlink=True)
    for m in list(t_mesh.modifiers):
        t_mesh.modifiers.remove(m)
    # (its vertex groups stay: rig.py's weights for this very mesh, with the same bone names)

    cur = world_verts(body)
    skin_v = np.zeros(len(cur), bool)
    skin_v[body_only_vertices()] = True
    if skirt:
        # room for the legs and feet: the skirt is scaled out from its middle, by a factor that
        # changes smoothly with height and direction, so its folds and layers keep their order
        hcx, hcy, hz0, hfl, hem = skirt
        gi_ = {g.index for g in body.vertex_groups if g.name.startswith(("Left", "Right"))
               and g.name.endswith(("UpLeg", "Leg", "Foot", "ToeBase"))}
        lv = np.array([skin_v[v.index] and any(x.group in gi_ and x.weight > 0.3 for x in v.groups)
                       for v in body.data.vertices])
        NA, DZ = 36, 0.03
        nz = int((hz0 - hfl) / DZ) + 1

        def polar(Q):
            th = (np.arctan2(Q[:, 1] - hcy, Q[:, 0] - hcx) % (2 * math.pi)) / (2 * math.pi) * NA
            return th, np.clip((Q[:, 2] - hfl) / DZ, 0, nz - 1), np.hypot(Q[:, 0] - hcx, Q[:, 1] - hcy)
        need = np.zeros((nz, NA))
        L = cur[lv & (cur[:, 2] < hz0 - 0.1) & (cur[:, 2] > max(hem - 0.03, hfl + 0.08))]   # (a long hem drapes over the toes)
        th, zi, rr = polar(L)
        np.maximum.at(need, (zi.astype(int), th.astype(int) % NA), rr + 0.02)
        need = np.maximum.reduce([np.roll(need, k_, 1) for k_ in (-1, 0, 1)])
        have = np.full((nz, NA), 9.0)      # the cloth's outside, seen from all round at each height
        sb = BVHTree.FromPolygons([Vector(c) for c in V2], [p.vertices[:] for p in me.polygons
                                                            if seen_out[p.index] and is_skirt[list(p.vertices)].all()])
        for zi_ in range(nz):
            for ai in range(NA):
                a_ = (ai + 0.5) / NA * 2 * math.pi
                d_ = Vector((math.cos(a_), math.sin(a_), 0))
                mid_ = Vector((hcx, hcy, hfl + (zi_ + 0.5) * DZ))
                hit = sb.ray_cast(mid_ + d_ * 1.5, -d_, 1.5)[0]
                if hit is not None:
                    have[zi_, ai] = max((hit - mid_).length, 0.03)
        for zi_ in range(nz - 2, -1, -1):   # (below the hem's lowest edge: as just above it)
            have[zi_] = np.where(have[zi_] > 8, have[zi_ + 1], have[zi_])
        # (gaps, where TRELLIS's hands touched the cloth, let a ray through to a fold inside)
        med = np.median([np.roll(have, k_, 1) for k_ in range(-4, 5)], 0)
        have = np.maximum(have, 0.85 * med)
        F = np.clip(need / have, 1, 2.2)
        # from nothing at the hips, where the cloth is only lifted off the skin (step 3)
        F = 1 + (F - 1) * np.clip((hz0 - 0.12 - (hfl + (np.arange(nz) + 0.5) * DZ)) / 0.25, 0, 1)[:, None]
        up = lambda M, k_: np.vstack([M[min(nz - 1, max(0, i + k_))][None] for i in range(nz)])
        for _ in range(2):
            F = np.maximum.reduce([np.roll(F, k_, 1) for k_ in (-1, 0, 1)] + [up(F, -1), up(F, 1)])
        for _ in range(4):
            F = (np.roll(F, 1, 1) + 2 * F + np.roll(F, -1, 1)) / 4
            F = (up(F, -1) + 2 * F + up(F, 1)) / 4
        F = np.maximum.accumulate(F[::-1], 0)[::-1]     # never in again on the way down: cloth hangs, it doesn't balloon
        idx = np.where(is_skirt)[0]
        th, zi, rr = polar(V2[idx])
        a0, z0_ = np.floor(th).astype(int), np.floor(zi).astype(int)
        fa, fz = th - a0, zi - z0_
        z1_ = np.minimum(z0_ + 1, nz - 1)
        f_ = ((F[z0_, a0 % NA] * (1 - fa) + F[z0_, (a0 + 1) % NA] * fa) * (1 - fz)
              + (F[z1_, a0 % NA] * (1 - fa) + F[z1_, (a0 + 1) % NA] * fa) * fz)
        V2[idx, 0] = hcx + (V2[idx, 0] - hcx) * f_
        V2[idx, 1] = hcy + (V2[idx, 1] - hcy) * f_
        me.vertices.foreach_set("co", V2.ravel())
        me.update()
        log(f"outfit: skirt let out for the legs, up to x{f_.max():.2f}")
    at = me.attributes.new("m3d_skirt", "INT", "POINT")   # survives the deletions, for the skirt bones
    at.data.foreach_set("value", is_skirt.astype(np.int32))

    # --- 2. what is outfit: colour unlike skin or hair, or standing off the body; below the neck
    bpolys = [list(p.vertices) for p in body.data.polygons if all(skin_v[i] for i in p.vertices)]
    bvh = BVHTree.FromPolygons([Vector(c) for c in cur], bpolys)
    P = me.polygons
    cen = np.array([V2[list(p.vertices)].mean(0) for p in P])
    P_verts = [p.vertices[:] for p in P]     # (the faces before any are deleted)
    dist = np.zeros(nP)
    for i, c in enumerate(cen):
        loc, nrm, _, d = bvh.find_nearest(Vector(c))
        dist[i] = d if loc is not None and (Vector(c) - loc).dot(nrm) > 0 else -(d or 0)
    neck = rig.data.bones.get("Neck")
    neck_z = (rig.matrix_world @ neck.head_local).z if neck else cen[:, 2].max()
    lab = rgb_to_lab(col)
    # TRELLIS's own skin colour: its faces lying on the template's skin around the hands and face
    near = (np.abs(dist) < 0.012)
    hand = np.zeros(nP, bool)
    for hn in ("LeftHand", "RightHand"):
        hb = rig.data.bones.get(hn)
        if hb:
            hand |= np.linalg.norm(cen - np.array((rig.matrix_world @ hb.head_local)[:]), axis=1) < 0.08
    want = rgb_to_lab(hexrgb(SPEC.get("skin_color"), (0.85, 0.68, 0.58))[None])[0]
    # by TRELLIS's own weights: its hands, and its face; whichever is closer to the skin wanted
    # (the hands may wear gloves, the face a beard)
    gn_ = {g.index: g.name for g in t_mesh.vertex_groups}
    hw, fw = np.zeros(len(V2)), np.zeros(len(V2))
    for v in me.vertices:
        for g in v.groups:
            n_ = gn_.get(g.group, "")
            if "Hand" in n_:
                hw[v.index] += g.weight
            elif n_ == "Head":
                fw[v.index] += g.weight
    hf = np.array([hw[list(p.vertices)].min() > 0.6 for p in P])
    ff = np.array([fw[list(p.vertices)].min() > 0.6 for p in P])
    ff &= cen[:, 1] < (np.median(cen[ff, 1]) if ff.any() else 0)
    cands = []
    for m_ in (hf, ff, near & (hand | (cen[:, 2] > neck_z + 0.08))):
        if m_.sum() > 30:
            c_ = np.median(lab[m_], 0)
            cands.append((np.linalg.norm((c_ - want) * (0.4, 1, 1)), c_, m_))
    _, skin_lab, ref = min(cands, key=lambda t: t[0]) if cands else (0, want, near & False)
    skin_labs = [skin_lab] + [c_ for e_, c_, _ in cands if e_ < 20]
    hair_lab = rgb_to_lab(hexrgb(SPEC.get("hair_color"), (0.3, 0.2, 0.1))[None])[0]
    crown = cen[:, 2] > cen[:, 2].max() - 0.05     # TRELLIS's own hair colour, from the top of its head
    dskin = np.min([np.linalg.norm((lab - c_) * (0.7, 1, 1), axis=1) for c_ in skin_labs], 0)   # (shade counts less)
    dhair = np.linalg.norm(lab - hair_lab, axis=1)
    if crown.sum() > 20:
        dhair = np.minimum(dhair, np.linalg.norm(lab - np.median(lab[crown], 0), axis=1))
    is_skin = (dskin < 16) & (dist < 0.08)   # (TRELLIS hands and arms can sit a few cm off the template's)
    # near the hands and feet, skin-coloured is skin however far off: TRELLIS's feet and hands
    # rarely line up with the template's, and a stray foot in the gown swings about in poses
    for bn_ in ("LeftFoot", "RightFoot", "LeftToeBase", "RightToeBase", "LeftHand", "RightHand"):
        b_ = rig.data.bones.get(bn_)
        if b_:
            is_skin |= (dskin < 16) & (np.linalg.norm(cen - np.array((rig.matrix_world @ b_.head_local)[:]), axis=1) < 0.2)
    # and along the legs: TRELLIS's bare shins under a skirt can sit well off the template's
    for bn_ in ("LeftUpLeg", "RightUpLeg", "LeftLeg", "RightLeg"):
        b_ = rig.data.bones.get(bn_)
        if b_:
            p0 = np.array((rig.matrix_world @ b_.head_local)[:])
            d_ = np.array((rig.matrix_world @ b_.tail_local)[:]) - p0
            t_ = np.clip(((cen - p0) @ d_) / max(d_ @ d_, 1e-9), 0, 1)
            is_skin |= (dskin < 16) & (np.linalg.norm(cen - (p0 + t_[:, None] * d_), axis=1) < 0.2)
    # and below the hips, when the clothes there are plainly not skin-coloured (so not a nude
    # skirt), anything exactly skin-coloured is TRELLIS's leg, even hanging from the hem
    if all(n in rig.data.bones for n in ("LeftUpLeg", "RightUpLeg")):
        hz_ = ((rig.matrix_world @ rig.data.bones["LeftUpLeg"].head_local).z +
               (rig.matrix_world @ rig.data.bones["RightUpLeg"].head_local).z) / 2
        below = cen[:, 2] < hz_ - 0.05
        rest_ = below & ~is_skin
        if rest_.sum() > 100 and np.median(dskin[rest_]) > 30:
            is_skin |= below & (dskin < 8)
    head_b = rig.data.bones.get("Head")   # collars and necklines reach up the neck: the head starts at the jaw
    head_z = (rig.matrix_world @ head_b.head_local).z if head_b else neck_z + 0.08
    nw = fw.copy()      # (by TRELLIS's weights too: a dwarf's shoulders are level with the jaw)
    for v in me.vertices:
        nw[v.index] += sum(g.weight for g in v.groups if gn_.get(g.group) == "Neck")
    is_head = (cen[:, 2] > head_z) & (np.array([nw[list(p.vertices)].mean() for p in P]) > 0.5)
    is_hair = (dhair < 14) & (cen[:, 2] > neck_z - 0.25)      # long hair over the shoulders
    # near the shoulders: hair falling over them
    arm_b = rig.data.bones.get("LeftArm")
    pit_z = (rig.matrix_world @ arm_b.head_local).z - 0.06 if arm_b else neck_z - 0.15
    is_hair |= (cen[:, 2] > pit_z - 0.08) & (dhair < 28)   # near the shoulders: roughly hair-coloured
    is_hair |= (cen[:, 2] > pit_z - 0.22) & (dhair < 18)   # ends of long hair down the sides of the chest
    # but not what is closer to the garment's own colour
    body_ = seen_out & ~is_skin & ~is_head & (dhair > 14) & (cen[:, 2] < pit_z) & (cen[:, 2] > pit_z - 0.4)
    dcloth = np.full(nP, 1e3)
    if body_.sum() > 100:
        dcloth = np.linalg.norm(lab - np.median(lab[body_], 0), axis=1)
        is_hair &= dhair < dcloth
    # cloth under the hair comes back into view when the hair goes
    bald = [i for i in range(nP) if not (is_hair[i] or is_head[i])]
    b_bvh = BVHTree.FromPolygons([Vector(c) for c in V], [P[i].vertices[:] for i in bald])
    again = 0
    for i in np.where(~seen_out & ~is_hair & ~is_head & ~is_skin & (dcloth < 15) & (cen[:, 2] > pit_z - 0.3))[0]:
        q_ = V[list(P[i].vertices)]
        c_ = Vector(q_.mean(0))
        n_ = Vector(np.cross(q_[1] - q_[0], q_[2] - q_[0])).normalized()
        free = 0
        for d_ in sky:
            if d_.dot(n_) > 0.1 and b_bvh.ray_cast(c_ + n_ * 0.0008 * raw_h, d_, 2 * raw_h)[0] is None:
                free += 1
        if free >= 2:
            seen_out[i] = True
            again += 1
    log(f"outfit: {again:,} faces of cloth uncovered from under the hair")
    # TRELLIS fills a gown or a coat with the legs or body it guessed underneath, and gives cloth
    # a lining: only what can be seen from outside counts
    inner = ~seen_out
    # a foot in a shoe (most of what TRELLIS made there isn't skin): the shoe keeps its own shape,
    # nothing on it is taken for skin, and the template's foot goes
    shod = {}
    for side, az in ankle.items():
        g_ = [rig.data.bones.get(side + n) for n in ("Foot", "ToeBase")]
        if not all(g_) or (skirt and skirt[4] < az):   # (under a gown to the floor there's no telling)
            continue
        fx = (rig.matrix_world @ g_[0].head_local)
        at_foot = (cen[:, 2] < az) & (np.abs(cen[:, 0] - fx.x) < 0.12) & seen_out
        if at_foot.sum() > 50 and (dskin[at_foot] >= 16).mean() > 0.6:
            shod[side] = at_foot
            is_skin &= ~at_foot
    if shod:
        log(f"outfit: shoes on {len(shod)} feet")
    # a gown to the floor with no feet showing in TRELLIS's model: none show here either
    feet_hidden = False
    if skirt and skirt[4] < skirt[3] + 0.05:
        low_ = seen_out & (cen[:, 2] < skirt[3] + 0.12)
        bare = (dskin[low_] < 16).mean() if low_.any() else 1
        feet_hidden = bool(bare < 0.03)
        log(f"outfit: a gown to the floor, {bare:.1%} skin at the hem: feet {'hidden' if feet_hidden else 'kept'}")
    hair_keep = np.zeros(nP, bool)
    if SPEC.get("hair_from_outfit"):
        # TRELLIS's hair: hair-coloured, anywhere on the head or hanging down, but never over the
        # face itself (between the brows and the chin, in front)
        E = world_verts(eyes_obj) if eyes_obj else None
        brow_z = (E[:, 2].mean() + 0.03) if E is not None else head_z + 0.12
        teeth_ = part("Teeth")
        chin_z = (np.mean([(teeth_.matrix_world @ v.co).z for v in teeth_.data.vertices]) - 0.05) if teeth_ \
            else head_z + 0.02
        hy = (rig.matrix_world @ head_b.head_local).y if head_b else 0.0
        face_zone = (np.abs(cen[:, 0]) < 0.06) & (cen[:, 2] < brow_z) & (cen[:, 2] > chin_z) & (cen[:, 1] < hy - 0.02)
        # above the brows (outside the face) TRELLIS's head is hair whatever its colour (blonde is
        # close to skin); below, long hair by colour, and never at the hands
        near_hand = np.zeros(nP, bool)
        for hn in ("LeftHand", "RightHand", "LeftForeArm", "RightForeArm"):
            hb_ = rig.data.bones.get(hn)
            if hb_:
                near_hand |= np.linalg.norm(cen - np.array((rig.matrix_world @ hb_.head_local)[:]), axis=1) < 0.15
        # (not the ears: skin-coloured, at the sides, by the template's ears)
        ears = (dskin < 16) & (np.abs(cen[:, 0]) > 0.055) & (cen[:, 2] < brow_z + 0.03)
        scalp = (cen[:, 2] > brow_z - 0.01) & ~face_zone & ~ears
        hair_keep = ~face_zone & ~near_hand & (scalp | ((dhair < 22) & (dhair < dskin - 6) & (cen[:, 2] > pit_z - 0.35)))
        is_head &= ~hair_keep
        is_hair &= ~hair_keep
        is_skin &= ~hair_keep
        log(f"outfit: keeping {int(hair_keep.sum()):,} faces of hair")
    beard = np.zeros(nP, bool)
    if SPEC.get("beard_from_outfit"):   # (the beard accessory, make_beard, is the default)
        # the beard: hair-coloured, on the front of the face below the nose, down onto the chest
        blab = rgb_to_lab(hexrgb((SPEC["beard"] or {}).get("color") or SPEC.get("hair_color"))[None])[0]
        teeth = part("Teeth")   # a moustache starts just above the mouth: the template's teeth
        nose_z = (np.mean([(teeth.matrix_world @ v.co).z for v in teeth.data.vertices]) + 0.012 if teeth
                  else head_z + 0.3 * (cen[:, 2].max() - head_z))
        head_y = (rig.matrix_world @ head_b.head_local).y if head_b else 0.0
        dbeard = np.minimum(np.linalg.norm(lab - blab, axis=1), dhair)
        beard = (dbeard < 20) & (dbeard < dskin - 6) & (cen[:, 2] < nose_z) \
            & (cen[:, 2] > neck_z - 0.25) & (cen[:, 1] < head_y)
        is_head &= ~beard
        is_hair &= ~beard
        is_skin &= ~beard   # a red beard on pink skin is still a beard
        log(f"outfit: keeping {int(beard.sum()):,} faces of beard")
    keep = ~(is_skin | is_head | is_hair | inner)
    if os.environ.get("HB_DEBUG"):
        np.savez(os.path.join(OUT, "outfit-why.npz"), cen=cen, col=col, inner=inner, skin=is_skin,
                 head=is_head, hair=is_hair, dist=dist)
    # on the arms, only the garment's own colour (a sleeve); strands lying along an arm aren't
    armw = np.zeros(len(cur))
    for g in body.vertex_groups:
        if any(k in g.name for k in ("LeftArm", "RightArm", "LeftForeArm", "RightForeArm", "LeftHand", "RightHand")):
            gi = g.index
            for v in body.data.vertices:
                for x in v.groups:
                    if x.group == gi:
                        armw[v.index] += x.weight
    torso = keep & (cen[:, 2] < pit_z) & (cen[:, 2] > pit_z - 0.5)
    cloth_lab = None
    if torso.sum() > 50:
        cloth_lab = np.median(lab[torso], 0)
        on_arm = np.zeros(nP, bool)
        for i in np.where(keep)[0]:
            loc, nrm, fi, d = bvh.find_nearest(Vector(cen[i]))
            if fi is not None and armw[bpolys[fi]].mean() > 0.5:
                on_arm[i] = True
        off_colour = np.linalg.norm(lab - cloth_lab, axis=1) > 22
        keep &= ~(on_arm & off_colour)
    log(f"outfit faces: {nP:,}; inside {int(inner.sum()):,}, skin {int(is_skin.sum()):,}, head {int(is_head.sum()):,}, hair {int(is_hair.sum()):,}; "
        f"skin ref {int(ref.sum())} faces, skin Lab {np.round(skin_lab, 1).tolist()}, hair Lab {np.round(hair_lab, 1).tolist()}")
    if os.environ.get("HB_DEBUG"):
        np.savez(os.path.join(OUT, "outfit-debug.npz"), lab=lab, dist=dist, cen=cen, dskin=dskin, dhair=dhair, col=col)
    # tidy: majority vote over neighbouring faces, twice, then drop small islands
    bm = bmesh.new()
    bm.from_mesh(me)
    bm.faces.ensure_lookup_table()
    nb = [[f2.index for e in f.edges for f2 in e.link_faces if f2 is not f] for f in bm.faces]
    for _ in range(2):
        keep = np.array([keep[i] if not nb[i] else (keep[nb[i]].mean() + keep[i]) / 2 >= 0.5 for i in range(nP)])
    # a rim of skin or hair colour along a cut edge goes with what was cut
    rim = np.where((np.minimum(dskin, dhair) < 24) & (np.minimum(dskin, dhair) < dcloth - 8) & (cen[:, 2] > pit_z - 0.18))[0]
    edgy = {}      # (by the colour at its corners too: hair bleeds into the cloth's texture)
    for i in np.where((dcloth < 1e3) & (cen[:, 2] > pit_z - 0.18) & keep)[0]:
        if nb[i] and not keep[nb[i]].all():
            stack = [i] + [j for j in nb[i] if keep[j]]
            for j in stack + [k_ for j in stack for k_ in nb[j] if keep[k_]]:
                edgy[j] = True
    cl_ = np.median(lab[body_], 0) if body_.sum() > 100 else None
    if cl_ is not None and np.linalg.norm(cl_ - hair_lab) < 40:     # (brown leather, red hair: no telling)
        cl_ = None
    for i in edgy if cl_ is not None else ():
        q_ = np.array([uvl[l_].uv[:] for l_ in P[i].loop_indices])
        q_ = np.vstack((q_, (q_ + np.roll(q_, 1, 0)) / 2))
        c_ = rgb_to_lab(np.array([px[min(H - 1, max(0, int(v * H))), min(W - 1, max(0, int(u * W))), :3] for u, v in q_]))
        dc_ = np.linalg.norm(c_ - cl_, axis=1)
        dh_ = np.linalg.norm(c_ - hair_lab, axis=1)
        if ((dh_ < dc_) & (dc_ > 25)).any():
            rim = np.append(rim, i)
    for _ in range(3):
        off_ = [i for i in rim if keep[i] and nb[i] and not keep[nb[i]].all()]
        keep[off_] = False
    keep |= beard | hair_keep   # all of the beard and hair (their hidden layers sit behind anyway)
    if SPEC.get("outfit_clothes") is False:   # only the hair from TRELLIS (library clothes)
        keep &= hair_keep
    seen = np.zeros(nP, bool)
    small = []
    total = max(1, int(keep.sum()))
    _b = rig.data.bones
    _W = rig.matrix_world
    if all(n in _b for n in ("LeftUpLeg", "RightUpLeg", "LeftLeg", "RightLeg")):
        hip_z = ((_W @ _b["LeftUpLeg"].head_local).z + (_W @ _b["RightUpLeg"].head_local).z) / 2
        knee_z = ((_W @ _b["LeftLeg"].head_local).z + (_W @ _b["RightLeg"].head_local).z) / 2
        mid_x = ((_W @ _b["LeftUpLeg"].head_local).x + (_W @ _b["RightUpLeg"].head_local).x) / 2
    else:
        hip_z = knee_z = mid_x = None
    for i in range(nP):
        if not keep[i] or seen[i]:
            continue
        stack, comp = [i], []
        seen[i] = True
        while stack:
            j = stack.pop()
            comp.append(j)
            for k_ in nb[j]:
                if keep[k_] and not seen[k_]:
                    seen[k_] = True
                    stack.append(k_)
        # specks, and loose pieces up by the shoulders (hair strands TRELLIS left on them)
        if len(comp) < 150 or (len(comp) < 0.05 * total and cen[comp, 2].mean() > pit_z and not beard[comp].any()
                                and (np.median(dhair[comp]) < 28 or np.median(dskin[comp]) < 20)):
            small += comp
        # TRELLIS's own bare legs, left loose under a skirt off the template's (skin-coloured,
        # below the hips, not hanging between the legs as a nude skirt would)
        elif (hip_z is not None and len(comp) < 0.15 * total and cen[comp, 2].mean() < hip_z
              and np.median(dskin[comp]) < 16
              and not ((np.abs(cen[comp, 0] - mid_x) < 0.03) & (np.abs(cen[comp, 2] - knee_z) < 0.06)).any()):
            small += comp
    keep[small] = False
    if beard.any():
        log(f"outfit: beard faces kept {int((keep & beard).sum())} of {int(beard.sum())} "
            f"(inside {int((inner & beard).sum())}, skin {int((is_skin & beard).sum())})")
    if os.environ.get("HB_DEBUG"):
        np.save(os.path.join(OUT, "outfit-keep.npy"), keep)
    if keep.sum() < 300:
        bm.free()
        log(f"outfit skipped: only {int(keep.sum())} faces look like clothes")
        bpy.data.objects.remove(t_mesh, do_unlink=True)
        return None
    lay = bm.faces.layers.int.new("m3d_beard")   # survives the deletions: later clean-ups leave the beard
    for i in np.where(beard | hair_keep)[0]:
        bm.faces[i][lay] = 1
    by_hair = {v.index for i in np.where((is_hair | (dhair < dcloth - 8)) & ~is_skin & ~keep & seen_out)[0] for v in bm.faces[i].verts}
    vi_ = bm.verts.layers.int.new("m3d_was")
    for v in bm.verts:
        v[vi_] = int(v.index in by_hair)
    fi_ = bm.faces.layers.int.new("m3d_face")
    for f in bm.faces:
        f[fi_] = f.index
    bmesh.ops.delete(bm, geom=[bm.faces[i] for i in np.where(~keep)[0]], context="FACES")
    mend(bm, vi_, fi_, lay, dcloth, (pit_z - 0.35, pit_z))
    bm.verts.layers.int.remove(vi_)
    bm.faces.layers.int.remove(bm.faces.layers.int["m3d_face"])
    bm.to_mesh(me)
    bm.free()

    # --- 3. just outside the body. The cloth is let out by a smooth field that lives on the body's
    # skin: how far each spot of skin has to push, spread over its surroundings. Everything near a
    # spot (a shirt, the jacket over it, a belt) moves together, so layers keep their order and
    # folds their shape. (Lifting each vertex by itself flattened them all onto the skin, crossed.)
    me.update()
    V3 = np.array([v.co[:] for v in me.vertices])
    foot_v = np.zeros(len(cur), bool)     # the template's feet inside shoes
    for side in shod:
        gi_ = {g.index for g in body.vertex_groups if g.name in (side + "Foot", side + "ToeBase")}
        foot_v |= np.array([sum(x.weight for x in v.groups if x.group in gi_) > 0.5 for v in body.data.vertices])
    if foot_v.any():
        bpolys = [q for q in bpolys if not foot_v[q].any()]
        bvh = BVHTree.FromPolygons([Vector(c) for c in cur], bpolys)
    hidden_f = np.zeros(len(cur), bool)
    if feet_hidden:
        gi_ = {g.index for g in body.vertex_groups if g.name.endswith(("Foot", "ToeBase"))}
        hidden_f = np.array([sum(x.weight for x in v.groups if x.group in gi_) > 0.05 for v in body.data.vertices])
    cloth_z = V3[:, 2].max()
    strapless = not sleeves and not on_shoulders and pit_z - 0.2 < cloth_z < pit_z + 0.05 and not (beard | hair_keep).any()
    if on_shoulders or strapless:
        V3 = draw_in(V3, cur, bvh)
    if strapless:
        V3 = hug(V3, me, bvh)
    V3, pushed = let_out(V3, me, cur, skin_v & ~foot_v & ~hidden_f, bvh)
    if skirt and hem < hfl + 0.15 and not feet_hidden:   # a hem pooled on the floor lies over the feet, not under them
        sk = np.zeros(len(V3), np.int32)
        me.attributes["m3d_skirt"].data.foreach_get("value", sk)
        n_over = 0
        for i in np.where((sk > 0) & (V3[:, 2] < hfl + 0.12))[0]:
            loc, nrm, _, d = bvh.ray_cast(Vector((V3[i, 0], V3[i, 1], hfl + 0.12)), Vector((0, 0, -1)), 0.2)
            if loc is not None and nrm.z > 0 and V3[i, 2] < loc.z + 0.022:
                V3[i, 2] = loc.z + 0.022
                n_over += 1
        log(f"outfit: hem draped over the feet at {n_over:,} vertices")
    floor_z = cur[skin_v, 2].min()   # a hem TRELLIS let pool below the feet stops at the floor
    V3[:, 2] = np.maximum(V3[:, 2], floor_z + 0.003)
    me.vertices.foreach_set("co", V3.ravel())
    me.update()
    bn0 = np.zeros((len(cur), 3))
    body.data.vertices.foreach_get("normal", bn0.ravel())
    near_top = [i for i in np.where(keep & (dcloth < 1e3) & seen_out)[0] if pit_z - 0.25 < cen[i, 2] < pit_z]
    if near_top and not sleeves:
        i_ = near_top[int(np.argmin(dcloth[near_top]))]
        if close_sides(t_mesh, cur, bn0, skin_v, spot_uv[i_]):
            me = t_mesh.data
            V3 = np.array([v.co[:] for v in me.vertices])
    if skirt and skirt[4] < skirt[3] + 0.05:    # TRELLIS closes a gown with a floor: open it again
        sk = np.zeros(len(me.vertices), np.int32)
        me.attributes["m3d_skirt"].data.foreach_get("value", sk)
        cap = [p.index for p in me.polygons if p.normal.z < -0.7 and p.center.z < floor_z + 0.04 and sk[list(p.vertices)].all()]
        if cap:
            bm = bmesh.new()
            bm.from_mesh(me)
            bm.faces.ensure_lookup_table()
            bmesh.ops.delete(bm, geom=[bm.faces[i] for i in cap], context="FACES")
            left, bits = set(bm.faces), []      # and the scraps of it
            while left:
                stack, comp = [left.pop()], []
                while stack:
                    f = stack.pop()
                    comp.append(f)
                    for f2 in {f2 for v in f.verts for f2 in v.link_faces if f2 in left}:
                        left.discard(f2)
                        stack.append(f2)
                if len(comp) < 150 and max(v.co.z for f in comp for v in f.verts) < floor_z + 0.15:
                    bits += comp
            if bits:
                bmesh.ops.delete(bm, geom=bits, context="FACES")
            bm.to_mesh(me)
            bm.free()
            V3 = np.array([v.co[:] for v in me.vertices])
            log(f"outfit: opened the gown at the bottom ({len(cap):,} faces)")
    obvh = BVHTree.FromPolygons([Vector(c) for c in V3], [p.vertices[:] for p in me.polygons])

    # --- 4. the body under it goes (kept one ring in from the outfit's edge)
    bpy.context.view_layer.update()
    bn = np.zeros((len(cur), 3))
    body.data.vertices.foreach_get("normal", bn.ravel())
    covered = np.zeros(len(cur), bool)
    dirs = [Vector(d_) for d_ in ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0))]
    for i in np.where(skin_v)[0]:
        hit = obvh.ray_cast(Vector(cur[i] + bn[i] * 0.001), Vector(bn[i]), 0.12)
        if hit[0] is not None:
            covered[i] = True
            continue
        # surrounded by the outfit (legs inside a gown or trousers, arms in sleeves)
        if all(obvh.ray_cast(Vector(cur[i]), d_, 0.4)[0] is not None for d_ in dirs):   # (an open jacket isn't)
            covered[i] = True
            continue
        # the cloth is just under the skin here (a waist pulled in): the skin goes, not the cloth
        thick = bvh.ray_cast(Vector(cur[i] - bn[i] * 0.004), Vector(-bn[i]), 0.4)[3] or 0.2
        hit = obvh.ray_cast(Vector(cur[i] + bn[i] * 0.001), Vector(-bn[i]), min(0.08, 0.35 * thick))   # (not the collar behind the neck)
        if hit[0] is not None and abs(hit[1].dot(Vector(bn[i]))) > 0.3:
            covered[i] = True
            continue
        # just behind the cloth, though its normal misses it (folds, a pinched hem)
        loc, nrm, _, d = obvh.find_nearest(Vector(cur[i]), 0.015)
        if loc is not None and (Vector(cur[i]) - loc).dot(nrm) < 0.002:
            covered[i] = True
    edges = np.zeros(len(body.data.edges) * 2, int)
    body.data.edges.foreach_get("vertices", edges)
    edges = edges.reshape(-1, 2)
    # small islands of uncovered skin inside the covered part (a knee, a hip bone) go too:
    # only the big open areas (head, arms, hands, feet) stay
    adj = [[] for _ in range(len(cur))]
    for a_, b_ in edges:
        adj[a_].append(b_)
        adj[b_].append(a_)
    open_v = skin_v & ~covered
    outer = np.where(seen_out & ~is_hair & ~is_head)[0]
    own_bvh = BVHTree.FromPolygons([Vector(c) for c in V2], [P_verts[i] for i in outer])

    def bare_there(comp):     # TRELLIS's figure shows skin there too (a belly in an open vest)
        hits = [own_bvh.find_nearest(Vector(cur[i]), 0.12)[2] for i in comp]
        return len(comp) >= 12 and np.mean([h is not None and bool(is_skin[outer[h]]) for h in hits]) > 0.5
    seen_v = np.zeros(len(cur), bool)
    nskin = max(1, int(skin_v.sum()))
    for i in np.where(open_v)[0]:
        if seen_v[i]:
            continue
        comp, stack = [], [i]
        seen_v[i] = True
        while stack:
            j = stack.pop()
            comp.append(j)
            for k_ in adj[j]:
                if open_v[k_] and not seen_v[k_]:
                    seen_v[k_] = True
                    stack.append(k_)
        if len(comp) < 0.02 * nskin:
            # (but a band right round a limb, a shin between a skirt and boots, is on show:
            # its skin faces all four sides; the inside of a thigh, showing through porous
            # TRELLIS trousers, faces three)
            nh = bn[comp][:, :2]
            sides = sum(((nh @ np.array(d_)) > 0.7).sum() >= 3 for d_ in ((1, 0), (-1, 0), (0, 1), (0, -1)))
            if sides < 4 and not bare_there(comp):
                covered[comp] = True
            elif os.environ.get("HB_DEBUG"):
                log(f"band kept: {len(comp)} vertices, z {cur[comp, 2].min():.2f}-{cur[comp, 2].max():.2f}, sides {sides}")
    for i in np.where(foot_v & ~covered)[0]:   # a foot in a shoe, but not the bare instep of a pump
        if obvh.find_nearest(Vector(cur[i]), 0.045)[0] is not None:
            covered[i] = True
    if skirt:   # a skirt is open below: the legs inside it stay, up to the hips
        under = legs_under(skirt, skin_v & ~(foot_v & (not feet_hidden)), cur, bn, obvh, me, px)
        covered[under] = False
    else:
        under = np.zeros(len(cur), bool)
    ring = covered.copy()
    for a_, b_ in edges:   # erode: a covered vertex next to an uncovered one stays
        if covered[a_] != covered[b_] and not ((under[a_] or under[b_]) and max(cur[a_, 2], cur[b_, 2]) > skirt[2] - 0.2):
            ring[a_] = ring[b_] = False
    for _ in range(2):    # and two more round the neck: one looks down into a collar
        r0 = ring.copy()
        for a_, b_ in edges:
            if r0[a_] != r0[b_] and cur[a_, 2] > pit_z + 0.03 and abs(cur[a_, 0]) < 0.09:
                ring[a_] = ring[b_] = False
    # bare feet and ankles stay: they step out from under a gown (half-hidden ones float as toe tips)
    for bn_ in ("LeftFoot", "RightFoot", "LeftToeBase", "RightToeBase"):
        g_ = body.vertex_groups.get(bn_)
        if g_ and not feet_hidden and not bn_.startswith(tuple(shod)):
            gi_ = g_.index
            for v in body.data.vertices:
                if any(x.group == gi_ and x.weight > 0.05 for x in v.groups):   # (and the ankle round them)
                    ring[v.index] = False
    gone = [p.index for p in body.data.polygons if all(ring[v] for v in p.vertices)
            or (skirt and any(ring[v] for v in p.vertices) and any(under[v] for v in p.vertices)      # (the shorts' top edge)
                and max(cur[v, 2] for v in p.vertices) > skirt[2] - 0.2)]
    bm = bmesh.new()
    bm.from_mesh(body.data)
    bm.faces.ensure_lookup_table()
    bmesh.ops.delete(bm, geom=[bm.faces[i] for i in gone], context="FACES_ONLY")
    bm.to_mesh(body.data)
    bm.free()

    # --- 5. on the rig like every other part. It keeps TRELLIS's own skin weights (rig.py made
    # them for this mesh, so a skirt beside the hands isn't given to the hands, as copying from
    # the nearest skin would)
    t_mesh.name = f"{NAME}.outfit"
    t_mesh["m3d_outfit"] = True
    for g in list(t_mesh.vertex_groups):
        if g.name not in rig.data.bones:
            t_mesh.vertex_groups.remove(g)
    al = me.attributes.get("m3d_beard")
    if al is not None:   # hair and beard hang from the head, neck and upper back only (no T-pose wings)
        fv = np.zeros(len(me.polygons), int)
        al.data.foreach_get("value", fv)
        hv = sorted({vi for p in me.polygons if fv[p.index] for vi in p.vertices})
        keep_g = {t_mesh.vertex_groups[b].index: b for b in ("Head", "Neck", "Spine2", "Spine1") if b in t_mesh.vertex_groups}
        for vi in hv:
            v = me.vertices[vi]
            ws = [(g.group, g.weight) for g in v.groups]
            tot = sum(w for gi, w in ws if gi in keep_g)
            for gi, w in ws:
                if gi not in keep_g:
                    t_mesh.vertex_groups[gi].remove([vi])
            if tot <= 1e-6:
                t_mesh.vertex_groups.get("Neck", t_mesh.vertex_groups[0]).add([vi], 1.0, "REPLACE") if keep_g else None
            else:
                for gi, w in ws:
                    if gi in keep_g:
                        t_mesh.vertex_groups[gi].add([vi], w / tot, "REPLACE")
    # armpit webbing (TRELLIS fuses A-pose arms to the torso): half arm, half torso, and not
    # the garment's colour; a T-pose would stretch it into fins. Sleeves match the garment.
    aw = np.zeros(len(me.vertices))
    for g in t_mesh.vertex_groups:
        if any(k in g.name for k in ("LeftArm", "RightArm", "LeftForeArm", "RightForeArm")):
            gi = g.index
            for v in me.vertices:
                for x in v.groups:
                    if x.group == gi:
                        aw[v.index] += x.weight
    if cloth_lab is not None:
        uvl2 = me.uv_layers.active.data
        web = []
        for p in me.polygons:
            m_ = aw[list(p.vertices)].mean()
            if not 0.12 < m_ < 0.88:
                continue
            u = sum(uvl2[i].uv[0] for i in p.loop_indices) / p.loop_total
            v = sum(uvl2[i].uv[1] for i in p.loop_indices) / p.loop_total
            c_ = px[min(H - 1, max(0, int(v * H))), min(W - 1, max(0, int(u * W))), :3]
            if np.linalg.norm(rgb_to_lab(c_[None])[0] - cloth_lab) > 22:
                web.append(p.index)
        if web:
            bm = bmesh.new()
            bm.from_mesh(me)
            bm.faces.ensure_lookup_table()
            bmesh.ops.delete(bm, geom=[bm.faces[i] for i in web], context="FACES")
            # and what that leaves hanging by the shoulders
            seen_f, drop = set(), []
            bm.faces.ensure_lookup_table()
            nf = len(bm.faces)
            for f in bm.faces:
                if f.index in seen_f:
                    continue
                comp, stack = [], [f]
                seen_f.add(f.index)
                while stack:
                    g_ = stack.pop()
                    comp.append(g_)
                    for e in g_.edges:
                        for f2 in e.link_faces:
                            if f2.index not in seen_f:
                                seen_f.add(f2.index)
                                stack.append(f2)
                bl = bm.faces.layers.int.get("m3d_beard")
                if len(comp) < 150 and not (bl and any(g_[bl] for g_ in comp)):
                    drop += comp
            if drop:
                bmesh.ops.delete(bm, geom=drop, context="FACES")
            bm.to_mesh(me)
            bm.free()
            log(f"outfit: removed {len(web):,} faces of armpit webbing, {len(drop):,} of loose bits")
    if on_shoulders:
        move_with_skin(t_mesh, cur, bvh, bpolys)
    arm = t_mesh.modifiers.new("Armature", "ARMATURE")
    arm.object = rig
    t_mesh.parent = rig
    t_mesh.matrix_parent_inverse = rig.matrix_world.inverted()
    log(f"outfit from {os.path.basename(path)}: {len(me.polygons):,} faces kept of {nP:,} "
        f"({pushed:,} vertices pushed out of the body); {len(gone):,} body faces under it removed")
    return t_mesh


SKIRT_CHAINS, SKIRT_LINKS = 8, 3


def skirt_weights(obj, V, on, mid, root_z, hem_z, knee_z, fade=1.0):
    """Hang the vertices `on` of obj (V, in world space) on the legs and the skirt's chains."""
    me, (cx, cy) = obj.data, mid
    ang = np.arctan2(V[:, 1] - cy, V[:, 0] - cx) % (2 * math.pi)
    seg = 2 * math.pi / SKIRT_CHAINS
    ramp = np.clip((root_z - V[:, 2]) / 0.25, 0, 1) ** 1.5 * on * fade     # (not boots below it)
    LEGS = 0.7
    left = np.clip((V[:, 0] - cx) / 0.06 * 0.5 + 0.5, 0, 1)   # 1 on her left (+x), 0.5 in the middle
    left = left * left * (3 - 2 * left)
    shin = np.clip((knee_z + 0.08 - V[:, 2]) / 0.16, 0, 1)    # thigh to shin across the knee
    bones_ = {g.index for g in obj.vertex_groups if g.name in rig.data.bones}
    groups = {}
    for bn in ("LeftUpLeg", "LeftLeg", "RightUpLeg", "RightLeg"):
        groups[bn] = obj.vertex_groups.get(bn) or obj.vertex_groups.new(name=bn)
    for vi in (int(i) for i in np.where(ramp > 0.01)[0]):
        v = me.vertices[vi]
        r = float(ramp[vi])
        own = [(g.group, g.weight) for g in v.groups if g.group in bones_]
        tot = sum(w for _, w in own) or 1.0
        for gi, w in own:
            obj.vertex_groups[gi].add([vi], float(w / tot * (1 - r)), "REPLACE")
        for side, sw in (("Left", left[vi]), ("Right", 1 - left[vi])):
            for part_, pw in (("UpLeg", 1 - shin[vi]), ("Leg", shin[vi])):
                w = r * LEGS * float(sw) * float(pw)
                if w > 1e-4:
                    groups[side + part_].add([vi], w, "ADD")
        a0 = int(ang[vi] // seg) % SKIRT_CHAINS
        a1, fa = (a0 + 1) % SKIRT_CHAINS, (ang[vi] % seg) / seg
        t = np.clip((root_z - V[vi, 2]) / (root_z - hem_z) * SKIRT_LINKS, 0, SKIRT_LINKS - 1e-3)
        j0 = int(t)
        for ci, cw in ((a0, 1 - fa), (a1, fa)):
            g = obj.vertex_groups.get(f"Skirt{ci}_{j0}") or obj.vertex_groups.new(name=f"Skirt{ci}_{j0}")
            g.add([vi], float(r * (1 - LEGS) * cw), "ADD")


def add_skirt_bones(outfit):
    """A long skirt or gown can't follow the legs (it would split between them): if the outfit
    hangs between the legs at knee height, 8 chains of 3 bones around the hips take over its
    lower part, blended from the legs' weights by height. human_vrm.py makes them VRM spring
    bones, with the legs as colliders, so the cloth swings and the legs push it aside."""
    bones = rig.data.bones
    if not all(b in bones for b in ("Hips", "LeftLeg", "RightLeg", "LeftUpLeg")):
        return 0
    W = rig.matrix_world
    knee_z = ((W @ bones["LeftLeg"].head_local).z + (W @ bones["RightLeg"].head_local).z) / 2
    hip = W @ bones["Hips"].head_local
    me = outfit.data
    V = np.array([v.co[:] for v in me.vertices])   # (the outfit is in world space)
    al = me.attributes.get("m3d_skirt")
    on = np.zeros(len(V), np.int32)
    if al is not None:
        al.data.foreach_get("value", on)
    if on.sum() < 50:
        return 0
    root_z = (W @ bones["LeftUpLeg"].head_local).z - 0.02
    hem_z = V[on > 0, 2].min() + 0.02
    if root_z - hem_z < 0.2:
        return 0
    ob = BVHTree.FromPolygons([Vector(c) for c in V], [p.vertices[:] for p in me.polygons])
    cx, cy = hip.x, hip.y

    def inside(theta, z):   # a point 1.5 cm inside the cloth, out from the middle at angle theta
        d = Vector((math.cos(theta), math.sin(theta), 0))
        far = Vector((cx, cy, z)) + d * 0.6
        hit = ob.ray_cast(far, -d, 0.6)
        r = ((hit[0] - Vector((cx, cy, z))).length - 0.015) if hit[0] is not None else 0.12
        return Vector((cx, cy, z)) + d * max(0.05, r)

    zs = np.linspace(root_z, hem_z, SKIRT_LINKS + 1)
    select_only(rig, active=rig)
    bpy.ops.object.mode_set(mode="EDIT")
    eb = rig.data.edit_bones
    inv = W.inverted()
    for i in range(SKIRT_CHAINS):
        th = 2 * math.pi * i / SKIRT_CHAINS
        parent = eb["Hips"]
        for j in range(SKIRT_LINKS):
            b = eb.new(f"Skirt{i}_{j}")
            b.head, b.tail = inv @ inside(th, zs[j]), inv @ inside(th, zs[j + 1])
            b.parent = parent
            b.use_connect = j > 0
            b.use_deform = True
            parent = b
        end = eb.new(f"Skirt{i}_{SKIRT_LINKS}")   # an end bone: a spring joint needs a child for its length
        end.head = parent.tail
        end.tail = parent.tail + (parent.tail - parent.head).normalized() * 0.03
        end.parent, end.use_connect, end.use_deform = parent, True, False
    bpy.ops.object.mode_set(mode="OBJECT")
    # weights: below the hips, TRELLIS's own weights (often crossed between the legs) give way
    # to clean ones: each side of the skirt follows its own leg (thigh above the knee, shin
    # below, blended across the middle), so a wide step carries the hem with the foot; the
    # spring chains keep a share for the swing
    skirt_weights(outfit, V, on > 0, (cx, cy), root_z, hem_z, knee_z)
    # the legs inside take the same weights as the cloth around them, so they can't cross it; near
    # a hem off the floor, where they come into view, their own
    al = body.data.attributes.get("m3d_under")
    if al is not None:
        un = np.zeros(len(body.data.vertices), np.int32)
        al.data.foreach_get("value", un)
        B = world_verts(body)
        floor_ = B[un > 0, 2].min() if un.any() else 0
        fade = np.ones(len(B)) if hem_z < 0.1 + floor_ and un.any() else np.clip((B[:, 2] - hem_z - 0.02) / 0.15, 0, 1)
        skirt_weights(body, B, un > 0, (cx, cy), root_z, hem_z, knee_z, fade)
        body.data.attributes.remove(body.data.attributes["m3d_under"])
    log(f"skirt: {SKIRT_CHAINS} chains of {SKIRT_LINKS} bones from {root_z:.2f} to {hem_z:.2f} m")
    return SKIRT_CHAINS


if SPEC.get("outfit"):
    o_obj = fit_outfit(SPEC["outfit"])
    if o_obj:
        parts.append(o_obj)
        add_skirt_bones(o_obj)


HAIR_LINKS = 3


def hang_hair(hair):
    """Long hair, below the neck: MakeHuman's weights on it are patchy (its tips can hang from a
    higher bone than the hair above them, and kick out when the back bends), and it was made for
    a bare back. So: out over the clothes, all layers together; then weighted like the clothes or
    skin at the same height, so it can't cross them; and a share on 3 chains of bones, which
    human_vrm.py makes spring bones, for a little swing."""
    W = rig.matrix_world
    bone_z = lambda b: (W @ rig.data.bones[b].head_local).z
    if not all(b in rig.data.bones for b in ("Neck", "Spine", "Spine1", "Spine2")):
        return
    V = world_verts(hair)
    neck = bone_z("Neck")
    low = V[:, 2].min()
    grown = bool(hair.get("m3d_hair"))
    gap = 0.022 if grown and low > neck - 0.2 else 0.01
    front_gap = 0.025 if grown else gap       # (an arm that comes forward pushes the sleeve and the chest out)
    if low > neck - (0.03 if grown else 0.12):
        return
    axis = [np.array((W @ rig.data.bones[b].head_local)[:]) for b in ("Hips", "Spine", "Spine1", "Spine2", "Neck")]
    az = [a[2] for a in axis]
    mid = lambda z: np.stack([np.interp(z, az, [a[k] for a in axis]) for k in (0, 1)], -1)
    # what it hangs over: clothes and skin, without the arms and head
    pts, polys, wts, cloth = [], [], [], []
    bones_ = [b.name for b in rig.data.bones if not b.name.startswith("Skirt")]
    for o in [body] + [q for q in parts if q.get("m3d_outfit") or ObjectService.get_object_type(q) == "Clothes"]:
        P = world_verts(o)
        name = {g.index: g.name for g in o.vertex_groups if g.name in rig.data.bones}
        w = np.zeros((len(P), len(bones_)))
        for v in o.data.vertices:
            for g in v.groups:
                n_ = name.get(g.group)
                if n_:
                    w[v.index, bones_.index(n_ if not n_.startswith("Skirt") else "Hips")] += g.weight
        w /= np.maximum(w.sum(1), 1e-9)[:, None]
        limb = w[:, [i for i, b in enumerate(bones_) if any(k in b for k in ("Arm", "Hand", "Head"))]].sum(1) > 0.4
        good = ~limb
        if o is body:
            m_ = np.zeros(len(P), bool)
            m_[body_only_vertices()] = True
            good &= m_
        al = o.data.attributes.get("m3d_beard")     # (TRELLIS's own hair isn't clothes)
        fl = np.zeros(len(o.data.polygons), int)
        if al is not None:
            al.data.foreach_get("value", fl)
        base = sum(len(q) for q in pts)
        polys += [[base + i for i in p.vertices] for p in o.data.polygons if not fl[p.index] and good[list(p.vertices)].all()]
        pts.append(P)
        wts.append(w)
        cloth.append(np.full(len(P), o is not body) & good)
    P, w, cloth = np.vstack(pts), np.vstack(wts), np.concatenate(cloth)
    use = np.zeros(len(P), bool)
    use[np.unique([i for q in polys for i in q])] = True
    bvh = BVHTree.FromPolygons([Vector(c) for c in P], polys)
    # out over the clothes: straight back (or forward, for what hangs in front), by height and
    # width, the same for every layer of hair. (Not sideways: that gives it square shoulders.)
    # Grown hair behind the back closes up instead: only its inner strands need to move, and all of
    # it together would stand out as a hump behind the shoulders.
    dy = V[:, 1] - mid(V[:, 2])[:, 1]
    front = np.clip(0.5 - dy / 0.06, 0, 1)
    DX, DZ = 0.02, 0.02
    left = V[:, 0].min() - DX
    nz, nx = int((neck + 0.06 - low) / DZ) + 2, int((V[:, 0].max() + DX - left) / DX) + 2
    zi = np.clip(((V[:, 2] - low) / DZ).astype(int), 0, nz - 1)
    xi = ((V[:, 0] - left) / DX).astype(int)
    fz, fx = np.clip((V[:, 2] - low) / DZ - 0.5, 0, nz - 1.001), np.clip((V[:, 0] - left) / DX - 0.5, 0, nx - 1.001)
    z0, x0 = fz.astype(int), fx.astype(int)
    kz, kx = fz - z0, fx - x0
    shift = lambda M, a_, b_: M[np.clip(np.arange(nz) + a_, 0, nz - 1)][:, np.clip(np.arange(nx) + b_, 0, nx - 1)]
    D = np.zeros_like(V)
    push = np.zeros(len(V))
    for s_, on in ((1, front < 0.5), (-1, front >= 0.5)):
        inner = np.full((nz, nx), 9.0)
        np.minimum.at(inner, (zi[on], xi[on]), s_ * V[on, 1])
        need = np.zeros((nz, nx))
        for z_, x_ in zip(*np.where(inner < 9)):
            for a_, b_ in ((0.5, 0.5), (0.1, 0.1), (0.9, 0.9), (0.1, 0.9), (0.9, 0.1)):
                zc = low + (z_ + a_) * DZ
                if zc > neck + 0.03:
                    continue
                hit = bvh.ray_cast(Vector((left + (x_ + b_) * DX, s_ * 1.0, zc)), Vector((0, -s_, 0)), 1.0 + 0.02)
                if hit[0] is not None:
                    need[z_, x_] = max(need[z_, x_], s_ * hit[0].y + (front_gap if s_ < 0 else gap) - inner[z_, x_])
        need = np.clip(need, 0, 0.12)
        for _ in range(2):
            need = np.maximum.reduce([need, shift(need, 0, 1), shift(need, 0, -1), shift(need, 1, 0), shift(need, -1, 0)])
        for _ in range(6):
            need = (shift(need, 0, 1) + 2 * need + shift(need, 0, -1)) / 4
            need = (shift(need, 1, 0) + 2 * need + shift(need, -1, 0)) / 4
        p_ = ((need[z0, x0] * (1 - kx) + need[z0, x0 + 1] * kx) * (1 - kz)
              + (need[z0 + 1, x0] * (1 - kx) + need[z0 + 1, x0 + 1] * kx) * kz)
        if grown and s_ > 0:
            deep = np.where(inner < 9, inner, np.nan)
            deep = np.where(np.isnan(deep), np.nanmax(deep), deep)
            deep = np.minimum.reduce([deep, shift(deep, 0, 1), shift(deep, 0, -1), shift(deep, 1, 0), shift(deep, -1, 0)])
            for _ in range(2):
                deep = (shift(deep, 0, 1) + 2 * deep + shift(deep, 0, -1)) / 4
                deep = (shift(deep, 1, 0) + 2 * deep + shift(deep, -1, 0)) / 4
            in_ = ((deep[z0, x0] * (1 - kx) + deep[z0, x0 + 1] * kx) * (1 - kz)
                   + (deep[z0 + 1, x0] * (1 - kx) + deep[z0 + 1, x0 + 1] * kx) * kz)
            p_ *= 1 - np.clip((V[:, 1] - in_) / (p_ + 0.015), 0, 1)
        p_ *= np.clip((neck + 0.05 - V[:, 2]) / 0.08, 0, 1) * (front if s_ < 0 else 1 - front)
        D[:, 1] += s_ * p_
        push = np.maximum(push, p_)
    V = V + D
    D = D @ np.array(hair.matrix_world.inverted().to_3x3()).T
    blocks = [kb.data for kb in hair.data.shape_keys.key_blocks] if hair.data.shape_keys else []
    for data in [hair.data.vertices] + blocks:
        co = np.zeros(len(V) * 3)
        data.foreach_get("co", co)
        data.foreach_set("co", co + D.ravel())
    hair.data.update()
    # the clothes' weights by height, at the back (at the front for what hangs there)
    zs = np.arange(low - DZ, neck + 0.1, DZ)
    prof = {}
    trunk = [i for i, b in enumerate(bones_) if b in ("Hips", "Spine", "Spine1", "Spine2", "Neck")]
    side = np.sign(P[:, 1] - mid(P[:, 2])[:, 1])
    for s_ in (-1, 1):
        rows = []
        for z_ in zs:
            near = use & (side == s_) & (np.abs(P[:, 2] - z_) < 0.03) & (np.abs(P[:, 0]) < 0.12)
            if (near & cloth).sum() >= 5:
                near &= cloth
            rows.append(w[near][:, trunk].mean(0) if near.any() else (rows[-1] if rows else np.eye(len(trunk))[0]))
        R = np.array(rows)
        for _ in range(2):
            R = (R[np.r_[0, :len(R) - 1]] + 2 * R + R[np.r_[1:len(R), len(R) - 1]]) / 4
        prof[s_] = R / np.maximum(R.sum(1), 1e-9)[:, None]
    f_ = np.clip((V[:, 2] - zs[0]) / DZ, 0, len(zs) - 1.001)
    i0 = f_.astype(int)
    lerp = lambda R: R[i0] * (1 - (f_ - i0))[:, None] + R[i0 + 1] * (f_ - i0)[:, None]
    T = lerp(prof[-1]) * front[:, None] + lerp(prof[1]) * (1 - front)[:, None]
    # the chains: left, middle and right, down the middle of the hair there
    hung = (V[:, 2] < neck) & ((front < 0.5) | (not grown))
    if low > neck - 0.12 or hung.sum() < 40:      # too short to swing
        links = 0
    else:
        links = HAIR_LINKS
    x0 = [np.percentile(V[hung, 0], q) for q in (15, 50, 85)]
    tops = np.linspace(neck - 0.04, low + 0.01, HAIR_LINKS + 1)
    H = V[hung]

    def spot(x, z):
        n_ = np.argsort(np.hypot(H[:, 0] - x, (H[:, 2] - z) * 1.5))[:40]
        return Vector((x, float(np.median(H[n_, 1])), z))
    select_only(rig, active=rig)
    bpy.ops.object.mode_set(mode="EDIT")
    eb, inv = rig.data.edit_bones, W.inverted()
    for i, x in enumerate(x0 if links else []):
        parent = eb["Spine2"]
        for j in range(HAIR_LINKS):
            b = eb.new(f"Hair{i}_{j}")
            b.head, b.tail = inv @ spot(x, tops[j]), inv @ spot(x, tops[j + 1])
            b.parent, b.use_connect, b.use_deform = parent, j > 0, True
            parent = b
        end = eb.new(f"Hair{i}_{HAIR_LINKS}")
        end.head = parent.tail
        end.tail = parent.tail + (parent.tail - parent.head).normalized() * 0.03
        end.parent, end.use_connect, end.use_deform = parent, True, False
    bpy.ops.object.mode_set(mode="OBJECT")
    SWING = 0.3 if links else 0.0
    group = lambda n_: hair.vertex_groups.get(n_) or hair.vertex_groups.new(name=n_)
    here = {g.index for g in hair.vertex_groups if g.name in rig.data.bones}
    z1 = neck + (0.05 if grown else 0.04)
    span = 0.22 if grown and links else 0.12 if not grown else min(0.12, 0.55 * (z1 - low))     # (short: the tips go with the clothes)
    for vi in np.where(V[:, 2] < z1)[0]:
        vi = int(vi)
        k = float(np.clip((z1 - V[vi, 2]) / span, 0, 1))      # from the head's to the clothes'
        k = k * k * (3 - 2 * k)
        own = [(g.group, g.weight) for g in hair.data.vertices[vi].groups if g.group in here]
        tot = sum(x_ for _, x_ in own) or 1.0
        for gi, x_ in own:
            hair.vertex_groups[gi].add([vi], float(x_ / tot * (1 - k)), "REPLACE")
        t = float(np.clip((tops[0] - V[vi, 2]) / (tops[0] - tops[-1]), 0, 1))
        sw = SWING * t * k * (1 - float(front[vi]) if grown else 1)     # (the chains hang behind)
        for c_, b_ in enumerate(trunk):
            if T[vi, c_] > 1e-3:
                group(bones_[b_]).add([vi], float(T[vi, c_] * (k - sw)), "ADD")
        if sw > 1e-3:
            j = min(HAIR_LINKS - 1, int(t * HAIR_LINKS))
            c1 = int(np.clip(np.searchsorted(x0, V[vi, 0]), 1, 2))
            fx = float(np.clip((V[vi, 0] - x0[c1 - 1]) / max(x0[c1] - x0[c1 - 1], 1e-4), 0, 1))
            for c_, cw in ((c1 - 1, 1 - fx), (c1, fx)):
                if cw > 0:
                    group(f"Hair{c_}_{j}").add([vi], sw * cw, "ADD")
    log(f"long hair: laid over the clothes (out by up to {push.max() * 100:.1f} cm), "
        + (f"3 chains of {HAIR_LINKS} bones " if links else "") + f"down to {low:.2f} m")


def hair_edge(eye, ear_y, top):
    """(z, y) of the hair's front edge on the side of the face, from the side picture, or None."""
    H = np.array((SIDE_FIT or {}).get("hair") or np.zeros((0, 2)))
    if len(H) < 12:
        return None
    H = H[(H[:, 1] > eye[2] - 0.07) & (H[:, 1] < eye[2] + 0.75 * (top - eye[2])) & (H[:, 0] < ear_y + 0.03)]
    if len(H) < 12 or np.ptp(H[:, 1]) < 0.05:
        log("side picture: its hair edge is too short to use")
        return None
    zs = np.arange(H[:, 1].min(), H[:, 1].max(), 0.006)
    ys = np.array([np.median(H[np.argsort(np.abs(H[:, 1] - z))[:7], 0]) for z in zs])
    ys = np.convolve(np.pad(ys, 2, "edge"), np.ones(5) / 5, "valid")
    log(f"hair swept back to its edge in the side picture: {(ys - eye[1])[0] * 100:.1f} cm behind the eyes at the ear, "
        f"{(ys - eye[1])[-1] * 100:.1f} cm at the temple")
    return zs, ys


def grow_hair():
    """The hair of human_hair.py on this head: parted where the portrait's is, in its colours,
    over the body and the clothes."""
    teeth, hb = part("Teeth"), rig.data.bones.get("Head")
    if not teeth or not eyes_obj or not hb:
        log("hair skipped: no teeth, eyes or head bone to place it by")
        return None
    W = rig.matrix_world
    cur = world_verts(body)
    skin = np.zeros(len(cur), bool)
    skin[body_only_vertices()] = True
    N = np.zeros(len(cur) * 3)
    body.data.vertices.foreach_get("normal", N)
    N = N.reshape(-1, 3)
    eye = world_verts(eyes_obj).mean(0)
    chin = world_verts(teeth)[:, 2].mean() - 0.045
    head = skin & (cur[:, 2] > (W @ hb.head_local).z) & (np.abs(cur[:, 0]) < 0.13)
    top = cur[head, 2].max()
    ears = np.where(head & (np.abs(cur[:, 2] - eye[2] + 0.02) < 0.04))[0]
    ear_y = cur[ears[np.argsort(-np.abs(cur[ears, 0]))[:20]], 1].mean()
    # the portrait: colours, and where the parting is (where the forehead reaches highest)
    img = lm = None
    part_x = 0.0
    # (the redrawn portrait has the hair of the concept; a photo from the front may show another day's)
    portrait = SPEC["face"] if SPEC.get("face") and os.path.exists(SPEC["face"]) else concept
    if portrait and os.path.exists(portrait):
        found = landmarks(portrait).get(portrait)
        if found:
            img = pixels(bpy.data.images.load(portrait, check_existing=True))[::-1, :, :3].astype(float)
            lm = np.array(found[:468]) * (img.shape[1], img.shape[0])
            part_x = human_hair.parting(img, lm) * np.ptp(cur[head & (np.abs(cur[:, 2] - eye[2]) < 0.02), 0]) * 0.9
    cols = human_hair.colours(img, lm, hexrgb(SPEC.get("hair_color"), (0.25, 0.17, 0.11)))
    skin_polys = [list(p.vertices) for p in body.data.polygons if all(skin[i] for i in p.vertices)]
    P, polys = [cur], list(skin_polys)
    for o in parts:
        if o.get("m3d_outfit") or ObjectService.get_object_type(o) == "Clothes":
            base = sum(len(q) for q in P)
            P.append(world_verts(o))
            polys += [[base + i for i in p.vertices] for p in o.data.polygons]
    A = np.vstack(P)
    mask = np.zeros(len(A), bool)
    mask[:len(cur)] = human_hair.scalp(cur, eye, ear_y, top) & head
    ax = np.array([(W @ rig.data.bones[b].head_local)[:] for b in ("Hips", "Spine", "Spine1", "Spine2", "Neck", "Head") if b in rig.data.bones])
    axis = lambda z: (np.interp(z, ax[:, 2], ax[:, 0]), np.interp(z, ax[:, 2], ax[:, 1]))
    V, faces, uv, nn, cap = human_hair.grow(
        A, polys, skin_polys, mask, np.vstack([N, np.zeros((len(A) - len(N), 3))]), eye, ear_y, chin, top, axis,
        HAIR_READ["length"], HAIR_READ["style"], part=part_x, edge=hair_edge(eye, ear_y, top))
    me = bpy.data.meshes.new("hair")          # (checkavatar.kind_of knows it by this name)
    me.from_pydata([tuple(v) for v in V], [], faces)
    me.update()
    vi = np.zeros(len(me.loops), int)
    me.loops.foreach_get("vertex_index", vi)
    me.uv_layers.new(name="UVMap").data.foreach_set("uv", uv[vi].astype(np.float32).ravel())
    for p in me.polygons:
        p.use_smooth = True
        p.material_index = int(p.index >= cap)
    me.normals_split_custom_set_from_vertices([tuple(v) for v in nn])
    for k, px in enumerate((human_hair.texture(cols), human_hair.scalp_texture(cols))):
        mat = bpy.data.materials.new(f"{NAME}-hair{k}")
        mat.use_nodes = True
        plain_material(mat, new_image(f"{NAME}-hair{k}", px), None, rough=0.6 if k == 0 else 0.9,
                       alpha="clip" if k == 0 else None, spec=0.3 if k == 0 else 0.1)
        me.materials.append(mat)
    obj = bpy.data.objects.new("hair", me)
    scene.collection.objects.link(obj)
    obj["m3d_glasses"] = True     # (its own materials)
    obj["m3d_hair"] = True
    obj.vertex_groups.new(name="Head").add(list(range(len(V))), 1.0, "REPLACE")
    obj.modifiers.new("Armature", "ARMATURE").object = rig
    obj.parent = rig
    obj.matrix_parent_inverse = rig.matrix_world.inverted()
    log(f"hair: grown, {HAIR_READ['length']}, {HAIR_READ['style']}, parted {part_x * 100:+.1f} cm from the middle, "
        f"{len(faces):,} faces; colours " + ", ".join("#" + "".join(f"{int(v * 255):02x}" for v in c) for c in cols))
    return obj


def make_tusks():
    """Two tusks from the lower canines, curving up in front of the upper lip. They take the
    lower teeth's shape keys (each tusk moves like its nearest lower tooth), so they drop with
    the jaw when the mouth opens."""
    teeth = part("Teeth")
    if not teeth:
        log("tusks skipped: no teeth")
        return None
    T = np.array([(teeth.matrix_world @ v.co)[:] for v in teeth.data.vertices])
    zmid = np.median(T[:, 2])
    low = T[:, 2] < zmid
    hw = (T[:, 0].max() - T[:, 0].min()) / 2
    cur = world_verts(body)
    skin = np.zeros(len(cur), bool)
    skin[body_only_vertices()] = True
    bpolys = [list(p.vertices) for p in body.data.polygons if all(skin[i] for i in p.vertices)]
    bvh = BVHTree.FromPolygons([Vector(c) for c in cur], bpolys)
    bm = bmesh.new()
    keys = teeth.data.shape_keys.key_blocks[1:] if teeth.data.shape_keys else []
    anchors = []
    for side in (1, -1):
        x = side * 0.62 * hw
        sel = low & (np.abs(T[:, 0] - x) < 0.25 * hw)
        if sel.sum() < 3:
            continue
        ti = np.where(sel)[0][np.argmin(T[sel, 1])]          # the most forward lower tooth there
        base = Vector(T[ti])
        lip = bvh.ray_cast(Vector((x, -5, base.z)), Vector((0, 1, 0)))   # rooted just in front of the lower lip
        if lip[0] is not None:
            base.y = min(base.y, lip[0].y + 0.001)
        ztip = base.z + 0.016   # over the upper lip, below the nose
        hit = bvh.ray_cast(Vector((x + side * 0.004, -5, ztip)), Vector((0, 1, 0)))
        ytip = (hit[0].y - 0.003) if hit[0] is not None else base.y - 0.012
        tip = Vector((x + side * 0.005, ytip, ztip))
        d = tip - base
        geo = bmesh.ops.create_cone(bm, cap_ends=True, segments=10, radius1=0.0065, radius2=0.001,
                                    depth=d.length)
        vs = geo["verts"]
        rot = Vector((0, 0, 1)).rotation_difference(d.normalized()).to_matrix().to_4x4()
        bmesh.ops.transform(bm, matrix=Matrix.Translation((base + tip) / 2) @ rot, verts=vs)
        anchors.append(([v.index for v in vs], ti))
    if not anchors:
        bm.free()
        log("tusks skipped: couldn't find the lower canines")
        return None
    me = bpy.data.meshes.new(f"{NAME}-tusks")
    bm.to_mesh(me)
    bm.free()
    obj = bpy.data.objects.new(f"{NAME}.tusks", me)
    scene.collection.objects.link(obj)
    obj["m3d_glasses"] = True   # (made with its own material, like the glasses)
    if keys:
        obj.shape_key_add(name="Basis", from_mix=False)
        base_co = np.array([v.co[:] for v in teeth.data.shape_keys.key_blocks[0].data])
        for kb in keys:
            sk = obj.shape_key_add(name=kb.name, from_mix=False)
            kc = np.array([v.co[:] for v in kb.data])
            for vis, ti in anchors:
                dlt = Vector(kc[ti] - base_co[ti])
                for vi in vis:
                    sk.data[vi].co = me.vertices[vi].co + dlt
    mat = bpy.data.materials.new(f"{NAME}-tusks")
    mat.use_nodes = True
    b_ = mat.node_tree.nodes["Principled BSDF"]
    b_.inputs["Base Color"].default_value = (0.78, 0.72, 0.56, 1)
    b_.inputs["Roughness"].default_value = 0.4
    me.materials.append(mat)
    for p in me.polygons:
        p.use_smooth = True
    vg = obj.vertex_groups.new(name="Head")
    vg.add(list(range(len(me.vertices))), 1.0, "REPLACE")
    obj.modifiers.new("Armature", "ARMATURE").object = rig
    obj.parent = rig
    obj.matrix_parent_inverse = rig.matrix_world.inverted()
    log(f"tusks: {len(anchors)}, following the lower teeth's {len(keys)} shape keys")
    return obj


def strand_texture(rgb, opaque, n=1024, count=6000, seed=1):
    """Hair strands running down the texture (v down = down the beard), in the beard's colour with
    darker roots. opaque: a dense, solid under-layer; else cut-out strands (alpha) for the shells."""
    rng = np.random.default_rng(seed)
    img = np.zeros((n, n, 4), np.float32)
    base = np.asarray(lin(rgb), np.float32)
    if opaque:
        img[..., :3] = srgb(base * 0.55)
        img[..., 3] = 1
    for _ in range(count if not opaque else count // 2):
        x0, y0 = rng.uniform(0, n), rng.uniform(0, n)
        length = rng.uniform(0.04, 0.22) * n
        amp, ph = rng.uniform(0, 4), rng.uniform(0, 6.3)
        t = np.linspace(0, 1, int(length))
        ys = (y0 - t * length).astype(int)                 # rows are bottom-up: a strand runs down
        xs = (x0 + amp * np.sin(ph + t * 6)).astype(int)
        ok = (ys >= 0) & (ys < n)
        ys, xs = ys[ok], xs[ok] % n
        shade = rng.uniform(0.7, 1.35)
        c = srgb(np.clip(base * shade * (0.55 + 0.45 * t[ok][:, None]), 0, 1))   # darker at the root
        for dx in (0, 1):
            img[ys, (xs + dx) % n, :3] = c
            img[ys, (xs + dx) % n, 3] = 1
    return img


def make_beard(b):
    """A beard grown from the template's own lower face: the jaw, chin, upper lip and lower
    cheeks (not the lips) offset outwards in three layers (a solid one under two of cut-out
    strands), plus, for a long beard, a curtain hanging from under the chin. Every vertex takes
    the shape keys of the skin it grew from, so the beard moves with the jaw and lips."""
    length = (b or {}).get("length") or "short"
    if length == "stubble":
        return None   # painted with the face
    # the hair colour measured from the picture beats the vision model's guess (it says "#ff0000")
    rgb = hexrgb((SPEC.get("hair_color") if SPEC.get("hair") else None) or (b or {}).get("color"), (0.25, 0.15, 0.08))
    teeth = part("Teeth")
    hb = rig.data.bones.get("Head")
    if not teeth or not hb:
        log("beard skipped: no teeth or head bone to place it by")
        return None
    T = np.array([(teeth.matrix_world @ v.co)[:] for v in teeth.data.vertices])
    mz, mw = T[:, 2].mean(), (T[:, 0].max() - T[:, 0].min()) / 2
    hpos = rig.matrix_world @ hb.head_local
    cur = world_verts(body)
    skin = np.zeros(len(cur), bool)
    skin[body_only_vertices()] = True
    N = np.zeros_like(cur)
    body.data.vertices.foreach_get("normal", N.ravel())
    x, y, z = cur[:, 0], cur[:, 1], cur[:, 2]
    lips = (np.abs(x) < mw * 1.15) & (z > mz - 0.011) & (z < mz + 0.006)
    # down to ~3.5 cm under the chin (the chin is ~5 cm under the mouth), not the whole neck
    under = z < mz - 0.05   # below the chin: only the front of the throat, not round the neck
    region = skin & (y < hpos.y + 0.03) & (z > mz - 0.085) & ~lips & (np.abs(x) < 0.066) \
        & ~(under & ((y > hpos.y - 0.01) | (np.abs(x) > 0.05))) & (
        (z < mz + 0.017) | ((np.abs(x) < mw * 1.4) & (z < mz + 0.023))      # the moustache, up to the nose
        | ((np.abs(x) > mw * 1.7) & (z < mz + 0.04)))
    # each outer layer covers a ring less than the one under it: the edges thin out like hair
    edges_b = np.zeros(len(body.data.edges) * 2, int)
    body.data.edges.foreach_get("vertices", edges_b)
    edges_b = edges_b.reshape(-1, 2)
    rings = [region]
    for _ in range(2):
        r_ = rings[-1].copy()
        bad = rings[-1][edges_b[:, 0]] != rings[-1][edges_b[:, 1]]
        r_[edges_b[bad].ravel()] = False
        rings.append(r_)
    layer_faces = [[list(p.vertices) for p in body.data.polygons if all(rg[i] for i in p.vertices)] for rg in rings]
    faces = layer_faces[0]
    if len(faces) < 50:
        log("beard skipped: no lower face found")
        return None
    used = sorted({i for f in faces for i in f})
    remap = {v: k for k, v in enumerate(used)}
    keys = body.data.shape_keys.key_blocks if body.data.shape_keys else []
    key_co = {kb.name: np.array([kb.data[i].co[:] for i in used]) for kb in list(keys)[1:]}
    P0, N0 = cur[used], N[used]
    long_ = length == "long"
    offsets = (0.003, 0.006, 0.010) if long_ else (0.002, 0.004, 0.0065)
    verts, polys, mats, layer_of = [], [], [], []
    for k, off in enumerate(offsets):
        o0 = len(verts)
        verts += [tuple(p) for p in P0 + N0 * off]
        lf = layer_faces[2 - k]   # the solid layer is the smallest: the strand layers make the edges
        polys += [[o0 + remap[i] for i in f] for f in lf]
        mats += [0 if k == 0 else 1] * len(lf)
        layer_of.append((o0, off))
    curtain = []
    if long_:   # a curtain from the lowest edge of the beard, clear of the chest
        cbvh = BVHTree.FromPolygons([Vector(c) for c in cur], [list(p.vertices) for p in body.data.polygons
                                                                if all(skin[i] for i in p.vertices)])
        edges = {}
        for f in faces:
            for a_, b_ in zip(f, f[1:] + f[:1]):
                e = tuple(sorted((a_, b_)))
                edges[e] = edges.get(e, 0) + 1
        bottom = [e for e, c in edges.items() if c == 1 and all(z[i] < mz - 0.02 and y[i] < hpos.y - 0.02
                                                                and abs(x[i]) < 0.06 for i in e)]   # under the chin, in front
        drop = 0.13
        for a_, b_ in bottom:
            rows = []
            for v_ in (a_, b_):
                col = [len(verts) + 0]
                top = P0[remap[v_]] + N0[remap[v_]] * offsets[-1]
                pts = []
                for t in (0.0, 0.5, 1.0):
                    p_ = top + np.array((0, -0.01 * t, -drop * t))
                    hit = cbvh.ray_cast(Vector((p_[0], -5, p_[2])), Vector((0, 1, 0)))
                    if hit[0] is not None:
                        p_[1] = min(p_[1], hit[0].y - 0.015)
                    pts.append(p_)
                rows.append(pts)
            o0 = len(verts)
            for pts in rows:
                verts += [tuple(p_) for p_ in pts]
            for r_ in range(2):
                polys.append([o0 + r_, o0 + r_ + 1, o0 + 3 + r_ + 1, o0 + 3 + r_])
                mats.append(1)
            curtain.append((o0, a_, b_))
    me = bpy.data.meshes.new(f"{NAME}-beard")
    me.from_pydata(verts, [], polys)
    me.update()
    for p_, m_ in zip(me.polygons, mats):
        p_.material_index = m_
        p_.use_smooth = True
    V = np.array(verts)
    # UVs wrapped round the face (u) and down the beard (v), so strands hang down
    ang = np.arctan2(V[:, 0], -(V[:, 1] - hpos.y))
    zt, zb = V[:, 2].max(), V[:, 2].min()
    U = np.stack([0.5 + ang / np.pi * 1.2, (V[:, 2] - zb) / max(zt - zb, 1e-4)], 1)
    uvl = me.uv_layers.new(name="UVMap")
    for p_ in me.polygons:
        lay_shift = 0.37 * next((k for k, (o0, _) in enumerate(layer_of) if p_.vertices[0] >= o0 and
                                 (k + 1 == len(layer_of) or p_.vertices[0] < layer_of[k + 1][0])), 0)
        for li, vi in zip(p_.loop_indices, p_.vertices):
            uvl.data[li].uv = (U[vi, 0] + lay_shift, U[vi, 1])
    obj = bpy.data.objects.new(f"{NAME}.beard", me)
    scene.collection.objects.link(obj)
    obj["m3d_glasses"] = True   # (its own materials)
    # shape keys: each layer vertex moves like its skin vertex; the curtain like its edge's
    if key_co:
        obj.shape_key_add(name="Basis", from_mix=False)
        for name_, kc in key_co.items():
            dl = kc - np.array([keys[0].data[i].co[:] for i in used])
            if np.abs(dl).max() < 1e-6:
                continue
            sk = obj.shape_key_add(name=name_, from_mix=False)
            co = V.copy()
            for o0, off in layer_of:
                co[o0:o0 + len(used)] += dl
            for o0, a_, b_ in curtain:
                co[o0:o0 + 3] += dl[remap[a_]]
                co[o0 + 3:o0 + 6] += dl[remap[b_]]
            sk.data.foreach_set("co", co.ravel())
    # weights: the skin's (head and neck), the curtain on the head
    names = {g.index: g.name for g in body.vertex_groups if g.name in rig.data.bones}
    for gi, gname in names.items():
        obj.vertex_groups.new(name=gname)
    for vi in used:
        for g in body.data.vertices[vi].groups:
            if g.group in names and g.weight > 0:
                for o0, _ in layer_of:
                    obj.vertex_groups[names[g.group]].add([o0 + remap[vi]], g.weight, "REPLACE")
    if curtain:
        hg = obj.vertex_groups.get("Head") or obj.vertex_groups.new(name="Head")
        cg = obj.vertex_groups.get("Spine2") or obj.vertex_groups.new(name="Spine2")
        for j, chest in enumerate((0.0, 0.35, 0.65)):    # its end stays by the chest when the head goes back
            ids = [o0 + j + k for o0, _, _ in curtain for k in (0, 3)]
            hg.add(ids, 1.0 - chest, "REPLACE")
            if chest:
                cg.add(ids, chest, "REPLACE")
    obj.modifiers.new("Armature", "ARMATURE").object = rig
    obj.parent = rig
    obj.matrix_parent_inverse = rig.matrix_world.inverted()
    for k, opaque in enumerate((True, False)):
        mat = bpy.data.materials.new(f"{NAME}-beard{k}")
        img = new_image(f"{NAME}-beard{k}", strand_texture(rgb, opaque, seed=3 + k))
        plain_material(mat, img, None, rough=0.7, alpha=None if opaque else "clip", spec=0.25)
        me.materials.append(mat)
    log(f"beard: {length}, {len(faces):,} faces of the lower face in {len(offsets)} layers"
        + (f", a {len(curtain)}-strip curtain" if curtain else "") + f", {len(key_co)} shape keys followed")
    return obj


if SPEC.get("beard") and (SPEC["beard"] or {}).get("length") != "stubble":
    bd = make_beard(SPEC["beard"])
    if bd:
        parts.append(bd)

grown_hair = grow_hair() if GROW_HAIR else None
if grown_hair:
    parts.append(grown_hair)
    hang_hair(grown_hair)

if SPEC.get("tusks"):
    tk = make_tusks()
    if tk:
        parts.append(tk)

if SPEC.get("glasses") and eyes_obj:
    gl_obj = make_glasses(SPEC["glasses"])
    if gl_obj:
        parts.append(gl_obj)

# hair hangs from the head, neck and upper back only: MakeHuman's long hair also follows the
# shoulders and arms, which swings its ends out like wings in a T-pose
HAIR_BONES = ("Head", "Neck", "Spine2", "Spine1")
for o in parts:
    if ObjectService.get_object_type(o) != "Hair":
        continue
    keep_g = {o.vertex_groups[b].index: b for b in HAIR_BONES if b in o.vertex_groups}
    if not keep_g:
        continue
    for v in o.data.vertices:
        ws = [(g.group, g.weight) for g in v.groups]
        tot = sum(w for gi, w in ws if gi in keep_g)
        for gi, w in ws:
            if gi not in keep_g:
                o.vertex_groups[gi].remove([v.index])
        if tot <= 1e-6:   # only arm weights: give it to the upper back
            o.vertex_groups["Spine2" if "Spine2" in o.vertex_groups else next(iter(keep_g.values()))].add([v.index], 1.0, "REPLACE")
        else:
            for gi, w in ws:
                if gi in keep_g:
                    o.vertex_groups[gi].add([v.index], w / tot, "REPLACE")
    hang_hair(o)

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
hair_rgb = hexrgb(SPEC.get("hair_color"), (0.25, 0.17, 0.11))
for o in [body] + parts:
    kind = "Basemesh" if o is body else ObjectService.get_object_type(o)
    if o.get("m3d_glasses") or o.get("m3d_outfit"):   # own plain materials (TRELLIS's are glTF-ready)
        continue
    for slot in o.material_slots:
        mat = slot.material
        if not mat or not mat.node_tree or mat.get("m3d_plain"):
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
drop = cornea()
if drop:
    m_ = eyes_obj.modifiers.get("cornea")
    if m_:
        eyes_obj.modifiers.remove(m_)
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
