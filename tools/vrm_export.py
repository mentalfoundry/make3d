"""Turn a rigged make3d character into a VRM 1.0 voice avatar (Open WebUI voice calls,
VTuber apps, anything built on three-vrm).

What it does to the rigged .blend:
  1. Re-poses the arms into a T-pose and makes that the rest pose. VRM players assume a
     T-pose rest; Open WebUI swings the upper arms ~80 degrees down from it, so an A-pose
     rest would bury the arms in the body.
  2. Adds a jaw-drop shape key bound to the VRM "aa" expression, placed from the face
     landmarks the rigger found (<name>-joints.json), so the mouth follows speech. The face's
     polygons are split finer first (--face-cuts) and the painted lips are cut apart along
     the line between them, with a dark mouth and upper teeth behind: the mouth opens instead
     of the lips stretching down the chin.
  3. Exports a GLB and adds the VRMC_vrm extension: humanoid bone map (Mixamo names ->
     VRM bones), the mouth expressions and the avatar's metadata.
  4. Renders <name>-vrm.png: the T-pose and the face with the mouth closed and open.

Usage:
  ~/apps/blender/blender -b --factory-startup --python-exit-code 1 \
      --python ~/3d/tools/vrm_export.py -- MODEL_DIR [--name NAME] [--out FILE.vrm]
      [--mouth 1.0] [--no-mouth] [--author NAME]
"""
import argparse, json, math, os, struct, subprocess, sys, time
import bpy
import numpy as np
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree

argv = sys.argv[sys.argv.index("--") + 1:]
ap = argparse.ArgumentParser()
ap.add_argument("model_dir")
ap.add_argument("--name")
ap.add_argument("--out")
ap.add_argument("--face-cuts", type=int, default=int(os.environ.get("VRM_FACE_CUTS", 2)),
                help="split the face's polygons this many times per edge for smoother expressions (0 = off)")
ap.add_argument("--mouth", type=float, default=1.0, help="how far the jaw opens (1 = about 18 degrees)")
ap.add_argument("--no-mouth", action="store_true")
ap.add_argument("--no-expressions", action="store_true",
                help="only the jaw (aa); no blink, mood or extra mouth shapes")
ap.add_argument("--author", default="make3d")
a = ap.parse_args(argv)
mdir = os.path.abspath(a.model_dir)
name = a.name or os.path.basename(mdir.rstrip("/"))
out_vrm = os.path.abspath(a.out or os.path.join(mdir, f"{name}.vrm"))
t0 = time.time()

MAX_BYTES = 25 * 1024 * 1024   # Open WebUI's limit (utils/voice_avatar.py)


def log(msg):
    print(f"[vrm {time.time() - t0:6.1f}s] {msg}", flush=True)


def select_only(*objs, active=None):
    if bpy.context.object and bpy.context.object.mode != "OBJECT":
        bpy.ops.object.mode_set(mode="OBJECT")
    bpy.ops.object.select_all(action="DESELECT")
    for o in objs:
        o.select_set(True)
    bpy.context.view_layer.objects.active = active or objs[0]


def smoothstep(e0, e1, x):
    t = np.clip((x - e0) / (e1 - e0), 0.0, 1.0)
    return t * t * (3 - 2 * t)


# ------------------------------------------------------------------ open
blend = os.path.join(mdir, f"{name}.blend")
if not os.path.isfile(blend):
    sys.exit(f"no {blend}: make the model with make3d or art3d first")
bpy.ops.wm.open_mainfile(filepath=blend)
rigs = [o for o in bpy.data.objects if o.type == "ARMATURE"]
if not rigs:
    sys.exit("this model has no skeleton (a prop, creature or --no-rig): only rigged characters can be voice avatars")
rig = rigs[0]
bodies = [o for o in bpy.data.objects if o.type == "MESH" and o.find_armature() is rig]
if not bodies:
    sys.exit("no mesh is skinned to the skeleton")
body = bodies[0]
for o in bodies[1:]:   # one mesh, so the mouth expression binds to one node
    select_only(body, o, active=body)
    bpy.ops.object.join()
bones = {b.name for b in rig.data.bones}
need = ["Hips", "Spine", "Head", "LeftArm", "RightArm", "LeftForeArm", "RightForeArm"]
missing = [b for b in need if b not in bones]
if missing:
    sys.exit(f"the skeleton is missing {', '.join(missing)}: was it made by make3d's rigger?")
if body.data.shape_keys:
    sys.exit("the mesh already has shape keys; re-run from the original make3d .blend")

V = np.array([v.co[:] for v in body.data.vertices])
lo, hi = V.min(0), V.max(0)
height = hi[2] - lo[2]
log(f"opened {name}: {len(V):,} vertices, {len(bones)} bones, {height:.2f} m tall")

VENV_PY = os.path.expanduser("~/3d/venv/bin/python")


def face_closeup_landmarks(cx, cz, size):
    """Render the face head-on (orthographic, `size` metres square around x=cx, z=cz) and run
    MediaPipe's face landmarker on it. Returns {name: (x, z)} in world metres, or None."""
    scene = bpy.context.scene
    scene.render.engine = "BLENDER_EEVEE"
    scene.view_settings.view_transform = "Standard"
    scene.render.resolution_x = scene.render.resolution_y = 768
    scene.render.film_transparent = False
    w = bpy.data.worlds.new("fl-w"); w.use_nodes = True
    w.node_tree.nodes["Background"].inputs[0].default_value = (0.5, 0.5, 0.52, 1)
    scene.world = w
    temp = []
    for rot, energy in (((60, 0, 0), 3.0), ((70, 0, 40), 1.2), ((70, 0, -40), 1.2)):
        sun = bpy.data.objects.new("fl-sun", bpy.data.lights.new("fl-sun", "SUN"))
        sun.data.energy = energy
        sun.rotation_euler = [math.radians(v) for v in rot]
        scene.collection.objects.link(sun); temp.append(sun)
    cam = bpy.data.objects.new("fl-cam", bpy.data.cameras.new("fl-cam"))
    cam.data.type = "ORTHO"; cam.data.ortho_scale = size
    cam.rotation_euler = (math.radians(90), 0, 0)
    cam.location = (cx, lo[1] - 5 * height, cz)
    scene.collection.objects.link(cam); temp.append(cam)
    scene.camera = cam
    png = out_vrm + ".face.png"
    scene.render.filepath = png
    try:
        bpy.ops.render.render(write_still=True)
        r = subprocess.run([VENV_PY, "-I", os.path.join(os.path.dirname(os.path.abspath(__file__)),
                            "face_landmarks.py"), png], capture_output=True, text=True, timeout=120)
        res = json.loads(r.stdout.strip().splitlines()[-1]) if r.stdout.strip() else {"ok": False, "error": r.stderr[-300:]}
    except Exception as e:   # no venv / MediaPipe: fall back to the body landmarks
        res = {"ok": False, "error": str(e)}
    finally:
        for o in temp:
            bpy.data.objects.remove(o, do_unlink=True)
        if os.path.exists(png) and not os.environ.get("VRM_KEEP_FACE_PNG"):
            os.remove(png)
    if not res.get("ok"):
        log(f"face landmarker: {res.get('error')}; using the body landmarks for expressions")
        return None
    pts = {k: (cx + (u - 0.5) * size, cz + (0.5 - v) * size) for k, (u, v) in res["points"].items()}
    log("face landmarker found eyes, brows and lips on a close-up render")
    return pts


# --------------------------------------------- face landmarks (before posing)
# The rigger rendered the un-posed mesh from the front with an orthographic camera framed on
# its bounds and saved where MediaPipe found the face; recover the same framing here.
face = None
jpath = os.path.join(mdir, f"{name}-joints.json")
if not a.no_mouth:
    if not os.path.isfile(jpath):
        log(f"no {os.path.basename(jpath)}: skipping the mouth (speech will use body motion only)")
    else:
        J = json.load(open(jpath))["body"]
        S = max(hi[0] - lo[0], height) * 1.1
        cx, cz = (lo[0] + hi[0]) / 2, (lo[2] + hi[2]) / 2
        bvh = BVHTree.FromPolygons([v.co.copy() for v in body.data.vertices],
                                   [p.vertices[:] for p in body.data.polygons])

        def xz(*names):
            u = sum(J[n][0] for n in names) / len(names)
            v = sum(J[n][1] for n in names) / len(names)
            return cx + (u - 0.5) * S, cz + (0.5 - v) * S

        def front_hit(x, z):
            return bvh.ray_cast(Vector((x, lo[1] - 1, z)), Vector((0, 1, 0)))[0]

        mx, mz = xz("mouth_l", "mouth_r")
        ez = xz("l_eye", "r_eye")[1]
        lx, rx = xz("l_ear")[0], xz("r_ear")[0]
        mouth = front_hit(mx, mz)
        conf = min(J[n][2] for n in ("mouth_l", "mouth_r", "l_eye", "r_eye"))
        d = ez - mz
        if mouth is None or d <= 0.01 * height or conf < 0.5:
            log("couldn't place the mouth on this model; skipping it (speech will use body motion only)")
        else:
            # Head depth from the mesh between the chin and the eyes (a ray's exit point is
            # unreliable: TRELLIS meshes often have inner surfaces). The jaw hinge sits just in
            # front of the ear, a little over half-way back.
            band = (np.abs(V[:, 0] - mx) < abs(lx - rx) * 0.6) & (V[:, 2] > mz - d) & (V[:, 2] < ez + 0.5 * d)
            back_y = np.percentile(V[band, 1], 98) if band.sum() > 10 else mouth.y + 3 * d
            face = {"mouth": mouth, "d": d, "eye_z": ez,
                    "eyes": [xz("l_eye"), xz("r_eye")], "corners": [xz("mouth_l"), xz("mouth_r")],
                    "mouth_half": abs(xz("mouth_l")[0] - xz("mouth_r")[0]) / 2,
                    "jaw_half": abs(lx - rx) / 2,
                    "pivot": Vector((mx, mouth.y + 0.55 * max(back_y - mouth.y, 2 * d), mz + 0.4 * d))}
            log(f"mouth at {mouth.x:+.3f}, {mouth.y:+.3f}, {mouth.z:.3f} m "
                f"(eyes {d * 100:.1f} cm above it)")
            if not a.no_expressions:
                face["fl"] = face_closeup_landmarks(mx, mz + 0.5 * d, 4.4 * d)

# ------------------------------------------------------------------ T-pose
select_only(rig)
bpy.ops.object.mode_set(mode="POSE")
for pb in rig.pose.bones:
    pb.matrix_basis = Matrix()
bpy.context.view_layer.update()
rig_inv = rig.matrix_world.inverted()


def aim(pb, direction):
    """Rotate a pose bone about its head so it points along a world direction."""
    bpy.context.view_layer.update()
    cur = rig.matrix_world.to_3x3() @ (pb.tail - pb.head)
    q = cur.rotation_difference(direction)
    if abs(q.angle) < 1e-4:
        return 0.0
    head = pb.head.copy()
    rot = (rig_inv.to_3x3() @ q.to_matrix() @ rig.matrix_world.to_3x3()).to_4x4()
    pb.matrix = Matrix.Translation(head) @ rot @ Matrix.Translation(-head) @ pb.matrix
    return math.degrees(q.angle)


raised = []
for side, sx in (("Left", 1), ("Right", -1)):   # the character faces -Y, so its left is +X
    across = Vector((sx, 0, 0))
    raised.append(aim(rig.pose.bones[f"{side}Arm"], across))
    for b in (f"{side}ForeArm", f"{side}Hand"):
        if b in bones:
            aim(rig.pose.bones[b], across)
bpy.context.view_layer.update()
log(f"arms raised {raised[0]:.0f} / {raised[1]:.0f} degrees into a T-pose")

# Bake the pose into the mesh and make it the skeleton's rest pose
bpy.ops.object.mode_set(mode="OBJECT")
mod = next(m for m in body.modifiers if m.type == "ARMATURE")
mod_name = mod.name
select_only(body)
bpy.ops.object.modifier_apply(modifier=mod_name)
select_only(rig)
bpy.ops.object.mode_set(mode="POSE")
bpy.ops.pose.select_all(action="SELECT")
bpy.ops.pose.armature_apply(selected=False)
bpy.ops.object.mode_set(mode="OBJECT")
mod = body.modifiers.new(mod_name, "ARMATURE")
mod.object = rig
if body.modifiers[0] != mod:   # keep the armature modifier first, as it was
    select_only(body)
    bpy.ops.object.modifier_move_to_index(modifier=mod.name, index=0)

# ------------------------------------------------------------ face expressions
# make3d faces are one painted surface (no eyelid or lip geometry), so each expression is a
# smooth deformation of regions placed from the landmarks: squashing the eye area closes
# the painted eye, lifting the mouth corners smiles. Deformations blend linearly, which
# suits players that mix moods at 30-80 % (Utsuwa) with lip sync and blinking.
EXPRESSION_KEYS = ["blink", "blinkLeft", "blinkRight", "happy", "angry", "sad", "relaxed", "surprised",
                   "oh", "ou", "ee", "ih"]


def face_geometry(face):
    """Eyes, brows and mouth as world (x, z) points: from the face landmarker's close-up when it
    found the face, else estimated from the rigger's body landmarks (eye centres, mouth corners)."""
    fl = face.get("fl")
    if fl:
        P = lambda k: fl[k]
        eyes = []
        for s in ("l", "r"):
            o, i, u, lw = P(f"{s}_eye_outer"), P(f"{s}_eye_inner"), P(f"{s}_eye_upper"), P(f"{s}_eye_lower")
            eyes.append({"c": ((o[0] + i[0]) / 2, (u[1] + lw[1]) / 2), "w": abs(o[0] - i[0]),
                         "h": max(abs(u[1] - lw[1]), 0.15 * abs(o[0] - i[0])), "lower": lw[1]})
        brows = [[P(f"{s}_brow_outer"), P(f"{s}_brow_mid"), P(f"{s}_brow_inner")] for s in ("l", "r")]
        corners = [P("mouth_l"), P("mouth_r")]
        up, dn = P("lip_upper_in"), P("lip_lower_in")
        mouth_c = ((up[0] + dn[0]) / 2, (up[1] + dn[1]) / 2)
    else:
        (elx, elz), (erx, erz) = face["eyes"]
        ipd = max(abs(elx - erx), 0.4 * face["d"])
        eyes = [{"c": (ex, ez), "w": 0.45 * ipd, "h": 0.16 * ipd, "lower": ez - 0.08 * ipd}
                for ex, ez in ((elx, elz), (erx, erz))]
        mid = (elx + erx) / 2
        brows = [[(ex + 0.3 * ipd * (1 if ex > mid else -1), ez + 0.33 * ipd), (ex, ez + 0.38 * ipd),
                  (ex - 0.25 * ipd * (1 if ex > mid else -1), ez + 0.36 * ipd)] for ex, ez in ((elx, elz), (erx, erz))]
        corners = list(face["corners"])
        mouth_c = ((corners[0][0] + corners[1][0]) / 2, (corners[0][1] + corners[1][1]) / 2)
    # the face is symmetric: level the mouth corners and centre them on the mouth
    cz = (corners[0][1] + corners[1][1]) / 2
    half = max(abs(corners[0][0] - corners[1][0]) / 2, 0.15 * abs(eyes[0]["c"][0] - eyes[1]["c"][0]))
    corners = [(mouth_c[0] + half, cz), (mouth_c[0] - half, cz)]
    return {"eyes": eyes, "brows": brows, "corners": corners, "mouth_c": mouth_c, "half": half,
            "mid_x": (eyes[0]["c"][0] + eyes[1]["c"][0]) / 2,
            "ipd": abs(eyes[0]["c"][0] - eyes[1]["c"][0]), "source": "face" if fl else "body"}


def make_expressions(body, V, jaw, face, head_w):
    x, y, z = V[:, 0], V[:, 1], V[:, 2]
    m, d = face["mouth"], face["d"]
    G = face_geometry(face)
    ipd, mid_x = max(G["ipd"], 0.4 * d), G["mid_x"]
    # front of the face only (-Y is forward): eyes sit a little behind the mouth surface
    front = 1 - smoothstep(m.y + 0.9 * d, m.y + 1.6 * d, y)
    gate = front * (smoothstep(0.25, 0.7, head_w) if head_w is not None else 1)

    def blob(cx, cz, rx, rz, inner=0.55):
        r = np.sqrt(((x - cx) / rx) ** 2 + ((z - cz) / rz) ** 2)
        return (1 - smoothstep(inner, 1.0, r)) * gate

    def eye_mask(e, grow=1.0):
        # from just under the lower lid up to (not including) the brow
        ex, ez = e["c"]
        return blob(ex, ez + 0.25 * e["h"], 0.75 * e["w"] * grow, max(1.6 * e["h"], 0.33 * e["w"]) * grow)

    def close_eye(k, amount):
        e = G["eyes"][k]
        line = e["lower"] + 0.2 * e["h"]          # the lids meet just above the lower lid
        D = np.zeros_like(V)
        D[:, 2] = eye_mask(e) * (line - z) * 0.92 * amount
        return D

    def widen_eye(k, amount):
        e = G["eyes"][k]
        D = np.zeros_like(V)
        D[:, 2] = eye_mask(e, 1.15) * (z - e["c"][1]) * 0.35 * amount
        return D

    def brows(lift_inner, lift_outer, squeeze=0.0):
        D = np.zeros_like(V)
        for pts in G["brows"]:
            for (bx, bz), lift in zip(pts, (lift_outer, (lift_inner + lift_outer) / 2, lift_inner)):
                w = blob(bx, bz, 0.28 * ipd, 0.16 * ipd, inner=0.3)
                D[:, 2] += w * d * lift
            ix = pts[2][0]
            D[:, 0] += blob(ix, pts[2][1], 0.25 * ipd, 0.16 * ipd, inner=0.3) * d * squeeze * np.sign(mid_x - ix)
        return D

    half = G["half"]
    rc = max(0.7 * half, 0.15 * ipd)
    mcx, mcz = G["mouth_c"]

    def corners(up, out):
        # Bend the whole lip line: lift grows with the square of the distance from the mouth's
        # centre (a smooth curve, not two separate bumps), fading out past the corners.
        D = np.zeros_like(V)
        mouth = blob(mcx, mcz, half * 1.75, 0.55 * d, inner=0.45)
        t = np.clip(np.abs(x - mcx) / half, 0, 1.4)
        D[:, 2] += mouth * d * up * t ** 2
        D[:, 0] += mouth * d * out * np.sign(x - mcx) * np.clip(t, 0, 1)
        return D

    def pucker(amount):
        D = np.zeros_like(V)
        lips = blob(mcx, mcz, half * 1.5, 0.45 * d, inner=0.35)
        D[:, 0] += lips * (mcx - x) * 0.45 * amount             # pull the corners in
        D[:, 1] += -lips * d * 0.12 * amount                     # push the lips forward
        return D

    def cheeks(up):
        D = np.zeros_like(V)
        for e in G["eyes"]:
            ex, ez = e["c"]
            D[:, 2] += blob(ex, ez - 0.5 * ipd, 0.38 * ipd, 0.3 * ipd, inner=0.3) * d * up
        return D

    both_closed = close_eye(0, 1) + close_eye(1, 1)
    shapes = {
        "blink": both_closed,
        "blinkLeft": close_eye(0, 1),
        "blinkRight": close_eye(1, 1),
        "happy": corners(0.17, 0.07) + cheeks(0.07) + 0.3 * both_closed,
        "angry": brows(-0.15, 0.03, squeeze=0.05) + corners(-0.08, 0) + 0.25 * both_closed,
        "sad": brows(0.15, -0.05) + corners(-0.12, -0.02) + 0.15 * both_closed,
        "relaxed": corners(0.07, 0.03) + 0.45 * both_closed,
        "surprised": brows(0.09, 0.06) + widen_eye(0, 1) + widen_eye(1, 1) + 0.35 * jaw,
        "oh": 0.65 * jaw + pucker(0.45),
        "ou": 0.3 * jaw + pucker(0.85),
        "ee": 0.2 * jaw + corners(0.03, 0.12),
        "ih": 0.35 * jaw + corners(0.01, 0.06),
    }
    for name_, D in shapes.items():
        sk = body.shape_key_add(name=name_, from_mix=False)
        sk.data.foreach_set("co", (V + D).ravel())
    moved = {k: int((np.linalg.norm(D, axis=1) > 0.0005).sum()) for k, D in shapes.items()}
    log(f"expression shape keys ({G['source']} landmarks): " + ", ".join(f"{k} {v:,}" for k, v in moved.items()))


# ------------------------------------------------------------------ mouth
FACE_CUTS = a.face_cuts


def subdivide_face(body, face, cuts):
    """Split the front of the face into smaller polygons (flat: the surface doesn't change, UVs
    and bone weights are interpolated). Game-ready heads have a few hundred vertices on the face,
    so bending the painted eyes and lips moved a handful of points and smeared the texture."""
    import bmesh
    m, d = face["mouth"], face["d"]
    half = max(face["jaw_half"], 2 * face["mouth_half"]) * 1.1
    bm = bmesh.new()
    bm.from_mesh(body.data)
    sel = [f for f in bm.faces
           if abs(f.calc_center_median().x - m.x) < half
           and m.z - 2.6 * d < f.calc_center_median().z < face["eye_z"] + 1.3 * d
           and f.calc_center_median().y < face["pivot"].y]
    edges = list({e for f in sel for e in f.edges})
    n0 = len(bm.verts)
    if edges:
        bmesh.ops.subdivide_edges(bm, edges=edges, cuts=cuts, use_grid_fill=True)
        bmesh.ops.triangulate(bm, faces=[f for f in bm.faces if len(f.verts) > 4])
    bm.to_mesh(body.data)
    body.data.update()
    log(f"face subdivided: {len(sel)} faces, +{len(bm.verts) - n0:,} vertices")
    bm.free()


def open_mouth(body, face):
    """Cut the painted face along the line between the lips, corner to corner, and put a dark
    mouth inside. Closed, the two edges of the cut sit on each other and nothing shows; when
    the jaw drops only the lower edge goes with it, so the mouth opens instead of the lips
    stretching down the chin. Returns (seam z, half width, interior vertex indices) or None."""
    import bmesh
    head = body.vertex_groups.get("Head")
    if head is None:
        log("no Head vertex group; the mouth stays painted shut")
        return None
    G = face_geometry(face)
    m, d = face["mouth"], face["d"]
    mcx, seam = G["mouth_c"]
    half = G["half"] * 0.95
    bm = bmesh.new()
    bm.from_mesh(body.data)
    region = [f for f in bm.faces
              if abs(f.calc_center_median().x - mcx) < half * 1.02
              and abs(f.calc_center_median().z - seam) < 0.35 * d
              and f.calc_center_median().y < m.y + 0.5 * d and f.normal.y < -0.2]
    geom = list({e for f in region for e in f.edges}) + region + list({v for f in region for v in f.verts})
    r = bmesh.ops.bisect_plane(bm, geom=geom, plane_co=(0, 0, seam), plane_no=(0, 0, 1))
    slit = [e for e in r["geom_cut"] if isinstance(e, bmesh.types.BMEdge)
            and all(abs(v.co.x - mcx) < half * 0.98 for v in e.verts) and len(e.link_faces) == 2]
    if len(slit) < 4:
        bm.free()
        log("couldn't cut the mouth open on this face; it stays painted shut")
        return None
    bmesh.ops.split_edges(bm, edges=slit)

    # the inside: a dark pocket behind the lips, curving back towards the corners; its lower
    # half goes with the jaw (the weights are set by the caller)
    bm.verts.ensure_lookup_table()
    n0 = len(bm.verts)
    dl = bm.verts.layers.deform.verify()
    mat_i = len(body.data.materials)   # dark inside; mat_i + 1: the upper teeth
    nx = 10
    # rows from above the cut (hidden behind the upper lip) down to inside the chin; the first
    # two bands are the upper teeth, showing just under the lip when the mouth opens
    zs = [seam + 0.3 * d, seam + 0.06 * d, seam - 0.07 * d, seam - 0.25 * d, seam - 0.42 * d, seam - 0.58 * d]
    nz = len(zs) - 1
    grid = []
    for j, zz in enumerate(zs):
        row = []
        for i in range(nx + 1):
            u = -1 + 2 * i / nx
            # teeth (the first two bands) a little behind the lips, the dark inside further back
            v = bm.verts.new((mcx + u * half * 1.1, m.y + (0.3 if j < 3 else 0.42) * d + 0.6 * d * u * u, zz))
            v[dl][head.index] = 1.0
            row.append(v)
        grid.append(row)
    for j in range(nz):
        for i in range(nx):
            f = bm.faces.new((grid[j][i], grid[j][i + 1], grid[j + 1][i + 1], grid[j + 1][i]))
            f.material_index = mat_i + (1 if j < 2 and abs(i - nx / 2) < nx / 2 - 1 else 0)
            f.smooth = True
    bm.normal_update()
    inner = [f for f in bm.faces if f.material_index >= mat_i]
    for f in inner:
        if f.normal.y > 0:   # face the front, so it shows through the opening
            f.normal_flip()
    n1 = len(bm.verts)
    bm.to_mesh(body.data)
    body.data.update()
    bm.free()
    mat = bpy.data.materials.new("mouth")
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    bsdf.inputs["Base Color"].default_value = (0.06, 0.015, 0.015, 1)
    bsdf.inputs["Roughness"].default_value = 1.0
    body.data.materials.append(mat)
    teeth = bpy.data.materials.new("teeth")
    teeth.use_nodes = True
    tb = teeth.node_tree.nodes.get("Principled BSDF")
    tb.inputs["Base Color"].default_value = (0.38, 0.35, 0.31, 1)   # in the mouth's shadow, not white
    tb.inputs["Roughness"].default_value = 0.6
    body.data.materials.append(teeth)
    log(f"mouth cut open: {len(slit)} edges along the lips, {half * 200:.1f} cm wide")
    return seam, half, np.arange(n0, n1)


if face:
    if FACE_CUTS:
        subdivide_face(body, face, FACE_CUTS)
    slit = open_mouth(body, face) if FACE_CUTS else None
    V = np.array([v.co[:] for v in body.data.vertices])   # head verts don't move in the T-pose
    m, d, pv = face["mouth"], face["d"], face["pivot"]
    head_g = body.vertex_groups.get("Head")
    hw = np.zeros(len(V))
    if head_g:
        gi = head_g.index
        for v in body.data.vertices:
            for g in v.groups:
                if g.group == gi:
                    hw[v.index] = g.weight
    x, y, z = V[:, 0], V[:, 1], V[:, 2]
    G0 = face_geometry(face)
    # The jaw is everything below a plane through the lips and the hinge, in front of the
    # hinge: the cut rises from the lip line towards the hinge as it goes back into the cheeks.
    back = np.clip((y - m.y) / max(pv.y - m.y, 1e-4), 0, 1)
    cut = m.z + (pv.z - m.z) * back - 0.02 * d
    w = smoothstep(cut + 0.02 * d, cut - 0.22 * d, z)               # 0 on the upper lip, 1 below
    w *= 1 - smoothstep(face["mouth_half"] * 1.4, max(face["jaw_half"], face["mouth_half"] * 2) * 1.05,
                        np.abs(x - m.x))                            # across the face
    w *= 1 - smoothstep(pv.y - 0.2 * d, pv.y + 0.3 * d, y)           # front of the head only
    w *= smoothstep(m.z - 2.4 * d, m.z - 1.6 * d, z)                 # not the chest under a beard
    w *= smoothstep(0.25, 0.7, hw) if head_g else 1                  # the neck stays put
    if slit:
        # Each side of the cut by the faces it belongs to: the lower lip opens fully in the
        # middle, tapering to the corners (a lens); the upper lip stays where it is.
        seam, half, inner = slit
        P = body.data.polygons
        fc = np.zeros(len(P) * 3)
        P.foreach_get("center", fc)
        fz = fc[2::3]
        acc, cnt = np.zeros(len(V)), np.zeros(len(V))
        for p in P:
            for vi in p.vertices:
                acc[vi] += fz[p.index]; cnt[vi] += 1
        below = acc / np.maximum(cnt, 1) < seam
        lens = 1 - smoothstep(0.45 * half, 1.0 * half, np.abs(x - G0["mouth_c"][0]))
        near = (np.abs(z - seam) < 0.6 * d) & (y < m.y + 0.6 * d)
        w = np.where(near & below, np.maximum(w, lens), w)
        w = np.where(near & ~below & (z > seam - 0.02 * d), np.minimum(w, 0), w)
        # the pocket: its top stays with the upper teeth, the bottom goes with the jaw
        w[inner] = np.clip((seam - 0.1 * d - z[inner]) / (0.4 * d), 0, 1)
    angle = math.radians(11 if slit else 18) * a.mouth   # an open mouth shows far more than a stretch
    moved = int((w > 0.05).sum())
    if moved < 20:
        log("the mouth region has almost no vertices; skipping it")
        face = None
    else:
        body.shape_key_add(name="Basis", from_mix=False)
        sk = body.shape_key_add(name="aa", from_mix=False)
        rel = V - np.array(pv[:])
        ang = angle * w
        c, s = np.cos(ang), np.sin(ang)
        # rotate about +X through the hinge: the chin (forward = -Y, down) swings down and back
        ny = rel[:, 1] * c - rel[:, 2] * s
        nz = rel[:, 1] * s + rel[:, 2] * c
        newco = V.copy()
        newco[:, 1] = ny + pv.y
        newco[:, 2] = nz + pv.z
        sk.data.foreach_set("co", newco.ravel())
        drop = (V[:, 2] - newco[:, 2]).max()
        log(f"jaw-drop shape key: {moved:,} vertices, chin drops up to {drop * 100:.1f} cm")
        if not a.no_expressions:
            make_expressions(body, V, newco - V, face, hw if head_g else None)

# ------------------------------------------------------------ stand on the floor
# VRM apps put y = 0 on the floor and scale animation hip movement by the rest hips height,
# so the feet must touch 0 and the hips sit over the origin (make3d centres the mesh).
deps = bpy.context.evaluated_depsgraph_get()
ev = body.evaluated_get(deps)
mw = body.matrix_world
low = min((mw @ v.co).z for v in ev.data.vertices)
hips_w = rig.matrix_world @ rig.data.bones["Hips"].head_local
shift = Vector((-hips_w.x, -hips_w.y, -low))
for o in {rig, body}:
    if o.parent is None or o.parent not in (rig, body):
        o.location += shift
bpy.context.view_layer.update()
log(f"moved onto the floor: {tuple(round(c, 3) for c in shift)}")

# ------------------------------------------------------------------ export GLB
tmp_glb = out_vrm + ".tmp.glb"
select_only(body, rig, active=rig)
bpy.ops.export_scene.gltf(filepath=tmp_glb, export_format="GLB", use_selection=True,
                          export_animations=False, export_morph=True, export_morph_normal=False,
                          export_skins=True, export_yup=True, export_apply=False)
log("exported GLB")

# ------------------------------------------------------------------ VRM extension
raw = open(tmp_glb, "rb").read()
os.remove(tmp_glb)
magic, version, total = struct.unpack_from("<3I", raw)
jlen, jtype = struct.unpack_from("<2I", raw, 12)
gl = json.loads(raw[20:20 + jlen])
blen, btype = struct.unpack_from("<2I", raw, 20 + jlen)
bin_chunk = raw[28 + jlen:28 + jlen + blen]

node_of = {n.get("name"): i for i, n in enumerate(gl["nodes"])}
VRM_BONES = {"Hips": "hips", "Spine": "spine", "Spine1": "chest", "Spine2": "upperChest",
             "Neck": "neck", "Head": "head"}
for side, s in (("Left", "left"), ("Right", "right")):
    VRM_BONES.update({f"{side}Shoulder": f"{s}Shoulder", f"{side}Arm": f"{s}UpperArm",
                      f"{side}ForeArm": f"{s}LowerArm", f"{side}Hand": f"{s}Hand",
                      f"{side}UpLeg": f"{s}UpperLeg", f"{side}Leg": f"{s}LowerLeg",
                      f"{side}Foot": f"{s}Foot", f"{side}ToeBase": f"{s}Toes"})
    for f, parts in (("Thumb", ("Metacarpal", "Proximal", "Distal")),
                     ("Index", ("Proximal", "Intermediate", "Distal")),
                     ("Middle", ("Proximal", "Intermediate", "Distal")),
                     ("Ring", ("Proximal", "Intermediate", "Distal")),
                     ("Pinky", ("Proximal", "Intermediate", "Distal"))):
        vf = "Little" if f == "Pinky" else f
        for i, p in enumerate(parts):
            VRM_BONES[f"{side}Hand{f}{i + 1}"] = f"{s}{vf}{p}"
human = {}
for src, dst in VRM_BONES.items():
    if src in node_of:
        human[dst] = {"node": node_of[src]}
# VRM needs a finger's earlier joints whenever it has a later one
for s in ("left", "right"):
    for f, parts in (("Thumb", ("Metacarpal", "Proximal", "Distal")),) + tuple(
            (f, ("Proximal", "Intermediate", "Distal")) for f in ("Index", "Middle", "Ring", "Little")):
        names = [f"{s}{f}{p}" for p in parts]
        for i, n in enumerate(names):
            if n in human and not all(m in human for m in names[:i]):
                del human[n]
for req in ("hips", "spine", "head", "leftUpperArm", "leftLowerArm", "leftHand", "rightUpperArm",
            "rightLowerArm", "rightHand", "leftUpperLeg", "leftLowerLeg", "leftFoot",
            "rightUpperLeg", "rightLowerLeg", "rightFoot"):
    if req not in human:
        sys.exit(f"exported skeleton has no {req} bone")

vrm = {
    "specVersion": "1.0",
    "meta": {
        "name": name, "version": "1", "authors": [a.author],
        "licenseUrl": "https://vrm.dev/licenses/1.0/",
        "avatarPermission": "onlyAuthor", "allowExcessivelyViolentUsage": False,
        "allowExcessivelySexualUsage": False, "commercialUsage": "personalNonProfit",
        "allowPoliticalOrReligiousUsage": False, "allowAntisocialOrHateUsage": False,
        "creditNotation": "unnecessary", "allowRedistribution": False, "modification": "allowModification",
    },
    "humanoid": {"humanBones": human},
}
if face:
    mesh_node = next(i for i, n in enumerate(gl["nodes"]) if "mesh" in n
                     and "aa" in (gl["meshes"][n["mesh"]].get("extras", {}).get("targetNames") or []))
    names = gl["meshes"][gl["nodes"][mesh_node]["mesh"]]["extras"]["targetNames"]

    def expr(binds, **over):
        e = {"morphTargetBinds": [{"node": mesh_node, "index": names.index(k), "weight": w} for k, w in binds],
             "isBinary": False, "overrideBlink": "none", "overrideLookAt": "none", "overrideMouth": "none"}
        e.update(over)
        return e

    if all(k in names for k in EXPRESSION_KEYS):
        preset = {"aa": expr([("aa", 1.0)])}
        for k in ("oh", "ou", "ee", "ih", "blink", "blinkLeft", "blinkRight"):
            preset[k] = expr([(k, 1.0)])
        # moods already narrow the eyes, so a full blink on top would push the lids too far
        for k in ("happy", "angry", "sad", "relaxed", "surprised"):
            preset[k] = expr([(k, 1.0)], overrideBlink="blend")
    else:
        # jaw only: other vowels get the same jaw opened by different amounts
        preset = {v: expr([("aa", wt)]) for v, wt in
                  (("aa", 1.0), ("oh", 0.75), ("ou", 0.45), ("ee", 0.35), ("ih", 0.3))}
    vrm["expressions"] = {"preset": preset}
gl.setdefault("extensionsUsed", [])
if "VRMC_vrm" not in gl["extensionsUsed"]:
    gl["extensionsUsed"].append("VRMC_vrm")
gl.setdefault("extensions", {})["VRMC_vrm"] = vrm
gl.setdefault("asset", {})["generator"] = "make3d vrm_export.py + " + gl.get("asset", {}).get("generator", "")

js = json.dumps(gl, separators=(",", ":")).encode()
js += b" " * (-len(js) % 4)
bin_chunk += b"\0" * (-len(bin_chunk) % 4)
data = (struct.pack("<3I", 0x46546C67, 2, 12 + 8 + len(js) + 8 + len(bin_chunk))
        + struct.pack("<2I", len(js), 0x4E4F534A) + js
        + struct.pack("<2I", len(bin_chunk), 0x004E4942) + bin_chunk)
if len(data) > MAX_BYTES:
    log(f"warning: {len(data) / 2**20:.1f} MiB is over Open WebUI's 25 MiB avatar limit; "
        "re-make the model with a smaller --tex")
with open(out_vrm, "wb") as f:
    f.write(data)
log(f"wrote {out_vrm} ({len(data) / 2**20:.1f} MiB, {len(human)} humanoid bones, "
    f"mouth {'yes' if face else 'no'})")

# ------------------------------------------------------------------ check render
scene = bpy.context.scene
scene.render.engine = "BLENDER_EEVEE"
scene.view_settings.view_transform = "Standard"
scene.render.resolution_x, scene.render.resolution_y = 900, 900
scene.render.film_transparent = False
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
renders = []


def shot(path, center, size, res):
    scene.render.resolution_x = scene.render.resolution_y = res
    cam.data.ortho_scale = size
    # centres are in the mesh's own coordinates, from before it was moved onto the floor
    cam.location = (center[0] + shift.x, lo[1] - 5 * height, center[1] + shift.z)
    scene.render.filepath = path
    bpy.ops.render.render(write_still=True)
    renders.append(path)


depsgraph_v = np.array([v.co[:] for v in body.data.vertices])
blo, bhi = depsgraph_v.min(0), depsgraph_v.max(0)
tmpdir = os.path.dirname(out_vrm)
shot(os.path.join(tmpdir, ".vrm-tpose.png"), ((blo[0] + bhi[0]) / 2, (blo[2] + bhi[2]) / 2),
     max(bhi[0] - blo[0], bhi[2] - blo[2]) * 1.05, 900)
if face:
    fc = (face["mouth"].x, face["mouth"].z + 0.4 * face["d"])
    fs = face["d"] * 6.5
    keys = body.data.shape_keys.key_blocks
    keys["aa"].value = 0.0
    shot(os.path.join(tmpdir, ".vrm-closed.png"), fc, fs, 450)
    keys["aa"].value = 0.7   # the most Open WebUI opens it
    shot(os.path.join(tmpdir, ".vrm-open.png"), fc, fs, 450)
    keys["aa"].value = 0.0

# Stitch: T-pose on the left, closed over open on the right
imgs = [bpy.data.images.load(p) for p in renders]
W = 900 + (450 if face else 0)
sheet = np.zeros((900, W, 4), dtype=np.float32)
def paste(img, x0, y0):   # y0 from the bottom (Blender images are stored bottom-up)
    w, h = img.size
    px = np.array(img.pixels[:], dtype=np.float32).reshape(h, w, 4)
    sheet[y0:y0 + h, x0:x0 + w] = px
paste(imgs[0], 0, 0)
if face:
    paste(imgs[2], 900, 0)     # open, bottom
    paste(imgs[1], 900, 450)   # closed, top
out_img = bpy.data.images.new("vrm-sheet", W, 900, alpha=True)
out_img.pixels.foreach_set(sheet.ravel())
sheet_png = os.path.join(mdir, f"{name}-vrm.png")
out_img.filepath_raw = sheet_png
out_img.file_format = "PNG"
out_img.save()
for p in renders:
    os.remove(p)
log(f"rendered {sheet_png}")
print(f"VRM_DONE {out_vrm} bones={len(human)} mouth={'yes' if face else 'no'} mib={len(data) / 2**20:.1f}")
