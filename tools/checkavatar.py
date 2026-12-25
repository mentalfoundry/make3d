#!/usr/bin/env python3
"""Quality check for a template human's voice avatar: does it hold together when it moves?

Plays the T-pose and every clip in voice-animations/ with three-vrm (what web apps use, spring
bones included), takes the mesh as it really is at a few moments of each, and looks for:
  cut edge   an edge where skin was removed under clothes, now on show (a foot off its leg)
  skin       skin coming through the cloth over it
  hole       a hole in the clothes
  stretched  cloth pulled out into strings or sheets
  loose      a piece of clothing floating off the body
  hand       a hand sunk into the clothes
  hair       long hair sunk into the clothes
Writes <name>-check.png (the worst moments, faults circled) and <name>-check.json.

  checkavatar sydney-human              # ~/3d/out/sydney-human/sydney-human.vrm
  checkavatar a/folder/x.vrm --clips out/mira/voice-animations --strict   # exit 1 if it finds any

makevrm runs it on every template human (--no-check skips it). TRELLIS characters are one closed
mesh, clothes and all: there is nothing here to check on them.
"""
import argparse, base64, glob, io, json, os, re, subprocess, sys, tempfile, time

TOOLS = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, TOOLS)
import vrma_preview  # noqa: E402

HOME3D = os.path.dirname(TOOLS)
BLENDER = os.environ.get("BLENDER") or os.path.expanduser("~/apps/blender/blender")
KINDS = ("cut edge", "skin", "hole", "stretched", "loose", "hand", "hair")
SAY = {"cut edge": "cut edge of the skin on show", "skin": "skin through the clothes",
       "hole": "hole in the clothes", "stretched": "cloth stretched", "loose": "loose piece of clothing",
       "hand": "hand inside the clothes", "hair": "hair sunk into the clothes"}
VIEW = (300, 400)

PAGE = r"""<!doctype html><html><head><meta charset="utf-8">
<script type="importmap">{"imports":{"three":"/vendor/three.module.js",
"three/GLTFLoader":"/vendor/GLTFLoader.js","@pixiv/three-vrm":"/vendor/three-vrm.module.min.js",
"@pixiv/three-vrm-animation":"/vendor/three-vrm-animation.module.min.js"}}</script></head>
<body><script type="module">
import * as THREE from 'three';
import { GLTFLoader } from 'three/GLTFLoader';
import { VRMLoaderPlugin, VRMUtils } from '@pixiv/three-vrm';
import { VRMAnimationLoaderPlugin, createVRMAnimationClip } from '@pixiv/three-vrm-animation';
const job = await (await fetch('/job.json')).json();
const send = async (body) => fetch('/result', {method: 'POST', body: JSON.stringify(body)});
const b64 = (arr) => { const u = new Uint8Array(arr.buffer); let s = '';
  for (let i = 0; i < u.length; i += 32768) s += String.fromCharCode.apply(null, u.subarray(i, i + 32768));
  return btoa(s); };
try {
  const [W, H] = job.view;
  const renderer = new THREE.WebGLRenderer({antialias: true, preserveDrawingBuffer: true});
  renderer.setSize(W, H); renderer.outputColorSpace = THREE.SRGBColorSpace;
  const scene = new THREE.Scene(); scene.background = new THREE.Color(0x8a8a90);
  scene.add(new THREE.HemisphereLight(0xffffff, 0x667788, 2.6));
  const sun = new THREE.DirectionalLight(0xffffff, 1.6); scene.add(sun);
  const loader = new GLTFLoader();
  loader.register((p) => new VRMLoaderPlugin(p));
  loader.register((p) => new VRMAnimationLoaderPlugin(p));
  const gltf = await loader.loadAsync('/model.vrm');
  const vrm = gltf.userData.vrm;
  VRMUtils.rotateVRM0(vrm); scene.add(vrm.scene); vrm.update(0);
  const parts = [];
  vrm.scene.traverse((o) => { if (o.isMesh) {
    const at = gltf.parser.associations.get(o) || {};
    parts.push({mesh: o, name: at.meshes !== undefined ? gltf.parser.json.meshes[at.meshes].name : o.name});
  } });
  const meta = parts.map(({mesh, name}) => {
    const g = mesh.geometry, n = g.attributes.position.count, bone = new Int32Array(n).fill(-1);
    if (mesh.isSkinnedMesh) for (let i = 0; i < n; i++) {
      let best = -1;
      for (let k = 0; k < 4; k++) { const w = g.attributes.skinWeight.getComponent(i, k);
        if (w > best) { best = w; bone[i] = g.attributes.skinIndex.getComponent(i, k); } } }
    return {name, count: n, index: b64(new Int32Array(g.index ? g.index.array : [...Array(n).keys()])),
            bone: b64(bone), bones: mesh.isSkinnedMesh ? mesh.skeleton.bones.map((b) => b.name) : []};
  });
  const total = meta.reduce((a, m) => a + m.count, 0);
  const head = vrm.humanoid.getRawBoneNode('head').getWorldPosition(new THREE.Vector3()).y;
  const cam = new THREE.PerspectiveCamera(30, W / H, 0.05, 50);
  const frames = [], v = new THREE.Vector3();
  const grab = (clip, t) => {
    scene.updateMatrixWorld(true);
    const out = new Float32Array(total * 3); let k = 0;
    for (const {mesh} of parts) for (let i = 0, n = mesh.geometry.attributes.position.count; i < n; i++) {
      mesh.getVertexPosition(i, v).applyMatrix4(mesh.matrixWorld);
      out[k++] = v.x; out[k++] = v.y; out[k++] = v.z; }
    const views = [];
    for (const a of job.angles) {
      const d = head * 2.55, r = a * Math.PI / 180;
      cam.position.set(Math.sin(r) * d, head * 0.62, Math.cos(r) * d); cam.lookAt(0, head * 0.56, 0);
      sun.position.copy(cam.position).add(new THREE.Vector3(0.5, 1, 0));
      cam.updateMatrixWorld(true); renderer.render(scene, cam);
      const m = new THREE.Matrix4().multiplyMatrices(cam.projectionMatrix, cam.matrixWorldInverse);
      views.push({matrix: m.elements.slice(), eye: cam.position.toArray(), img: renderer.domElement.toDataURL('image/jpeg', 0.85)});
    }
    frames.push({clip, t, pos: b64(out), views});
  };
  grab('T-pose', 0);
  for (const a of job.anims) {
    const mixer = new THREE.AnimationMixer(vrm.scene);
    const clip = createVRMAnimationClip((await loader.loadAsync(a.url)).userData.vrmAnimations[0], vrm);
    mixer.clipAction(clip).play();
    const end = Math.min(clip.duration, job.longest), at = job.at.map((f) => f * end);
    let t = 0, k = 0;     // stepped through, so hair and skirt swing as they would
    mixer.update(0); vrm.springBoneManager?.reset(); vrm.update(0);
    while (k < at.length) { mixer.update(1 / 30); vrm.update(1 / 30); t += 1 / 30;
      if (t >= at[k]) { grab(a.name, t); k++; } }
    mixer.stopAllAction(); mixer.uncacheRoot(vrm.scene);
  }
  await send({ok: true, meta, frames});
} catch (e) { await send({ok: false, error: String(e && e.stack || e)}); }
</script></body></html>"""


def kind_of(mesh):
    """What a mesh of a template human is, by its name (MakeHuman's assets keep theirs)."""
    n = mesh.lower()
    if n == "base":
        return "skin"
    if re.match(r"(eyelashes|eyebrow|high-poly|low-poly|teeth|tongue|glasses|tusk)", n):
        return "face"
    if "beard" in n or re.match(r"(hair|long|short|bob|afro|braid|ponytail)\d*$", n):
        return "hair"
    return "cloth"


def check(vrm, clips, jobs=6):
    """Returns (faults, frames): the faults worst first, and the moments with their pictures."""
    import numpy as np
    files, anims = {}, []
    for i, p in enumerate(clips):
        files[f"/a{i}.vrma"] = p
        anims.append({"url": f"/a{i}.vrma", "name": os.path.splitext(os.path.basename(p))[0]})
    r = vrma_preview._run(vrm, {"anims": anims, "view": VIEW, "angles": [0, 60, 180, -60], "longest": 8,
                                "at": [0.2, 0.5, 0.8]}, files, None, page=PAGE)
    raw = lambda s, t: np.frombuffer(base64.b64decode(s), t)
    kinds = [kind_of(m["name"]) for m in r["meta"]]
    if "skin" not in kinds or "cloth" not in kinds:
        return None, []
    base, tri, kind, bone = 0, [], [], []
    for m, k in zip(r["meta"], kinds):
        t = raw(m["index"], np.int32).reshape(-1, 3)
        tri.append(t + base)
        kind.append(np.full(len(t), ("skin", "cloth", "hair", "face").index(k)))
        bone += [m["bones"][b] if b >= 0 else "" for b in raw(m["bone"], np.int32)]
        base += m["count"]
    with tempfile.TemporaryDirectory(prefix="checkavatar-") as td:
        np.savez(os.path.join(td, "in.npz"), tri=np.concatenate(tri), kind=np.concatenate(kind), bone=np.array(bone),
                 pos=np.stack([raw(f["pos"], np.float32).reshape(-1, 3) for f in r["frames"]]))
        jobs = min(jobs, len(r["frames"]))
        ps = [subprocess.Popen([BLENDER, "-b", "--factory-startup", "--python-exit-code", "1", "--python",
                                os.path.join(TOOLS, "check_mesh.py"), "--", td, str(j), str(jobs)],
                               stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True) for j in range(jobs)]
        found = []
        logs = [p.communicate()[0] for p in ps]
        for j, p in enumerate(ps):
            if p.returncode != 0:
                raise RuntimeError("check_mesh.py failed:\n" + logs[j][-2000:])
            found += json.load(open(os.path.join(td, f"out{j}.json")))
    for f in found:
        f["clip"], f["t"] = r["frames"][f["frame"]]["clip"], round(r["frames"][f["frame"]]["t"], 1)
    found.sort(key=lambda f: -f["score"])
    return found, r["frames"]


def sheet(found, frames, path, most=10):
    """The worst moments, one of each fault and place first, each circled in the clearest view."""
    import numpy as np
    from PIL import Image, ImageDraw
    W, H = VIEW
    picks, seen = [], set()
    for again in (False, True):
        for f in found:
            key = (f["kind"], f["where"])
            if len(picks) < most and f not in picks and (again or key not in seen):
                seen.add(key)
                picks.append(f)
    cols = min(5, max(1, len(picks)))
    im = Image.new("RGB", (cols * W, max(1, -(-len(picks) // cols)) * (H + 34)), (22, 24, 28))
    d = ImageDraw.Draw(im)
    for k, f in enumerate(picks):
        p, n = np.array(f["at"]), np.array(f["normal"])
        v = max(frames[f["frame"]]["views"], key=lambda v: (np.array(v["eye"]) - p) @ n / np.linalg.norm(np.array(v["eye"]) - p))
        x, y = k % cols * W, k // cols * (H + 34)
        im.paste(Image.open(io.BytesIO(base64.b64decode(v["img"].split(",")[1]))).convert("RGB"), (x, y + 34))
        c = np.array(v["matrix"]).reshape(4, 4).T @ np.append(p, 1)
        cx, cy = x + (c[0] / c[3] + 1) / 2 * W, y + 34 + (1 - c[1] / c[3]) / 2 * H
        d.ellipse((cx - 22, cy - 22, cx + 22, cy + 22), outline=(255, 40, 40), width=3)
        d.text((x + 5, y + 3), f"{f['kind']}: {f['where']}", fill=(255, 190, 120))
        d.text((x + 5, y + 17), f"{f['clip']} {f['t']} s", fill=(200, 200, 200))
    im.save(path)


def report(vrm, clips, out=None):
    """Check a VRM, write the two files beside it (or at out), print a summary. Returns the
    faults ([] is good), or None if there was nothing to check."""
    t0 = time.time()
    found, frames = check(vrm, clips)
    if found is None:
        print("  check: skin and clothes are one mesh; nothing to check")
        return None
    out = out or os.path.splitext(vrm)[0] + "-check"
    groups = {}
    for f in found:
        g = groups.setdefault((f["kind"], f["where"]), {"kind": f["kind"], "where": f["where"], "score": 0, "clips": []})
        g["score"] = max(g["score"], f["score"])
        if f["clip"] not in g["clips"]:
            g["clips"].append(f["clip"])
    groups = sorted(groups.values(), key=lambda g: (-len(g["clips"]) * g["score"]))
    json.dump({"moments": len(frames), "faults": groups, "all": found}, open(out + ".json", "w"), indent=1)
    if os.path.exists(out + ".png"):
        os.remove(out + ".png")
    n = len({f["clip"] for f in frames})
    if not found:
        print(f"  check: no faults in {n} clips ({time.time() - t0:.0f} s)")
        return found
    sheet(found, frames, out + ".png")
    print(f"  check: {len(groups)} thing{'s' * (len(groups) > 1)} to look at in {n} clips ({time.time() - t0:.0f} s): {out}.png")
    for g in groups[:12]:
        cl = g["clips"]
        print(f"    {SAY[g['kind']]}, {g['where']}: " + (", ".join(cl) if len(cl) < 5 else f"{len(cl)} clips"))
    return found


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("vrm", help="VRM file, or model name in ~/3d/out")
    ap.add_argument("--clips", help="folder of .vrma clips (default: voice-animations beside the VRM)")
    ap.add_argument("-o", "--out", help="where to write, without the extension (default: <vrm>-check)")
    ap.add_argument("--strict", action="store_true", help="exit 1 if anything is found")
    a = ap.parse_args()
    vrm = vrma_preview.resolve_vrm(a.vrm)
    cd = os.path.expanduser(a.clips) if a.clips else os.path.join(os.path.dirname(vrm), "voice-animations")
    found = report(vrm, sorted(glob.glob(os.path.join(glob.escape(cd), "*.vrma"))), a.out)
    if a.strict and found:
        sys.exit(1)


if __name__ == "__main__":
    main()
