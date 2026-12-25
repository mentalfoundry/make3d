#!/usr/bin/env python3
"""Keep a template human's hands out of its clothes: fit body clips (.vrma) to the avatar.

A clip only says how the bones turn, so on a wider hip or a full skirt a hand that rested on the
thigh ends up inside it. This plays each clip on the avatar with three-vrm, finds where a hand is
inside the body or clothes, and swings that arm out from the shoulder, smoothly, just enough to
clear them. Clips with nothing in the way stay as they are.

  fitclips sydney-human                        # the clips in its voice-animations/
  fitclips main.vrm looks/office.vrm --clips out/mira/voice-animations   # clear of every outfit

What was added is noted in the clip itself, and taken out again before fitting it anew, so clips
can be fitted any number of times. makevrm and makepack do it by themselves.
"""
import argparse, base64, glob, json, math, os, struct, subprocess, sys, tempfile, time

TOOLS = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, TOOLS)
import vrma_preview  # noqa: E402

BLENDER = os.environ.get("BLENDER") or os.path.expanduser("~/apps/blender/blender")
SIDES = ("left", "right")
STEP = 0.1      # seconds between the moments looked at

PAGE = r"""<!doctype html><html><head><meta charset="utf-8">
<script type="importmap">{"imports":{"three":"/vendor/three.module.js",
"three/GLTFLoader":"/vendor/GLTFLoader.js","@pixiv/three-vrm":"/vendor/three-vrm.module.min.js",
"@pixiv/three-vrm-animation":"/vendor/three-vrm-animation.module.min.js"}}</script></head>
<body><script type="module">
import * as THREE from 'three';
import { GLTFLoader } from 'three/GLTFLoader';
import { VRMLoaderPlugin } from '@pixiv/three-vrm';
import { VRMAnimationLoaderPlugin, createVRMAnimationClip } from '@pixiv/three-vrm-animation';
const job = await (await fetch('/job.json')).json();
const send = async (body) => fetch('/result', {method: 'POST', body: JSON.stringify(body)});
const b64 = (arr) => { const u = new Uint8Array(arr.buffer, arr.byteOffset, arr.byteLength); let s = '';
  for (let i = 0; i < u.length; i += 32768) s += String.fromCharCode.apply(null, u.subarray(i, i + 32768));
  return btoa(s); };
try {
  const scene = new THREE.Scene(), loader = new GLTFLoader();
  loader.register((p) => new VRMLoaderPlugin(p));
  loader.register((p) => new VRMAnimationLoaderPlugin(p));
  const gltf = await loader.loadAsync('/model.vrm'), vrm = gltf.userData.vrm;
  scene.add(vrm.scene); vrm.update(0); scene.updateMatrixWorld(true);
  const parts = [];
  vrm.scene.traverse((o) => { if (o.isSkinnedMesh) parts.push(o); });
  const meta = parts.map((o) => {
    const g = o.geometry, n = g.attributes.position.count;
    const pos = new Float32Array(n * 3), idx = new Int32Array(n * 4), wgt = new Float32Array(n * 4);
    for (let i = 0; i < n; i++) {
      for (let k = 0; k < 3; k++) pos[i * 3 + k] = g.attributes.position.getComponent(i, k);
      for (let k = 0; k < 4; k++) { idx[i * 4 + k] = g.attributes.skinIndex.getComponent(i, k);
        wgt[i * 4 + k] = g.attributes.skinWeight.getComponent(i, k); } }
    const at = gltf.parser.associations.get(o) || {};
    return {name: at.meshes !== undefined ? gltf.parser.json.meshes[at.meshes].name : o.name, pos: b64(pos), idx: b64(idx), wgt: b64(wgt),
            tri: b64(new Int32Array(g.index ? g.index.array : [...Array(n).keys()])), bones: o.skeleton.bones.map((b) => b.name)};
  });
  const nb = parts.reduce((a, o) => a + o.skeleton.bones.length, 0);
  const H = vrm.humanoid, m = new THREE.Matrix4(), v = new THREE.Vector3(), q = new THREE.Quaternion();
  const clips = [];
  for (const a of job.anims) {
    const mixer = new THREE.AnimationMixer(vrm.scene);
    const clip = createVRMAnimationClip((await loader.loadAsync(a.url)).userData.vrmAnimations[0], vrm);
    mixer.clipAction(clip).play();
    const n = Math.max(2, Math.round(clip.duration / job.step) + 1), dt = clip.duration / (n - 1);
    const mats = new Float32Array(n * nb * 16), joints = [], turns = [];
    mixer.update(0); vrm.springBoneManager?.reset(); vrm.update(0);
    for (let f = 0; f < n; f++) {
      if (f) for (let k = 0; k < 3; k++) {     // small steps, for the skirt's springs
        mixer.setTime(Math.min(clip.duration - 1e-4, (f - 1 + (k + 1) / 3) * dt)); vrm.update(dt / 3); }
      scene.updateMatrixWorld(true);
      let o = f * nb * 16;
      for (const p of parts) p.skeleton.bones.forEach((b, i) => {
        m.multiplyMatrices(b.matrixWorld, p.skeleton.boneInverses[i]).multiply(p.bindMatrix); mats.set(m.elements, o); o += 16; });
      joints.push(Object.fromEntries(job.joints.map((b) => [b, H.getRawBoneNode(b)?.getWorldPosition(v).toArray()])));
      turns.push(job.sides.map((s) => (H.getNormalizedBoneNode(s + 'UpperArm')).parent.getWorldQuaternion(q).toArray()));
    }
    clips.push({name: a.name, seconds: clip.duration, n, mats: b64(mats), joints, turns});
    mixer.stopAllAction(); mixer.uncacheRoot(vrm.scene);
  }
  await send({ok: true, meta, clips, nb});
} catch (e) { await send({ok: false, error: String(e && e.stack || e)}); }
</script></body></html>"""
JOINTS = ["hips", "spine", "chest", "upperChest", "neck", "leftUpperArm", "rightUpperArm",
          "leftLowerLeg", "rightLowerLeg", "leftFoot", "rightFoot"]


class Clip:
    """A .vrma's upper-arm tracks, to read, turn and write back."""

    def __init__(self, path):
        import numpy as np
        self.path, d = path, open(path, "rb").read()
        n = struct.unpack_from("<I", d, 12)[0]
        self.g, self.bin = json.loads(d[20:20 + n]), bytearray(d[28 + n:])
        self.changed, self.acc, self.times = False, {}, {}
        bones = self.g["extensions"]["VRMC_vrm_animation"]["humanoid"]["humanBones"]
        an = self.g["animations"][0]
        for s in SIDES:
            for c in an["channels"]:
                if c["target"]["path"] == "rotation" and c["target"]["node"] == bones.get(f"{s}UpperArm", {}).get("node"):
                    smp = an["samplers"][c["sampler"]]
                    self.acc[s], self.times[s] = smp["output"], self.view(smp["input"], 1)[:, 0].copy()
        for s, r in (self.g.get("extras") or {}).pop("fitted", {}).items():
            self.turn(s, -np.array(r))
            self.changed = True
        self.sum = {s: [[0.0] * 3] * len(self.times[s]) for s in self.acc}

    def view(self, k, width):
        import numpy as np
        a = self.g["accessors"][k]
        v = self.g["bufferViews"][a["bufferView"]]
        if a["componentType"] != 5126 or v.get("byteStride", 4 * width) != 4 * width:
            raise ValueError(f"{self.path}: unusual accessor")
        return np.frombuffer(self.bin, np.float32, a["count"] * width, v.get("byteOffset", 0) + a.get("byteOffset", 0)).reshape(-1, width)

    def turn(self, side, r):
        """Turn the arm by rotation vectors r (one per key, in the shoulder's frame)."""
        import numpy as np
        q = self.view(self.acc[side], 4)
        ang = np.linalg.norm(r, axis=1)[:, None]
        v = r * np.where(ang > 1e-9, np.sin(ang / 2) / np.maximum(ang, 1e-9), 0.5)
        w = np.cos(ang / 2)
        q0, q1 = q[:, :3].astype(float), q[:, 3:].astype(float)
        out = np.hstack((w * q0 + q1 * v + np.cross(v, q0), w * q1 - (v * q0).sum(1)[:, None]))
        q[:] = out / np.linalg.norm(out, axis=1)[:, None]

    def loops(self):
        return all(abs(float(self.view(k, 4)[0] @ self.view(k, 4)[-1])) > 0.9995 for k in self.acc.values())

    def save(self, fitted):
        import numpy as np
        if fitted:
            self.g.setdefault("extras", {})["fitted"] = {s: np.asarray(r).round(5).tolist() for s, r in fitted.items()}
        elif not self.g.get("extras", True):
            del self.g["extras"]
        js = json.dumps(self.g, separators=(",", ":")).encode()
        js += b" " * (-len(js) % 4)
        with open(self.path + ".tmp", "wb") as f:
            f.write(struct.pack("<3I", 0x46546C67, 2, 28 + len(js) + len(self.bin)))
            f.write(struct.pack("<2I", len(js), 0x4E4F534A) + js + struct.pack("<2I", len(self.bin), 0x004E4942) + self.bin)
        os.replace(self.path + ".tmp", self.path)


def measure(vrm, paths, loops, jobs=6):
    """How far each arm has to turn: {path: {side: (times, rotation vectors)}}."""
    import numpy as np
    from checkavatar import kind_of
    files = {f"/a{i}.vrma": p for i, p in enumerate(paths)}
    r = vrma_preview._run(vrm, {"anims": [{"url": u, "name": p} for u, p in files.items()], "step": STEP,
                                "joints": JOINTS, "sides": SIDES}, files, None, page=PAGE)
    raw = lambda s, t, w: np.frombuffer(base64.b64decode(s), t).reshape(-1, w)
    base = nb = 0
    pos, idx, wgt, tri, kind, bones = [], [], [], [], [], []
    for m in r["meta"]:
        p, t = raw(m["pos"], np.float32, 3), raw(m["tri"], np.int32, 3)
        pos.append(p); idx.append(raw(m["idx"], np.int32, 4) + nb); wgt.append(raw(m["wgt"], np.float32, 4))
        tri.append(t + base); kind += [kind_of(m["name"])] * len(t)
        bones += m["bones"]; base += len(p); nb += len(m["bones"])
    with tempfile.TemporaryDirectory(prefix="fitclips-") as td:
        np.savez(os.path.join(td, "in.npz"), pos=np.concatenate(pos), idx=np.concatenate(idx), wgt=np.concatenate(wgt),
                 tri=np.concatenate(tri), kind=np.array(kind), bones=np.array(bones),
                 **{f"mats{i}": raw(c["mats"], np.float32, 16).reshape(c["n"], nb, 4, 4) for i, c in enumerate(r["clips"])})
        json.dump([{"joints": c["joints"], "turns": c["turns"], "loop": loops[c["name"]], "step": c["seconds"] / (c["n"] - 1)}
                   for c in r["clips"]], open(os.path.join(td, "clips.json"), "w"))
        jobs = min(jobs, len(paths))
        ps = [subprocess.Popen([BLENDER, "-b", "--factory-startup", "--python-exit-code", "1", "--python",
                                os.path.join(TOOLS, "fit_mesh.py"), "--", td, str(j), str(jobs)],
                               stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True) for j in range(jobs)]
        logs = [p.communicate()[0] for p in ps]
        out = {}
        for p, log, j in zip(ps, logs, range(jobs)):
            if p.returncode != 0:
                raise RuntimeError("fit_mesh.py failed: " + " | ".join(log.strip().splitlines()[-4:]))
            for i, sides in json.load(open(os.path.join(td, f"fit{j}.json"))).items():
                c = r["clips"][int(i)]
                out[c["name"]] = {s: (np.linspace(0, c["seconds"], c["n"]), np.array(v)) for s, v in sides.items()}
    return out


def fit(vrms, paths):
    """Fit the clips to every VRM in turn. Returns {clip name: most degrees an arm was turned}."""
    import numpy as np
    clips = {}
    for p in paths:
        try:
            c = Clip(p)
            if len(c.acc) == 2:
                clips[p] = c
        except (KeyError, ValueError, IndexError, struct.error) as e:
            print(f"  hands: left {os.path.basename(p)} alone ({e})")
    if not clips:
        return {}
    first = {p: {s: c.view(c.acc[s], 4).copy() for s in SIDES} for p, c in clips.items()}
    with tempfile.TemporaryDirectory(prefix="fitclips-") as td:     # work on copies; the clips change once, at the end
        tmp = {}
        for i, (p, c) in enumerate(clips.items()):
            c.path = tmp[p] = os.path.join(td, f"{i}.vrma")
            c.save({})
        loops = {tmp[p]: c.loops() for p, c in clips.items()}
        for vrm in vrms:
            found = measure(vrm, list(tmp.values()), loops)
            for p, c in clips.items():
                for s, (t, v) in found.get(tmp[p], {}).items():
                    c.turn(s, np.column_stack([np.interp(c.times[s], t, v[:, k]) for k in range(3)]))
                c.save({})
    most = {}
    for p, c in clips.items():
        fitted, c.path = {}, p
        for s in SIDES:     # all the turns as one: q = turn * first
            a, b = c.view(c.acc[s], 4).astype(float), first[p][s].astype(float)
            w = (a * b).sum(1)
            v = -a[:, 3:] * b[:, :3] + b[:, 3:] * a[:, :3] - np.cross(a[:, :3], b[:, :3])
            v, w = v * np.where(w < 0, -1, 1)[:, None], np.abs(w)
            n = np.linalg.norm(v, axis=1)
            ang = 2 * np.arctan2(n, w)
            if ang.max() > math.radians(0.5):
                fitted[s] = v / np.maximum(n, 1e-12)[:, None] * ang[:, None]
                name = os.path.splitext(os.path.basename(p))[0]
                most[name] = max(most.get(name, 0), math.degrees(ang.max()))
            else:
                c.view(c.acc[s], 4)[:] = first[p][s]
        if fitted or c.changed:
            c.save(fitted)
    return most


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("vrm", nargs="+", help="VRM file(s), or a model name in ~/3d/out")
    ap.add_argument("--clips", help="folder of .vrma clips (default: voice-animations beside the first VRM)")
    a = ap.parse_args()
    t0 = time.time()
    vrms = [vrma_preview.resolve_vrm(v) for v in a.vrm]
    cd = os.path.expanduser(a.clips) if a.clips else os.path.join(os.path.dirname(vrms[0]), "voice-animations")
    paths = sorted(glob.glob(os.path.join(glob.escape(cd), "*.vrma")))
    if not paths:
        sys.exit(f"no clips in {cd}")
    most = fit(vrms, paths)
    print(f"  hands: " + ("arms moved clear of the body and clothes in " + ", ".join(f"{n} ({d:.0f}°)" for n, d in most.items())
                          if most else f"clear of the body and clothes in all {len(paths)} clips") + f" ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
