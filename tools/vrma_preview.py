#!/usr/bin/env python3
"""Play .vrma animations on a VRM with three-vrm (what Utsuwa and most VRM web apps use)
and save a contact sheet: one row per animation, frames spread across the clip.

Runs headless Firefox against a throwaway local web server; nothing else is touched.

  vrma_preview.py knight out/animations/wave.vrma out/animations/nod.vrma -o sheet.png
  vrma_preview.py out/mira/pack/mira.vrm --expressions -o faces.png   # expression sheet
"""
import argparse, base64, http.server, json, os, shutil, socketserver, subprocess, sys, tempfile, threading, time

TOOLS = os.path.dirname(os.path.abspath(__file__))
HOME3D = os.path.dirname(TOOLS)
VENDOR = os.path.join(HOME3D, "portal", "vendor")
FIREFOX = shutil.which("firefox") or "/usr/bin/firefox"

PAGE = r"""<!doctype html><html><head><meta charset="utf-8">
<script type="importmap">{"imports":{"three":"/vendor/three.module.js",
"three/GLTFLoader":"/vendor/GLTFLoader.js","@pixiv/three-vrm":"/vendor/three-vrm.module.min.js",
"@pixiv/three-vrm-animation":"/vendor/three-vrm-animation.module.min.js"}}</script></head>
<body style="margin:0;background:#222"><script type="module">
import * as THREE from 'three';
import { GLTFLoader } from 'three/GLTFLoader';
import { VRMLoaderPlugin, VRMUtils } from '@pixiv/three-vrm';
import { VRMAnimationLoaderPlugin, createVRMAnimationClip } from '@pixiv/three-vrm-animation';
const job = await (await fetch('/job.json')).json();
const send = async (body) => fetch('/result', {method: 'POST', body: JSON.stringify(body)});
try {
  const W = job.cell, H = Math.round(job.cell * 1.25), LABEL = 22;
  const renderer = new THREE.WebGLRenderer({antialias: true, preserveDrawingBuffer: true});
  renderer.setSize(W, H); renderer.outputColorSpace = THREE.SRGBColorSpace;
  const scene = new THREE.Scene(); scene.background = new THREE.Color(0x2b2f36);
  scene.add(new THREE.HemisphereLight(0xffffff, 0x445566, 2.2));
  const sun = new THREE.DirectionalLight(0xffffff, 2.0); sun.position.set(1, 2, 3); scene.add(sun);
  const loader = new GLTFLoader();
  loader.register((p) => new VRMLoaderPlugin(p));
  loader.register((p) => new VRMAnimationLoaderPlugin(p));
  const vrm = (await loader.loadAsync('/model.vrm')).userData.vrm;
  VRMUtils.rotateVRM0(vrm);
  scene.add(vrm.scene);
  vrm.update(0);
  const headY = vrm.humanoid.getNormalizedBoneNode('head').getWorldPosition(new THREE.Vector3()).y;
  const rawHead = vrm.humanoid.getRawBoneNode('head').getWorldPosition(new THREE.Vector3()).y;
  const foot = vrm.humanoid.getRawBoneNode('leftFoot').getWorldPosition(new THREE.Vector3()).y;
  const box = new THREE.Box3().setFromObject(vrm.scene);
  const dbg = {headY, rawHead, foot, boxMin: box.min.y, boxMax: box.max.y};
  const h = headY * 1.13;   // top of the head, from the rest skeleton (bounding boxes include odd extras)
  const cam = new THREE.PerspectiveCamera(30, W / H, 0.05, 50);
  const camAt = (face) => {
    if (face) {
      const head = vrm.humanoid.getNormalizedBoneNode('head').getWorldPosition(new THREE.Vector3());
      cam.position.set(head.x, head.y + 0.05, head.z + h * 0.32); cam.lookAt(head.x, head.y + 0.05, head.z);
    } else {
      const d = h * 2.6; cam.position.set(d * 0.4, h * 0.6, d); cam.lookAt(0, h * 0.5, 0);
    }
  };
  const rows = [];
  if (job.mode === 'expressions') {
    const names = job.expressions.filter(n => vrm.expressionManager.getExpression(n));
    const row = {label: 'expressions', cells: []};
    vrm.update(0); camAt(true);
    for (const n of ['neutral', ...names]) {
      vrm.expressionManager.resetValues?.();
      for (const m of names) vrm.expressionManager.setValue(m, 0);
      if (n !== 'neutral') vrm.expressionManager.setValue(n, 1.0);
      vrm.update(0); renderer.render(scene, cam);
      row.cells.push({img: renderer.domElement.toDataURL('image/png'), label: n});
    }
    rows.push(row);
  } else {
    const mixer = new THREE.AnimationMixer(vrm.scene);
    for (const a of job.anims) {
      const gltf = await loader.loadAsync(a.url);
      const clip = createVRMAnimationClip(gltf.userData.vrmAnimations[0], vrm);
      mixer.stopAllAction(); const act = mixer.clipAction(clip); act.reset().play();
      const row = {label: `${a.name}  (${clip.duration.toFixed(1)} s)`, cells: []};
      for (let k = 0; k < job.frames; k++) {
        const t = clip.duration * k / (job.frames - 1) * 0.999;
        mixer.setTime(t); vrm.update(0); camAt(false); renderer.render(scene, cam);
        row.cells.push({img: renderer.domElement.toDataURL('image/png'), label: t.toFixed(1) + ' s'});
      }
      mixer.uncacheClip(clip); rows.push(row);
    }
  }
  // assemble the sheet
  const cols = Math.max(...rows.map(r => r.cells.length));
  const sheet = document.createElement('canvas');
  sheet.width = cols * W; sheet.height = rows.length * (H + LABEL);
  const g = sheet.getContext('2d'); g.fillStyle = '#16181c'; g.fillRect(0, 0, sheet.width, sheet.height);
  g.font = '15px sans-serif';
  for (let r = 0; r < rows.length; r++) {
    const y = r * (H + LABEL);
    g.fillStyle = '#e8e8e8'; g.fillText(rows[r].label, 6, y + 16);
    for (let c = 0; c < rows[r].cells.length; c++) {
      const im = new Image(); im.src = rows[r].cells[c].img; await im.decode();
      g.drawImage(im, c * W, y + LABEL);
      g.fillStyle = '#ffffffcc'; g.fillText(rows[r].cells[c].label, c * W + 6, y + LABEL + H - 8);
    }
  }
  await send({ok: true, dbg, png: sheet.toDataURL('image/png')});
} catch (e) { await send({ok: false, error: String(e && e.stack || e)}); }
</script></body></html>"""


def resolve_vrm(v):
    p = os.path.expanduser(v)
    if os.path.isfile(p):
        return os.path.abspath(p)
    cand = os.path.join(HOME3D, "out", v, f"{v}.vrm")
    if os.path.isfile(cand):
        return cand
    sys.exit(f"no VRM at {v} or {cand}")


def _advice(what, script, *args):
    """Run one of the tools that need the venv's numpy and print what it says. The avatar and its
    clips are fine without it, so whatever goes wrong here is only mentioned."""
    py = os.path.join(TOOLS, "..", "venv", "bin", "python")
    try:
        r = subprocess.run([py, os.path.join(TOOLS, script), *args], capture_output=True, text=True, timeout=400)
        if r.returncode == 0:
            print(r.stdout.rstrip(), flush=True)
            return
        why = (r.stderr.strip().splitlines() or ["?"])[-1]
    except (OSError, subprocess.TimeoutExpired) as e:
        why = str(e)
    print(f"  {what}: couldn't run ({why[:300]})", flush=True)


def quality_check(vrm, clips_dir, out):
    """Look for faults in a template human's avatar as it moves (checkavatar)."""
    _advice("check", "checkavatar.py", vrm, "--clips", clips_dir, "-o", out)


def fit_hands(vrms, clips_dir):
    """Turn the arms in the clips so the hands stay out of these avatars' clothes (fitclips)."""
    if any(f.endswith(".vrma") for f in os.listdir(clips_dir)):
        _advice("hands", "fitclips.py", *vrms, "--clips", clips_dir)


def _run(vrm, job, files, out_png, timeout=240, page=None):
    """Load `page` (default: the contact sheet) in headless Firefox with the VRM and files at hand,
    and wait for what it posts back. Writes its picture to out_png, or returns it all (None)."""
    result = {}
    done = threading.Event()

    class H(http.server.BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_GET(self):
            path = self.path.split("?")[0]
            if path == "/":
                body, ctype = (page or PAGE).encode(), "text/html"
            elif path == "/job.json":
                body, ctype = json.dumps(job).encode(), "application/json"
            elif path == "/model.vrm":
                body, ctype = open(vrm, "rb").read(), "application/octet-stream"
            elif path.startswith("/vendor/") and os.path.basename(path) in os.listdir(VENDOR):
                body, ctype = open(os.path.join(VENDOR, os.path.basename(path)), "rb").read(), "text/javascript"
            elif path in files:
                body, ctype = open(files[path], "rb").read(), "application/octet-stream"
            else:
                self.send_error(404); return
            self.send_response(200); self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)

        def do_POST(self):
            n = int(self.headers.get("Content-Length", 0))
            result.update(json.loads(self.rfile.read(n)))
            self.send_response(200); self.end_headers(); done.set()

    srv = socketserver.ThreadingTCPServer(("127.0.0.1", 0), H)
    srv.daemon_threads = True
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{srv.server_address[1]}/"
    prof = tempfile.mkdtemp(prefix="vrma-preview-ff-")
    with open(os.path.join(prof, "user.js"), "w") as f:
        f.write('user_pref("webgl.force-enabled", true);\nuser_pref("browser.shell.checkDefaultBrowser", false);\n'
                'user_pref("toolkit.telemetry.reportingpolicy.firstRun", false);\n')
    env = dict(os.environ, MOZ_HEADLESS="1")
    ff = subprocess.Popen([FIREFOX, "--headless", "--no-remote", "--profile", prof, url], env=env,
                          stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        if not done.wait(timeout):
            raise RuntimeError("preview timed out (Firefox/WebGL didn't report back)")
    finally:
        ff.terminate()
        try:
            ff.wait(10)
        except subprocess.TimeoutExpired:
            ff.kill()
        srv.shutdown()
        shutil.rmtree(prof, ignore_errors=True)
    if not result.get("ok"):
        raise RuntimeError("preview failed in the browser:\n" + result.get("error", "?"))
    if os.environ.get("VRMA_PREVIEW_DEBUG"):
        print("debug:", result.get("dbg"))
    if out_png is None:
        return result
    with open(out_png, "wb") as f:
        f.write(base64.b64decode(result["png"].split(",", 1)[1]))
    return out_png


def render(vrm, vrmas, out_png, frames=6, cell=200):
    vrm = resolve_vrm(vrm)
    files, anims = {}, []
    for i, p in enumerate(vrmas):
        files[f"/a{i}.vrma"] = os.path.abspath(p)
        anims.append({"url": f"/a{i}.vrma", "name": os.path.splitext(os.path.basename(p))[0]})
    return _run(vrm, {"mode": "anims", "anims": anims, "frames": frames, "cell": cell}, files, out_png)


EXPRESSIONS = ["happy", "angry", "sad", "relaxed", "surprised", "aa", "ih", "ou", "ee", "oh",
               "blink", "blinkLeft", "blinkRight"]


def render_expressions(vrm, out_png, cell=180):
    vrm = resolve_vrm(vrm)
    return _run(vrm, {"mode": "expressions", "expressions": EXPRESSIONS, "cell": cell}, {}, out_png)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("vrm", help="VRM file or model name in ~/3d/out")
    ap.add_argument("vrma", nargs="*")
    ap.add_argument("-o", "--out", default="preview.png")
    ap.add_argument("--frames", type=int, default=6)
    ap.add_argument("--expressions", action="store_true", help="render each expression at 100%% instead")
    a = ap.parse_args()
    t0 = time.time()
    if a.expressions:
        out = render_expressions(a.vrm, a.out)
    else:
        if not a.vrma:
            ap.error("give .vrma files (or --expressions)")
        out = render(a.vrm, a.vrma, a.out, a.frames)
    print(f"{out} ({time.time() - t0:.1f}s)")


if __name__ == "__main__":
    main()
