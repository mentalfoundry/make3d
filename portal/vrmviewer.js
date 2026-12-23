// VRM viewer for the character pack page: loads an avatar, plays .vrma clips and shows
// expressions with three-vrm (the same library Utsuwa and Open WebUI use). ES module; the
// import map in index.html points these names at static/vendor/.
import * as THREE from "three";
import { GLTFLoader } from "three/GLTFLoader";
import { VRMLoaderPlugin, VRMUtils } from "@pixiv/three-vrm";
import { VRMAnimationLoaderPlugin, createVRMAnimationClip } from "@pixiv/three-vrm-animation";

export function createViewer(container) {
  const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
  renderer.outputColorSpace = THREE.SRGBColorSpace;
  container.appendChild(renderer.domElement);
  const scene = new THREE.Scene();
  scene.add(new THREE.HemisphereLight(0xffffff, 0x445566, 2.2));
  const sun = new THREE.DirectionalLight(0xffffff, 2.0); sun.position.set(1, 2, 3); scene.add(sun);
  const cam = new THREE.PerspectiveCamera(30, 1, 0.05, 50);
  const loader = new GLTFLoader();
  loader.register(p => new VRMLoaderPlugin(p));
  loader.register(p => new VRMAnimationLoaderPlugin(p));
  const clock = new THREE.Clock();
  const clips = new Map();   // url -> VRMAnimation (re-targeted per avatar when played)
  let vrm = null, mixer = null, action = null, idleUrl = null, height = 1.7, disposed = false;
  let yaw = 0, zoom = 1, face = false;
  const expr = new Map();    // name -> {target, value}

  function fit() {
    const w = container.clientWidth || 300, h = container.clientHeight || 400;
    renderer.setSize(w, h, false); cam.aspect = w / h; cam.updateProjectionMatrix();
  }
  const ro = new ResizeObserver(fit); ro.observe(container); fit();

  function placeCamera() {
    if (!vrm) return;
    if (face) {
      const head = vrm.humanoid.getNormalizedBoneNode("head").getWorldPosition(new THREE.Vector3());
      const d = height * 0.32 * zoom;
      cam.position.set(head.x + Math.sin(yaw) * d, head.y + 0.05, head.z + Math.cos(yaw) * d);
      cam.lookAt(head.x, head.y + 0.05, head.z);
    } else {
      const d = height * 2.5 * zoom;
      cam.position.set(Math.sin(yaw) * d, height * 0.58, Math.cos(yaw) * d);
      cam.lookAt(0, height * 0.5, 0);
    }
  }

  // drag to turn, wheel / pinch to zoom
  let drag = null;
  const el = renderer.domElement;
  el.style.touchAction = "none";
  el.addEventListener("pointerdown", e => { drag = { x: e.clientX, yaw }; el.setPointerCapture(e.pointerId); });
  el.addEventListener("pointermove", e => { if (drag) yaw = drag.yaw - (e.clientX - drag.x) * 0.01; });
  el.addEventListener("pointerup", () => { drag = null; });
  el.addEventListener("wheel", e => { e.preventDefault(); zoom = Math.min(2.5, Math.max(0.4, zoom * (e.deltaY > 0 ? 1.1 : 0.9))); }, { passive: false });

  async function getClip(url) {
    if (!clips.has(url)) clips.set(url, (await loader.loadAsync(url)).userData.vrmAnimations[0]);
    return clips.get(url);
  }

  async function play(url, { loop = false } = {}) {
    if (!vrm) return 0;
    const clip = createVRMAnimationClip(await getClip(url), vrm);
    const next = mixer.clipAction(clip);
    next.reset();
    next.setLoop(loop ? THREE.LoopRepeat : THREE.LoopOnce, Infinity);
    next.clampWhenFinished = !loop;
    next.play();
    if (action && action !== next) next.crossFadeFrom(action, 0.3, false);
    action = next;
    return clip.duration;
  }

  function onFinished() {   // a one-off clip ended: back to the idle loop
    if (idleUrl && action && action.loop === THREE.LoopOnce) play(idleUrl, { loop: true });
  }

  async function load(url) {
    const gltf = await loader.loadAsync(url);
    if (disposed) return;
    if (vrm) { scene.remove(vrm.scene); VRMUtils.deepDispose(vrm.scene); }
    vrm = gltf.userData.vrm;
    VRMUtils.rotateVRM0(vrm);
    scene.add(vrm.scene);
    vrm.update(0);
    height = Math.max(0.5, vrm.humanoid.getNormalizedBoneNode("head").getWorldPosition(new THREE.Vector3()).y * 1.13);
    mixer = new THREE.AnimationMixer(vrm.scene);
    mixer.addEventListener("finished", onFinished);
    action = null; expr.clear();
    if (idleUrl) await play(idleUrl, { loop: true });
    return vrm.expressionManager ? vrm.expressionManager.expressions.map(e => e.expressionName) : [];
  }

  function setIdle(url) { idleUrl = url; if (vrm && url) play(url, { loop: true }); }

  // An expression rises to `value`, holds, then fades (hold <= 0: stays until set again)
  function express(name, value = 1, hold = 1.6) {
    expr.set(name, { target: value, value: expr.get(name)?.value || 0, until: hold > 0 ? clock.elapsedTime + hold : Infinity });
  }
  function clearExpressions() { for (const e of expr.values()) e.until = 0; }

  function frame() {
    if (disposed) return;
    requestAnimationFrame(frame);
    const dt = Math.min(clock.getDelta(), 0.1);
    if (vrm) {
      mixer.update(dt);
      const em = vrm.expressionManager;
      if (em) for (const [n, e] of expr) {
        const goal = clock.elapsedTime < e.until ? e.target : 0;
        e.value += (goal - e.value) * Math.min(1, dt * 10);
        em.setValue(n, e.value);
        if (goal === 0 && e.value < 0.01) { em.setValue(n, 0); expr.delete(n); }
      }
      vrm.update(dt);
      placeCamera();
    }
    renderer.render(scene, cam);
  }
  frame();

  return {
    load, play, setIdle, express, clearExpressions,
    setFace(on) { face = on; zoom = 1; },
    reset() { yaw = 0; zoom = 1; },
    dispose() { disposed = true; ro.disconnect(); if (vrm) VRMUtils.deepDispose(vrm.scene); renderer.dispose(); el.remove(); },
  };
}
