"""Text-to-image models besides Flux, run with Lemonade's bundled sd-cli on this machine.

  flux    Flux.2 Klein 4B through Lemonade (lemon.py): the default; edits, references, LoRAs
  zimage  Z-Image Turbo, NSFW fine-tune (lesliemore/z-image-turbo-nsfw-v2-GGUF): photoreal, fast
  chroma  Chroma1-HD Flash (lodestones, Flux.1-based, trained uncensored): art styles; the Flash
          version runs without guidance in 12 steps, ~4x faster than Chroma1-HD at similar quality

Z-Image and Chroma are text-to-image only: no reference images, and only style and object LoRAs
trained for them (loras.py, POLICY: never character LoRAs). Files live
in models/image/ (./setup.sh --image-models); Z-Image's text encoder is the Qwen3-4B that
Lemonade already keeps for Flux Klein (the same file).
"""
import os, re, tempfile, time

import lemon
import loras as lora_db
import makevideo
import progress

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DIR = os.path.join(ROOT, "models", "image")

MODELS = {
    "flux": {"label": "Flux.2 Klein 4B", "need_gb": 0},
    "zimage": {"label": "Z-Image Turbo NSFW", "need_gb": 22,
               "files": {"diffusion": "z_image_turbo_nsfw_v2-Q8_0.gguf", "vae": "flux1-ae.safetensors"},
               "steps": 8, "cfg": 1.0, "extra": []},
    "chroma": {"label": "Chroma1-HD Flash", "need_gb": 24,
               "files": {"diffusion": "Chroma1-HD-Flash-Q8_0.gguf", "vae": "flux1-ae.safetensors",
                         "t5xxl": "t5-v1_1-xxl-encoder-Q8_0.gguf"},
               "steps": 12, "cfg": 1.0, "extra": ["--model-args", "chroma_use_dit_mask=false"]},
}


def missing(model):
    """Files this model still needs (empty when it's ready)."""
    m = MODELS[model]
    out = [f for f in m.get("files", {}).values() if not os.path.isfile(os.path.join(DIR, f))]
    if model == "zimage":
        try:
            _qwen()
        except RuntimeError as e:
            out.append(str(e))
    return out


def _qwen():
    import fluxcli
    return fluxcli.model_files()["llm"]   # Qwen3-4B, shared with Flux Klein in Lemonade's cache


def _make_room(need):
    """Unload Lemonade's image and 3D models (they reload on demand) if the GPU is short."""
    free = makevideo.gpu_free_gb()
    if free is None or free >= need or not lemon.is_local():
        return
    for m in (lemon.IMAGE_MODEL, lemon.MODEL_3D):
        try:
            lemon.unload(m)
        except Exception:
            pass
    time.sleep(2)


def generate(model, prompt, size="1024x1024", seed=42, log_dir=None, loras=()):
    """One image from text. Returns PNG bytes. loras: [(installed info from loras.installed(), weight)],
    each checked against the POLICY in loras.py before anything runs (Flux LoRAs go through fluxcli)."""
    for info, _ in loras:
        lora_db.check_use(info, model)   # raises: wrong base, or a kind this model may not take
    if model == "flux":
        if loras:
            raise RuntimeError("Flux LoRAs are drawn by fluxcli.edit_image")
        return lemon.generate_image(prompt, size=size, seed=seed)[0]
    m = MODELS[model]
    gone = missing(model)
    if gone:
        raise RuntimeError(f"{m['label']} isn't installed (missing {', '.join(gone)}); "
                           "download it with ./setup.sh --image-models")
    W, H = size.split("x")
    f = lambda k: os.path.join(DIR, m["files"][k])
    cmd = [makevideo.find_sd_cli(), "--diffusion-model", f("diffusion"), "--vae", f("vae"),
           "-p", prompt, "--cfg-scale", str(m["cfg"]), "--sampling-method", "euler",
           "--steps", str(m["steps"]), "-W", W, "-H", H, "--seed", str(seed), "--diffusion-fa", *m["extra"]]
    if "t5xxl" in m["files"]:
        cmd += ["--t5xxl", f("t5xxl")]
    if model == "zimage":
        cmd += ["--llm", _qwen()]
    if m.get("negative"):
        cmd += ["-n", m["negative"]]
    if loras:
        dirs = {info["dir"] for info, _ in loras}
        if len(dirs) != 1:
            raise RuntimeError("LoRAs from different folders can't be combined")
        cmd[cmd.index("-p") + 1] = prompt + "".join(f" <lora:{info['name']}:{w:g}>" for info, w in loras)
        cmd += ["--lora-model-dir", dirs.pop()]
    _make_room(m["need_gb"])
    with tempfile.TemporaryDirectory() as tmp:
        out = os.path.join(tmp, "out.png")
        log_path = os.path.join(log_dir or tmp, f"sd-cli-{model}.log")
        with open(log_path, "w") as log:
            code = progress.run_sd(cmd + ["-o", out], log, sampling=(0.05, 0.9), decoding=(0.9, 0.99))
        if code != 0 or not os.path.exists(out):
            tail = open(log_path, errors="replace").read()[-1500:]
            raise RuntimeError(f"sd-cli ({m['label']}) failed (exit {code}):\n{tail}")
        # sd-cli skips a LoRA whose tensor names it doesn't recognise, silently: make sure it took
        if loras and not re.search(r"\(([1-9]\d*) / \d+\) LoRA tensors have been applied",
                                   open(log_path, errors="replace").read()):
            raise RuntimeError(f"sd-cli didn't apply the LoRA to {m['label']} (unrecognised tensor names?); "
                               f"see {log_path}")
        return open(out, "rb").read()
