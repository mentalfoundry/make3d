"""Flux.2 Klein 4B through sd-cli directly, so character LoRAs can be applied.

Lemonade serves Flux for everything else (lemon.edit_image), but its image endpoint can't
take a LoRA. This runs Lemonade's bundled sd-cli on the same model files from Lemonade's
cache (nothing extra to download), with LoRAs from models/flux2/loras.

A character LoRA is trained on the Klein *base* 4B (see README, "Character LoRAs") and
applied here to the distilled 4B that draws the frames.
"""
import glob, os, re, subprocess, tempfile, time

import lemon
import makevideo

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LORA_DIR = os.environ.get("FLUX_LORAS", os.path.join(ROOT, "models", "flux2", "loras"))
HUB = os.environ.get("LEMONADE_HUB", "/opt/var/lib/lemonade/.cache/huggingface/hub")


def _one(pattern):
    found = sorted(glob.glob(os.path.join(HUB, pattern)))
    if not found:
        raise RuntimeError(f"Flux Klein file not found in Lemonade's cache ({pattern}); "
                           "draw one image with Flux-2-Klein-4B in Lemonade first so it downloads")
    return found[-1]


def model_files():
    return {"diffusion": _one("models--black-forest-labs--FLUX.2-klein-4B/snapshots/*/flux-2-klein-4b.safetensors"),
            "llm": _one("models--Comfy-Org--vae-text-encorder-for-flux-klein-4b/snapshots/*/split_files/text_encoders/qwen_3_4b.safetensors"),
            "vae": _one("models--Comfy-Org--vae-text-encorder-for-flux-klein-4b/snapshots/*/split_files/vae/flux2-vae.safetensors")}


def has_lora(name):
    return bool(name) and os.path.exists(os.path.join(LORA_DIR, f"{name}.safetensors"))


def edit_image(prompt, images, size="640x1024", seed=42, loras=(), steps=4):
    """Like lemon.edit_image, with [(lora, weight)] applied. Returns a list with one PNG."""
    f = model_files()
    W, H = (int(v) for v in size.split("x"))
    for n, w in loras:
        if not has_lora(n):
            raise RuntimeError(f"LoRA {n} not found in {LORA_DIR}")
        prompt += f" <lora:{n}:{w:g}>"
    if lemon.is_local():   # Lemonade's own copy of Flux would double the memory use
        try:
            lemon.unload(lemon.IMAGE_MODEL)
        except Exception:
            pass
    with tempfile.TemporaryDirectory() as tmp:
        out = os.path.join(tmp, "out.png")
        cmd = [makevideo.find_sd_cli(), "--diffusion-model", f["diffusion"], "--llm", f["llm"], "--vae", f["vae"],
               "--vae-tiling", "--diffusion-fa", "--cfg-scale", "1", "--steps", str(steps),
               "-W", str(W), "-H", str(H), "--seed", str(seed), "-p", prompt, "-o", out]
        for im in images:
            cmd += ["-r", im]
        if loras:
            cmd += ["--lora-model-dir", LORA_DIR]
        t = time.time()
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode != 0 or not os.path.exists(out):
            raise RuntimeError(f"sd-cli (Flux) failed: {(r.stdout + r.stderr)[-1500:]}")
        # sd-cli tries each LoRA on the text encoder, diffusion model and VAE: a character LoRA
        # matches only the diffusion model, so look for one non-zero "(N / M) LoRA tensors" line
        if loras and not re.search(r"\(([1-9]\d*) / \d+\) LoRA tensors have been applied", r.stdout + r.stderr):
            raise RuntimeError("sd-cli didn't apply the LoRA (unrecognised tensor names?)")
        return [open(out, "rb").read()]
