#!/usr/bin/env python3
"""Images from a text prompt with Flux, optionally from reference images or a character LoRA.

  makeimage "a cosy tavern interior at night, warm candle light" --count 4
  makeimage "a lighthouse on a cliff in a storm" --style "watercolour" --shape landscape
  makeimage "the <knight> resting by a campfire" --refs ~/chars      # knight.png in ~/chars
  makeimage "the person from image 1 as a 1920s detective" --image me.png
  makeimage "make it night, with snow falling" --image out/images/street/street-01.png
  makeimage "devman1 giving a talk on stage" --lora devman1          # a character LoRA
  makeimage "a castle on a hill at dusk" --lora inkwash               # a style LoRA

Reference images (--image, --refs) go to Flux as an edit: it can copy a character, object or
style from them, or change one ("make it night"). Name them in the prompt as image 1, image 2...
A LoRA (models/flux2/loras, see `charlora`: a character, object or style) draws through sd-cli
on this machine. Name a character or object LoRA in the prompt and its trigger word takes the
name's place; a style LoRA is added as "in <trigger> style".

Output: ~/3d/out/images/<name>/<name>-NN.png, numbered on from what is already there, so running
the same name again adds to the set. images.json records each image's prompt, seed and inputs.
"""
import argparse, json, os, random, re, sys, time

TOOLS = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, TOOLS)
import lemon  # noqa: E402
import progress  # noqa: E402
import imagemodels  # noqa: E402
import loras  # noqa: E402

ROOT = os.path.dirname(TOOLS)
OUT = os.path.join(ROOT, "out", "images")
SHAPES = {"square": "1024x1024", "portrait": "832x1216", "landscape": "1216x832",
          "wide": "1344x768", "tall": "768x1344"}
IMAGE_EXT = (".png", ".jpg", ".jpeg", ".webp")


def slug(text, n=40):
    return re.sub(r"[^a-z0-9]+", "-", (text or "").lower()).strip("-")[:n]


def ref_images(folder, names):
    """<name> placeholders -> reference image paths from a folder (name.png, name.jpg...)."""
    found = {}
    for f in os.listdir(folder):
        stem, ext = os.path.splitext(f)
        if ext.lower() in IMAGE_EXT:
            found[stem.lower()] = os.path.join(folder, f)
    missing = [n for n in names if n.lower() not in found]
    if missing:
        sys.exit(f"no image for {', '.join('<' + m + '>' for m in missing)} in {folder}")
    return [found[n.lower()] for n in names]


def next_number(out, name):
    nums = [int(m.group(1)) for f in os.listdir(out) if (m := re.fullmatch(rf"{re.escape(name)}-(\d+)\.png", f))]
    return max(nums, default=0) + 1


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("prompt", help="what to draw; <name> puts a character from --refs in the picture")
    ap.add_argument("--style", help='look of the picture, e.g. "watercolour", "pixel art", "35mm photo"')
    ap.add_argument("--count", type=int, default=1, help="how many images (1-8, default 1)")
    ap.add_argument("--shape", choices=list(SHAPES), default="square",
                    help="square 1024x1024, portrait, landscape, wide or tall (default square)")
    ap.add_argument("--size", help="exact WxH instead of --shape (multiples of 16)")
    ap.add_argument("--image", action="append", default=[], metavar="FILE",
                    help="a reference image (repeat for more; image 1, image 2... in the prompt)")
    ap.add_argument("--refs", help="folder of character images for <name> placeholders (knight.png ...)")
    ap.add_argument("--lora", help="a LoRA from models/flux2/loras (character, object or style; see charlora)")
    ap.add_argument("--lora-weight", type=float, help="its strength (default: what it was installed with, 1.1)")
    ap.add_argument("--model", choices=["flux", "zimage", "chroma"], default="flux",
                    help="flux (default: edits, references, LoRAs), zimage (Z-Image Turbo NSFW: photoreal, "
                         "fast) or chroma (Chroma1-HD Flash: art styles, uncensored, slower); the last two are "
                         "text to image only")
    ap.add_argument("--seed", type=int, help="first seed (default: random); image N uses seed + N - 1")
    ap.add_argument("--name", help="output name (default: from the prompt)")
    a = ap.parse_args()

    if not 1 <= a.count <= 8:
        ap.error("--count must be 1 to 8")
    size = a.size or SHAPES[a.shape]
    if not re.fullmatch(r"\d{3,4}x\d{3,4}", size) or any(int(v) % 16 for v in size.split("x")):
        ap.error("--size looks like 1024x768, both multiples of 16")

    if a.model != "flux" and (a.image or re.search(r"<[\w-]+>", a.prompt)):
        ap.error(f"--model {a.model} draws from text only: reference images and <name> references need --model flux")
    prompt = a.prompt.strip()
    images = [os.path.abspath(p) for p in a.image]
    for p in images:
        if not os.path.isfile(p):
            ap.error(f"{p}: no such image")
    names = list(dict.fromkeys(re.findall(r"<([\w-]+)>", prompt)))
    intro = []
    lora_list = []
    if a.lora:
        info = loras.installed(a.lora)
        try:   # POLICY (loras.py): its own base only; Z-Image/Chroma take style and object LoRAs only
            loras.check_use(info, a.model)
        except ValueError as e:
            sys.exit(str(e))
        w = a.lora_weight if a.lora_weight is not None else info["weight"]
        # Flux: fluxcli takes (name, weight); Z-Image/Chroma: imagemodels takes (info, weight)
        lora_list = [(a.lora, w)] if a.model == "flux" else [(info, w)]
        trig = info["trigger"]
        # the LoRA learned its subject under the trigger word: use it wherever the prompt names it
        prompt, n = re.subn(rf"<{re.escape(a.lora)}>|\b{re.escape(a.lora)}\b", trig, prompt, flags=re.I)
        names = [x for x in names if x.lower() != a.lora.lower()]
        if info["kind"] == "style":
            if not n and trig not in prompt:
                prompt = prompt.rstrip().rstrip(".") + f", in {trig} style"
        elif not n and trig not in prompt:
            intro.append(f"{trig}, {info['subject'] or 'a person'}.")
    if names:
        if not a.refs:
            sys.exit(f"{', '.join('<' + n + '>' for n in names)} need --refs, a folder with a picture of each")
        first = len(images)
        images += ref_images(a.refs, names)
        intro.append("Reference images: " + ", ".join(
            f"image {first + k + 1} shows {n}" for k, n in enumerate(names)) + ": keep each one's exact appearance.")
        prompt = re.sub(r"<([\w-]+)>", r"\1", prompt)
    if prompt[-1:] not in ".!?":
        prompt += "."
    full = " ".join(intro + [prompt] + ([f"Style: {a.style.strip().rstrip('.')}."] if a.style else [])
                    + ["No text, no watermark, no signature."])

    name = slug(a.name or re.sub(r"<([\w-]+)>", r"\1", a.prompt)) or "image"
    out = os.path.join(OUT, name)
    os.makedirs(out, exist_ok=True)
    seed = a.seed if a.seed is not None else random.randrange(2 ** 31 - a.count)
    how = (imagemodels.MODELS[a.model]["label"] + (f" + LoRA {a.lora}" if a.lora else "") if a.model != "flux" else
           f"LoRA {a.lora} (sd-cli)" if lora_list else
           f"edit with {len(images)} reference image(s)" if images else "text to image")
    print(f"== {a.count} image(s), {size}, {how}, seeds {seed}..{seed + a.count - 1}")
    print(f"   prompt: {full}")

    log_path = os.path.join(out, "images.json")
    try:
        log = json.load(open(log_path))
    except (OSError, ValueError):
        log = []
    n0 = next_number(out, name)
    for k in range(a.count):
        s = seed + k
        t = time.time()
        if a.model != "flux":
            with progress.part(k / a.count, (k + 1) / a.count, f"image {k + 1} of {a.count}"):
                png = imagemodels.generate(a.model, full, size=size, seed=s, log_dir=out, loras=lora_list)
        elif lora_list:
            import fluxcli
            progress.report(k / a.count, f"image {k + 1} of {a.count}")
            png = fluxcli.edit_image(full, images, size=size, seed=s, loras=lora_list)[0]
        elif images:
            progress.report(k / a.count, f"image {k + 1} of {a.count}")
            png = lemon.edit_image(full, images, size=size, seed=s)[0]
        else:
            progress.report(k / a.count, f"image {k + 1} of {a.count}")
            png = lemon.generate_image(full, size=size, seed=s)[0]
        f = f"{name}-{n0 + k:02d}.png"
        with open(os.path.join(out, f), "wb") as fh:
            fh.write(png)
        log.append({"file": f, "prompt": a.prompt, "style": a.style, "full_prompt": full, "seed": s,
                    "size": size, "model": a.model, "images": images, "lora": a.lora, "seconds": round(time.time() - t, 1)})
        with open(log_path, "w") as fh:
            json.dump(log, fh, indent=1)
        print(f"  {os.path.join(out, f)}  ({time.time() - t:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
