"""2D characters: concept art, platformer sprite sets at classic sizes, and visual-novel portraits
built from interchangeable face parts.

  make2d new hero "a young knight in silver armour with a red scarf" --style anime --options 4
  make2d new hero --image my-concept.png          # start from your own concept art
  make2d pick hero 3                              # use concept option 3
  make2d sprites hero                             # run, slide, jump, land, hit, damage
  make2d sprites hero --add "casting a fireball" --frames 4
  make2d sprites hero --sets run --only 2         # redraw one frame
  make2d pack hero --sizes 16,32,64 --look pixel  # re-make the sized sprites (no drawing)
  make2d portrait hero                            # face outlines, eyes/nose/mouth per expression
  make2d cut hero                                 # re-cut the face parts after moving their boxes

Everything goes in out/2d/<name>/. Flux (through Lemonade) draws; the vision model checks each
sprite frame against the character and retries the bad ones.

Sprites: Flux draws each pose as a side view on a plain background, from the character's
"sprite base" (a side-view standing pose drawn first from the concept). The background is keyed
out, every frame is scaled so the character has the same body area as the base (so a crouch
isn't blown up to full height), feet go on a shared baseline, and each size gets its own shared
palette (pixel look), a 1-pixel outline at small sizes, a strip sheet, an animated GIF, and an
atlas of all sets.

Portraits: a front-facing bust from the concept, a few face-shape variants of it, then every
expression and nose as an edit of the same bust. The edits are aligned to the bust, the vision of
where the eyes and mouth are comes from where the edits differ, and the eyes (with brows), nose
and mouth of each are cut out as feathered patches that can be mixed on any of the outlines.
"""
import argparse, json, math, os, re, shutil, sys, time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TOOLS = os.path.join(ROOT, "tools")
VENV_PY = os.path.join(ROOT, "venv", "bin", "python")

try:   # numpy/OpenCV/Pillow live in the project venv; the launcher and portal use system Python
    import numpy as np
    import cv2
    from PIL import Image
except ImportError:
    if os.environ.get("MAKE2D_IN_VENV") != "1" and os.path.exists(VENV_PY):
        os.execve(VENV_PY, [VENV_PY, "-I", "-u", os.path.abspath(__file__), *sys.argv[1:]],
                  dict(os.environ, MAKE2D_IN_VENV="1"))
    raise

sys.path.insert(0, TOOLS)
import lemon  # noqa: E402
import progress  # noqa: E402

OUT = os.path.join(ROOT, "out", "2d")

STYLES = {
    "anime": "clean anime / visual novel character art, crisp line art, cel shading, vivid flat colours",
    "pixel": "16-bit pixel art, crisp pixels, limited palette, dark outline",
    "cartoon": "bold cartoon style, thick clean outlines, flat bright colours",
    "chibi": "cute chibi proportions with a big head and small body, clean line art, flat colours",
    "comic": "western comic book style, inked outlines, cel shading",
    "painterly": "painterly fantasy concept art, visible brush strokes, soft lighting",
}

SPRITE_LOOKS = {
    "pixel": "a pixel art game sprite in a 16-bit style: crisp blocky pixels, a clean dark outline, "
             "flat cel shading, a limited colour palette",
    "smooth": "a clean 2D game sprite: crisp line art and flat cel shading in the same art style "
              "as the reference",
}

# Standard platformer sets. Each frame is one key pose, seen from the side, facing right.
SETS = {
    "run": {"label": "Running", "fps": 12, "frames": [
        "running: right leg reaching forward with the heel about to touch the ground, left leg "
        "pushing off behind, left arm swung forward and right arm back",
        "running: right foot planted under the body with the knee bent taking the weight, left leg "
        "swinging forward bent at the knee, arms passing the sides of the body",
        "running mid-stride with both feet off the ground: left knee driven high in front, right "
        "leg stretched out behind, right arm forward and left arm back",
        "running: left leg reaching forward with the heel about to touch the ground, right leg "
        "pushing off behind, right arm swung forward and left arm back",
        "running: left foot planted under the body with the knee bent taking the weight, right "
        "leg swinging forward bent at the knee, arms passing the sides of the body",
        "running mid-stride with both feet off the ground: right knee driven high in front, left "
        "leg stretched out behind, left arm forward and right arm back"]},
    "slide": {"label": "Sliding", "fps": 10, "frames": [
        "dropping into a slide: leaning back with the knees bending, the front leg starting to "
        "stretch forward, arms back for balance",
        "sliding along the ground on one hip, very low: the front leg stretched straight out "
        "forward, the other leg tucked under, torso leaning back, one hand trailing on the ground",
        "getting up out of a slide: rising from a low crouch, one knee bent, pushing up with one hand"]},
    "jump": {"label": "Jumping", "fps": 10, "frames": [
        "crouching to jump: knees deeply bent, arms swung back, body coiled",
        "taking off: pushing up from the toes with the legs straightening, arms swinging up, body "
        "stretched tall",
        "at the top of a jump in mid-air: knees tucked up toward the chest, arms out for balance",
        "falling through the air: legs reaching down ready to land, arms raised"]},
    "land": {"label": "Landing", "fps": 12, "frames": [
        "feet just touching the ground after a fall: legs nearly straight, arms raised",
        "landing impact: a deep crouch with the knees bent, one hand near the ground",
        "rising out of the landing crouch back to standing, knees still slightly bent"]},
    "hit": {"label": "Hit", "fps": 12, "frames": [
        "struck by a blow from the front: flinching back, head jerked back, eyes shut, shoulders "
        "hunched, arms coming up",
        "recoiling from the hit: staggering half a step back, bent over, one hand on the chest"]},
    "damage": {"label": "Taking damage", "fps": 10, "frames": [
        "knocked back by a heavy hit: the body thrown backward off balance, feet leaving the "
        "ground, arms flung forward",
        "hurt and staggering: hunched over wincing in pain, knees bent, clutching their side",
        "recovering from the hurt: straightening up, still wincing, one arm held against the body"]},
    # not in the default list
    "attack": {"label": "Attack", "fps": 12, "frames": [
        "winding up an attack: weapon or fist drawn back, weight on the back foot",
        "striking forward: weapon or fist thrust out at full reach, weight lunging onto the front foot",
        "following through after the strike, the weapon or fist past the target, regaining balance"]},
    "idle": {"label": "Idle", "fps": 4, "frames": [
        "standing relaxed and breathing in, chest slightly raised",
        "standing relaxed and breathing out, shoulders slightly lowered"]},
}
DEFAULT_SETS = ["run", "slide", "jump", "land", "hit", "damage"]
SIZES = [16, 24, 32, 48, 64, 96, 128]
HD = 512          # cell size of the full-resolution cut-outs
FILL = 0.86       # a standing character's height, as a share of the cell
BASELINE = 0.965  # where the feet go, as a share of the cell

EXPRESSIONS = {
    "happy": "a warm happy smile, eyes gently curved, relaxed raised eyebrows",
    "laughing": "laughing with the mouth wide open, eyes closed into upward curves",
    "sad": "sad: eyebrows tilted up together in the middle, eyes looking slightly down, a downturned mouth",
    "crying": "crying: tears running from the eyes, eyebrows tilted up, a trembling open mouth",
    "angry": "angry: eyebrows furrowed sharply down toward the nose, glaring eyes, teeth gritted in a frown",
    "shocked": "shocked: eyes opened very wide with small pupils, eyebrows raised high, mouth dropped open",
    "surprised": "surprised: eyes wide, eyebrows raised, a small round open mouth",
    "embarrassed": "embarrassed: blushing cheeks, eyes glancing away to the side, a small wavy flustered mouth",
    "smug": "smug: half-closed confident eyes, one eyebrow raised, a lopsided smirk",
    "worried": "worried: eyebrows drawn up and together, uneasy eyes, the mouth a small tense line",
    "determined": "determined: eyebrows set low and firm, focused eyes, the mouth set in a firm line",
}
FACE_SHAPES = ["a softer, rounder face with fuller cheeks",
               "a slimmer face with a sharper, more angular jaw and a pointed chin",
               "a wider, squarer face with a strong jaw",
               "a longer, narrower oval face"]
NOSES = {"line": "a tiny simple nose drawn as one short line",
         "dot": "a very small dot of a nose",
         "defined": "a more defined nose with a soft shadow down one side"}
PORTRAIT_SIZE = (768, 1024)
PART_ORDER = ["nose", "mouth", "eyes"]   # drawing order on top of the outline


# ------------------------------------------------------------------ files

def slug(text, n=40):
    return re.sub(r"[^a-z0-9]+", "-", str(text).lower()).strip("-")[:n].strip("-")


def cdir(name):
    return os.path.join(OUT, name)


def load(name):
    p = os.path.join(cdir(name), "character.json")
    if not os.path.exists(p):
        sys.exit(f"no 2D character '{name}' (make one with: make2d new {name} \"description\")")
    return json.load(open(p))


def save(c):
    p = os.path.join(cdir(c["name"]), "character.json")
    with open(p + ".tmp", "w") as f:
        json.dump(c, f, indent=1)
    os.replace(p + ".tmp", p)


def save_json(path, data):
    with open(path + ".tmp", "w") as f:
        json.dump(data, f, indent=1)
    os.replace(path + ".tmp", path)


def write_png(path, data):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path + ".tmp", "wb") as f:
        f.write(data)
    os.replace(path + ".tmp", path)


def style_text(c):
    return STYLES.get(c.get("style"), c.get("style") or STYLES["anime"])


def rgb(path):
    return np.array(Image.open(path).convert("RGB"))


def score_json(text):
    try:
        return json.loads(text[text.index("{"):text.rindex("}") + 1])
    except ValueError:
        return {}


# ------------------------------------------------------------------ concept

CONCEPT = ("Character concept art: {desc}. Full body, front view, standing in a relaxed neutral pose, "
           "the whole figure from head to feet in frame with space around it, centered. {style}. "
           "Plain flat white background, no text, no logo, no ground shadow.")


def cmd_new(a):
    name = slug(a.name)
    if not name:
        sys.exit("give the character a name using letters, numbers or dashes")
    d = cdir(name)
    if os.path.exists(os.path.join(d, "character.json")) and not a.force:
        sys.exit(f"'{name}' already exists (use --force to start it again)")
    os.makedirs(d, exist_ok=True)
    c = {"name": name, "description": (a.description or "").strip(), "style": a.style,
         "created": time.time(), "sets": {}, "look": "pixel"}
    if a.image:
        Image.open(a.image).convert("RGB").save(os.path.join(d, "concept.png"))
        c["concept_source"] = "uploaded"
        if not c["description"]:
            print("== describing the concept art")
            c["description"] = lemon.describe_image(os.path.join(d, "concept.png"),
                "Describe this character for an artist who will redraw them in other poses: build, "
                "face, hair, clothes and their colours, anything they carry. One short paragraph, "
                "no talk about art style or background.", max_tokens=400).strip()
            print("  " + c["description"])
        save(c)
        print(f"  concept: {os.path.join(d, 'concept.png')}")
        return
    if not c["description"]:
        sys.exit("describe the character, or give --image")
    save(c)
    prompt = CONCEPT.format(desc=c["description"].rstrip("."), style=style_text(c))
    print(f"== drawing {a.options} concept option(s)")
    for k in range(1, a.options + 1):
        t = time.time()
        progress.report((k - 1) / a.options, f"concept option {k} of {a.options}")
        png = lemon.generate_image(prompt, size="768x1024", seed=a.seed + k - 1)[0]
        write_png(os.path.join(d, f"concept-option-{k}.png"), png)
        print(f"  concept-option-{k}.png  ({time.time() - t:.0f}s)", flush=True)
    shutil.copy(os.path.join(d, "concept-option-1.png"), os.path.join(d, "concept.png"))
    c["concept_source"] = "option-1"
    save(c)
    if a.options > 1:
        print(f"  using option 1; pick another with: make2d pick {name} N")


def cmd_pick(a):
    c = load(a.name)
    d = cdir(c["name"])
    src = os.path.join(d, f"concept-option-{a.option}.png")
    if not os.path.exists(src):
        sys.exit(f"no concept option {a.option}")
    shutil.copy(src, os.path.join(d, "concept.png"))
    c["concept_source"] = f"option-{a.option}"
    save(c)
    print(f"using concept option {a.option}" + ("; sprites and portraits drawn from the old one stay "
                                                 "until you redraw them" if c.get("sets") else ""))


# ------------------------------------------------------------------ cut-out

def cutout(img):
    """Alpha (0/255) for a character on a plain background: everything connected to the border
    that is close to the border colour is background, plus enclosed pockets of exactly that colour
    (the gap between an arm and the body)."""
    h, w = img.shape[:2]
    border = np.concatenate([img[0], img[-1], img[:, 0], img[:, -1]])
    bg = np.median(border, axis=0)
    diff = np.abs(img.astype(np.int16) - bg.astype(np.int16)).max(axis=2)
    near = (diff < 30).astype(np.uint8)
    n, lab = cv2.connectedComponents(near, connectivity=4)
    edge = np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]]))
    bgmask = np.isin(lab, edge[edge != 0])   # label 0 is everything not near the background colour
    # pockets: enclosed and very close to the background colour, and not tiny
    tight = (diff < 12).astype(np.uint8) & (~bgmask).astype(np.uint8)
    n2, lab2, st2, _ = cv2.connectedComponentsWithStats(tight, connectivity=4)
    for k in range(1, n2):
        if st2[k, cv2.CC_STAT_AREA] > h * w * 0.0015:
            bgmask |= lab2 == k
    fg = (~bgmask).astype(np.uint8)
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n3, lab3, st3, _ = cv2.connectedComponentsWithStats(fg, connectivity=8)
    if n3 > 1:   # drop specks: keep pieces at least 2% of the biggest
        big = st3[1:, cv2.CC_STAT_AREA].max()
        keep = [k for k in range(1, n3) if st3[k, cv2.CC_STAT_AREA] >= 0.02 * big]
        fg = np.isin(lab3, keep).astype(np.uint8)
    return fg * 255


def rgba_cut(path):
    img = rgb(path)
    a = cutout(img)
    ys, xs = np.nonzero(a)
    if not len(xs):
        return None
    x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
    out = np.dstack([img, a])[y0:y1, x0:x1]
    touches = x0 <= 1 or y0 <= 1 or x1 >= img.shape[1] - 1 or y1 >= img.shape[0] - 1
    return {"rgba": out, "area": int((a > 0).sum()), "touches": touches}


# ------------------------------------------------------------------ sprites

SPRITE = ("Redraw the character from the reference images as {look}. Side view, facing right, full body "
          "from head to feet with space around it, {pose}. Same character: {desc} Keep the same face, "
          "hair, outfit, colours and proportions. Exactly one character, plain flat white background, "
          "no ground, no shadow, no text, no effects.")
BASE_POSE = "standing in a relaxed idle pose with the arms at the sides"

CHECK = """Image 1 is a game character. Image 2 is meant to be a side-view sprite of the same character, {pose}.
Reply with JSON only:
{{"same": 0-10, "pose": 0-10, "clean": 0-10, "problem": "..."}}
same: is it the same character design (face, hair, outfit, colours, proportions)? Ignore the change of view and pose.
pose: how well image 2 shows the described pose.
clean: exactly one character, the whole body from head to feet visible and not cut off, a plain empty background, no text, extra objects or effects.
problem: the biggest problem in a few words, or "" if none."""


def check_sprite(ref, path, pose):
    try:
        r = score_json(lemon.describe_image([ref, path], CHECK.format(pose=pose), max_tokens=200))
        return {k: float(r.get(k, 0)) for k in ("same", "pose", "clean")} | {"problem": str(r.get("problem", ""))[:120]}
    except Exception as e:
        print(f"    (check failed: {e})")
        return {"same": 5, "pose": 5, "clean": 5, "problem": "not checked"}


def draw_sprite(c, pose, refs, out, seed, tries, check_ref):
    """Draw one pose, check it, retry the weak ones; keeps the best try at `out`."""
    prompt = SPRITE.format(look=SPRITE_LOOKS[c.get("look", "pixel")], pose=pose,
                           desc=c["description"].rstrip(".") + ".")
    best = None
    for t in range(tries):
        tmp = out + f".try{t}.png"
        st = time.time()
        write_png(tmp, lemon.edit_image(prompt, refs, size="768x768", seed=seed + 7919 * t)[0])
        cut = rgba_cut(tmp)
        sc = check_sprite(check_ref, tmp, pose)
        if cut is None or cut["touches"]:
            sc["clean"] = min(sc["clean"], 3)
            sc["problem"] = sc["problem"] or "cut off by the edge"
        total = sc["same"] + sc["pose"] + sc["clean"]
        print(f"    try {t + 1}: same {sc['same']:g}/10, pose {sc['pose']:g}/10, clean {sc['clean']:g}/10"
              + (f" ({sc['problem']})" if sc["problem"] else "") + f"  ({time.time() - st:.0f}s)", flush=True)
        if best is None or total > best[0]:
            if best:
                os.remove(best[1])
            best = (total, tmp, sc)
        else:
            os.remove(tmp)
        if sc["same"] >= 7 and sc["pose"] >= 6 and sc["clean"] >= 7:
            break
    os.replace(best[1], out)
    return best[2]


def sprite_base(c, a, force=False):
    d = cdir(c["name"])
    base = os.path.join(d, "sprite-base.png")
    if os.path.exists(base) and not force:
        return base
    concept = os.path.join(d, "concept.png")
    if not os.path.exists(concept):
        sys.exit("no concept art yet")
    print("== sprite base: a side view of the character standing")
    sc = draw_sprite(c, BASE_POSE, [concept], base, a.seed, max(a.tries, 2), concept)
    c["base_check"] = sc
    save(c)
    return base


def custom_set(c, prompt, frames):
    n = f"exactly {frames}" if frames else "3 to 6"
    r = lemon.chat_json(
        f"A 2D platformer needs a sprite animation of this character: {c['description']}\n"
        f"Animation: {prompt}\n\nBreak it into {n} key poses, in order, for a side-view sprite facing "
        "right. Describe each pose in one sentence: what the body, legs and arms are doing, like "
        "'crouching to jump: knees deeply bent, arms swung back'. Describe only the character, no "
        "effects, background or camera.\n"
        'Reply with JSON only: {"name": "one or two words", "fps": 8-14, "frames": ["...", ...]}',
        temperature=0.4)
    frames_list = [str(f).strip() for f in r.get("frames") or [] if str(f).strip()]
    if not frames_list:
        raise RuntimeError("the chat model didn't describe any poses")
    key = slug(r.get("name") or prompt, 24) or "custom"
    while key in SETS or key in c["sets"] and c["sets"][key].get("prompt") != prompt:
        key += "-2"
    try:
        fps = min(14, max(6, int(r.get("fps") or 10)))
    except (TypeError, ValueError):
        fps = 10
    return key, {"label": prompt[:60], "prompt": prompt, "fps": fps, "frames": frames_list[:8]}


def cmd_sprites(a):
    c = load(a.name)
    d = cdir(c["name"])
    if a.look:
        c["look"] = a.look
    if a.add:
        print(f"== planning a new set: {a.add}")
        key, s = custom_set(c, a.add, a.frames)
        c["sets"][key] = s
        for i, f in enumerate(s["frames"], 1):
            print(f"  {i}. {f}")
        wanted = [key]
    else:
        wanted = [s.strip() for s in (a.sets or ",".join(DEFAULT_SETS)).split(",") if s.strip()]
        for s in wanted:
            if s not in c["sets"]:
                if s not in SETS:
                    sys.exit(f"unknown set '{s}' (built in: {', '.join(SETS)}; or use --add \"a prompt\")")
                c["sets"][s] = json.loads(json.dumps(SETS[s]))
    save(c)
    base = sprite_base(c, a, force=a.new_base)
    concept = os.path.join(d, "concept.png")
    only = {int(v) for v in a.only.split(",")} if a.only else None
    # progress counts the frames that will really be drawn (drawn ones are kept)
    todo = [(s, i) for s in wanted for i in range(1, len(c["sets"][s]["frames"]) + 1)
            if (only and i in only) or (not only and (a.redraw or not os.path.exists(
                os.path.join(d, "sprites", s, f"raw-{i:02d}.png"))))]
    for si, s in enumerate(wanted):
        info = c["sets"][s]
        print(f"== {info['label']} ({s}): {len(info['frames'])} frames", flush=True)
        sdir = os.path.join(d, "sprites", s)
        os.makedirs(sdir, exist_ok=True)
        checks = info.setdefault("checks", {})
        for i, pose in enumerate(info["frames"], 1):
            out = os.path.join(sdir, f"raw-{i:02d}.png")
            if only and i not in only:
                continue
            if os.path.exists(out) and not only and not a.redraw:
                print(f"  frame {i}: already drawn")
                continue
            if os.path.exists(out):
                shutil.copy(out, os.path.join(sdir, f"raw-{i:02d}-prev.png"))
            print(f"  frame {i}: {pose[:90]}", flush=True)
            if (s, i) in todo:
                progress.report(0.95 * todo.index((s, i)) / len(todo), f"{info['label']}: frame {i}")
            checks[str(i)] = draw_sprite(c, pose, [base, concept], out,
                                         a.seed + 1000 * (si + 1) + 37 * i, a.tries, concept)
            save(c)
    pack(c, a.sizes, a.colors, a.outline)


# ------------------------------------------------------------------ packing

def palette_for(images, n):
    """One palette for every frame at this size (opaque pixels only)."""
    px = np.concatenate([im[..., :3][im[..., 3] > 0] for im in images if (im[..., 3] > 0).any()])
    # weigh each colour by the square root of how often it appears: by pixel count the big areas
    # (a green tunic) take every palette entry and small ones (skin, eyes) turn muddy
    q = (px // 8).astype(np.int32)
    keys, inv, counts = np.unique(q[:, 0] * 1024 + q[:, 1] * 32 + q[:, 2], return_inverse=True, return_counts=True)
    means = np.zeros((len(keys), 3))
    np.add.at(means, inv.ravel(), px)
    means /= counts[:, None]
    px = np.repeat(means, np.ceil(np.sqrt(counts)).astype(int), axis=0)
    strip = Image.fromarray(px.reshape(1, -1, 3).astype(np.uint8))
    return strip.quantize(colors=n, method=Image.Quantize.MEDIANCUT, kmeans=2)


def apply_palette(im, pal):
    rgb_im = Image.fromarray(np.ascontiguousarray(im[..., :3]))
    q = np.array(rgb_im.quantize(palette=pal, dither=Image.Dither.NONE).convert("RGB"))
    return np.dstack([q, im[..., 3]])


def add_outline(im, colour):
    a = im[..., 3] > 0
    grown = cv2.dilate(a.astype(np.uint8), np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], np.uint8)) > 0
    ring = grown & ~a
    out = im.copy()
    out[ring] = [*colour, 255]
    return out


def to_size(hd, size, look):
    im = Image.fromarray(hd, "RGBA").convert("RGBa")
    im = im.resize((size, size), Image.Resampling.BOX if look == "pixel" else Image.Resampling.LANCZOS)
    arr = np.array(im.convert("RGBA"))
    if look == "pixel":
        arr[..., 3] = np.where(arr[..., 3] >= 128, 255, 0)
        arr[arr[..., 3] == 0] = 0
    return arr


def colours_for(size):
    return 12 if size <= 24 else 16 if size <= 48 else 24 if size <= 96 else 32


def pack(c, sizes=None, colors=None, outline="auto"):
    """Cut out, scale and align every drawn frame, then make each sprite size."""
    d = cdir(c["name"])
    sizes = sorted({int(s) for s in (sizes.split(",") if isinstance(sizes, str) else sizes or c.get("sizes") or SIZES)})
    c["sizes"] = sizes
    look = c.get("look", "pixel")
    base = rgba_cut(os.path.join(d, "sprite-base.png"))
    if base is None:
        sys.exit("couldn't find the character in sprite-base.png")
    scale0 = FILL * HD / base["rgba"].shape[0]
    target_area = base["area"] * scale0 ** 2
    sets = {"idle-base": {"label": "Standing", "fps": 1, "files": [os.path.join(d, "sprite-base.png")]}}
    for s, info in c["sets"].items():
        files = [os.path.join(d, "sprites", s, f"raw-{i:02d}.png") for i in range(1, len(info["frames"]) + 1)]
        files = [f for f in files if os.path.exists(f)]
        if files:
            sets[s] = {"label": info["label"], "fps": info.get("fps", 10), "files": files}
    print(f"== packing {len(sets)} set(s) at {', '.join(map(str, sizes))} px ({look})", flush=True)
    hd = {}
    for s, info in sets.items():
        frames = []
        for f in info["files"]:
            cut = rgba_cut(f)
            if cut is None:
                print(f"  {s}: no character found in {os.path.basename(f)}, skipped")
                continue
            im = cut["rgba"]
            k = math.sqrt(target_area / max(cut["area"], 1))     # same body area as the base
            h, w = im.shape[:2]
            k = min(k, 0.95 * HD / h, 0.96 * HD / w)               # but it has to fit the cell
            nw, nh = max(1, round(w * k)), max(1, round(h * k))
            im = np.array(Image.fromarray(im, "RGBA").convert("RGBa")
                          .resize((nw, nh), Image.Resampling.LANCZOS).convert("RGBA"))
            cell = np.zeros((HD, HD, 4), np.uint8)
            x0 = (HD - nw) // 2
            y0 = max(0, min(HD - nh, round(BASELINE * HD) - nh))
            cell[y0:y0 + nh, x0:x0 + nw] = im
            frames.append(cell)
        hd[s] = frames
        hdir = os.path.join(d, "sprites", s, "hd")
        if os.path.isdir(hdir):
            shutil.rmtree(hdir)
        os.makedirs(hdir)
        for i, f in enumerate(frames, 1):
            Image.fromarray(f, "RGBA").save(os.path.join(hdir, f"{i:02d}.png"))
    atlas_sets = {}
    for size in sizes:
        small = {s: [to_size(f, size, look) for f in fr] for s, fr in hd.items()}
        if look == "pixel":
            n = int(colors) if colors else colours_for(size)
            pal = palette_for([f for fr in small.values() for f in fr], n)
            pcols = np.array(pal.getpalette()[:3 * n]).reshape(-1, 3)
            dark = tuple(int(v) for v in pcols[pcols.sum(axis=1).argmin()] * 0.6)
            for s in small:
                small[s] = [apply_palette(f, pal) for f in small[s]]
                if outline == "on" or (outline == "auto" and size <= 48):
                    small[s] = [add_outline(f, dark) for f in small[s]]
        cols = max(len(fr) for fr in small.values())
        atlas = np.zeros((size * len(small), size * cols, 4), np.uint8)
        for row, (s, fr) in enumerate(small.items()):
            sd = os.path.join(d, "sprites", s, str(size))
            if os.path.isdir(sd):
                shutil.rmtree(sd)
            os.makedirs(sd)
            for i, f in enumerate(fr, 1):
                Image.fromarray(f, "RGBA").save(os.path.join(sd, f"{i:02d}.png"))
                atlas[row * size:(row + 1) * size, (i - 1) * size:i * size] = f
            Image.fromarray(np.hstack(fr), "RGBA").save(os.path.join(sd, "sheet.png"))
            gif(fr, sets[s]["fps"], size, os.path.join(sd, "anim.gif"))
            atlas_sets[s] = {"label": sets[s]["label"], "row": row, "frames": len(fr), "fps": sets[s]["fps"]}
        Image.fromarray(atlas, "RGBA").save(os.path.join(d, "sprites", f"sheet-{size}.png"))
        save_json(os.path.join(d, "sprites", f"atlas-{size}.json"),
                  {"image": f"sheet-{size}.png", "cell": [size, size], "baseline": round(BASELINE * size),
                   "facing": "right", "sets": atlas_sets})
        print(f"  {size}px: sprites/sheet-{size}.png", flush=True)
    save(c)


def gif(frames, fps, size, path):
    k = max(1, 192 // size)
    ims = [Image.fromarray(f, "RGBA").resize((size * k, size * k), Image.Resampling.NEAREST) for f in frames]
    ims[0].save(path, save_all=True, append_images=ims[1:], duration=max(40, round(1000 / max(fps, 1))),
                loop=0, disposal=2)


def cmd_pack(a):
    c = load(a.name)
    if a.look:
        c["look"] = a.look
    pack(c, a.sizes, a.colors, a.outline)


# ------------------------------------------------------------------ portraits

PORTRAIT = ("Visual novel character portrait of the character in the reference image: a head-and-shoulders "
            "bust facing the viewer straight on, looking straight at the viewer, a neutral calm expression "
            "with the mouth closed and the eyes open. {style}. Same face, hair, colours and outfit as the "
            "reference: {desc} Centered, the head in the upper half of the frame, plain flat white "
            "background, no text.")
KEEP = ("Keep everything else exactly the same: the same character, head position and size, hair, "
        "outline, colours, lighting, clothes, framing and background.")


def bust_reference(c, concept, out):
    """The head and shoulders cut from the concept, enlarged to the portrait's size. Given the full
    figure, Flux keeps the full-body framing however the prompt asks for a bust."""
    cut = rgba_cut(concept)
    img = Image.open(concept).convert("RGB")
    if cut is None:
        img.save(out)
        return out
    a = cutout(np.array(img))
    ys, xs = np.nonzero(a)
    top, fig_h = ys.min(), ys.max() - ys.min()
    head = fig_h * (0.5 if c.get("style") == "chibi" else 0.3)    # head and shoulders
    rows = a[top:top + max(2, int(0.08 * fig_h))]
    cx = np.nonzero(rows)[1].mean()                                # the top of the head
    W, H = PORTRAIT_SIZE
    h = head * 1.25
    w = h * W / H
    box = (int(cx - w / 2), int(top - 0.1 * head), int(cx + w / 2), int(top - 0.1 * head + h))
    canvas = Image.new("RGB", (box[2] - box[0], box[3] - box[1]), (255, 255, 255))
    canvas.paste(img.crop(box), (0, 0))   # crop pads outside the image with black: repaint white
    arr = np.array(canvas)
    x0, y0 = max(0, -box[0]), max(0, -box[1])
    x1 = arr.shape[1] - max(0, box[2] - img.width)
    y1 = arr.shape[0] - max(0, box[3] - img.height)
    mask = np.ones(arr.shape[:2], bool)
    mask[y0:y1, x0:x1] = False
    arr[mask] = 255
    Image.fromarray(arr).resize((W, H), Image.Resampling.LANCZOS).save(out)
    return out


def align(img, ref):
    """Warp img onto ref (similarity transform from ORB matches). Returns (warped, ok)."""
    g1 = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    g2 = cv2.cvtColor(ref, cv2.COLOR_RGB2GRAY)
    orb = cv2.ORB_create(5000)
    k1, d1 = orb.detectAndCompute(g1, None)
    k2, d2 = orb.detectAndCompute(g2, None)
    if d1 is None or d2 is None:
        return img, False
    m = sorted(cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True).match(d1, d2), key=lambda x: x.distance)[:800]
    if len(m) < 20:
        return img, False
    p1 = np.float32([k1[x.queryIdx].pt for x in m])
    p2 = np.float32([k2[x.trainIdx].pt for x in m])
    M, inl = cv2.estimateAffinePartial2D(p1, p2, method=cv2.RANSAC, ransacReprojThreshold=3)
    if M is None or inl.sum() < 20:
        return img, False
    h, w = ref.shape[:2]
    return cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE), True


def feature_boxes(base, exprs):
    """Eyes (with brows) and mouth from where the expressions differ from the neutral face;
    the nose sits between them. Boxes are [x, y, w, h]."""
    h, w = base.shape[:2]
    lab0 = cv2.cvtColor(cv2.GaussianBlur(base, (5, 5), 0), cv2.COLOR_RGB2LAB).astype(np.int16)
    votes = np.zeros((h, w), np.float32)
    for e in exprs:
        lab = cv2.cvtColor(cv2.GaussianBlur(e, (5, 5), 0), cv2.COLOR_RGB2LAB).astype(np.int16)
        votes += (np.abs(lab - lab0).sum(axis=2) > 30)
    m = (votes >= max(2, 0.35 * len(exprs))).astype(np.uint8)
    m[: int(0.08 * h)] = 0
    m[int(0.85 * h):] = 0
    m[:, : int(0.12 * w)] = 0
    m[:, int(0.88 * w):] = 0
    k = max(5, w // 60)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((k, k), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, lab, st, cen = cv2.connectedComponentsWithStats(m)
    if n < 2:
        return None
    big = st[1:, cv2.CC_STAT_AREA].max()
    comps = [i for i in range(1, n) if st[i, cv2.CC_STAT_AREA] >= 0.08 * big]
    comps.sort(key=lambda i: cen[i][1])
    # split into an upper group (eyes and brows) and a lower one (mouth) at the biggest vertical gap
    if len(comps) < 2:
        return None
    tops = [(st[i, cv2.CC_STAT_TOP], st[i, cv2.CC_STAT_TOP] + st[i, cv2.CC_STAT_HEIGHT]) for i in comps]
    gaps = [(tops[j + 1][0] - max(b for _, b in tops[:j + 1]), j) for j in range(len(comps) - 1)]
    gap, j = max(gaps)
    if gap < 0.01 * h:
        return None

    def box(ids):
        x0 = min(st[i, cv2.CC_STAT_LEFT] for i in ids)
        y0 = min(st[i, cv2.CC_STAT_TOP] for i in ids)
        x1 = max(st[i, cv2.CC_STAT_LEFT] + st[i, cv2.CC_STAT_WIDTH] for i in ids)
        y1 = max(st[i, cv2.CC_STAT_TOP] + st[i, cv2.CC_STAT_HEIGHT] for i in ids)
        return [int(x0), int(y0), int(x1 - x0), int(y1 - y0)]
    eyes, mouth = box(comps[:j + 1]), box(comps[j + 1:])
    if eyes[2] < 0.12 * w or mouth[2] > 0.6 * w or mouth[1] > 0.85 * h:
        return None
    return {"eyes": eyes, "mouth": mouth, "nose": nose_between(eyes, mouth)}


def nose_between(eyes, mouth):
    cx = mouth[0] + mouth[2] / 2
    y0, y1 = eyes[1] + eyes[3], mouth[1]
    nw = max(12, round(0.22 * eyes[2]))
    if y1 - y0 < 12:
        y0, y1 = y0 - 6, y0 + 10
    return [int(cx - nw / 2), int(y0), int(nw), int(y1 - y0)]


def vision_boxes(path, w, h):
    r = score_json(lemon.describe_image(path,
        f"This front-facing character portrait is {w}x{h} pixels. Give pixel boxes [left, top, right, bottom] "
        "for: the two eyes together with the eyebrows (one box), the nose, and the mouth. "
        'Reply with JSON only: {"eyes": [...], "nose": [...], "mouth": [...]}', max_tokens=200))
    out = {}
    for k in ("eyes", "nose", "mouth"):
        v = r.get(k)
        if not (isinstance(v, list) and len(v) == 4):
            return None
        x0, y0, x1, y1 = (float(t) for t in v)
        if max(x0, x1) <= 1.5 and max(y0, y1) <= 1.5:      # answered in fractions
            x0, x1, y0, y1 = x0 * w, x1 * w, y0 * h, y1 * h
        elif max(x0, x1, y0, y1) <= 1000 and (max(x1, y1) > max(w, h)):   # 0-1000 grid
            x0, x1, y0, y1 = x0 * w / 1000, x1 * w / 1000, y0 * h / 1000, y1 * h / 1000
        if not (0 <= x0 < x1 <= w and 0 <= y0 < y1 <= h):
            return None
        out[k] = [int(x0), int(y0), int(x1 - x0), int(y1 - y0)]
    return out


def default_boxes(w, h):
    return {"eyes": [int(0.33 * w), int(0.27 * h), int(0.34 * w), int(0.09 * h)],
            "nose": [int(0.46 * w), int(0.36 * h), int(0.08 * w), int(0.05 * h)],
            "mouth": [int(0.42 * w), int(0.42 * h), int(0.16 * w), int(0.05 * h)]}


PAD = {"eyes": (0.14, 0.35), "nose": (0.35, 0.3), "mouth": (0.35, 0.6)}


def padded(box, kind, w, h):
    px, py = PAD[kind]
    x, y, bw, bh = box
    x0, y0 = max(0, round(x - px * bw)), max(0, round(y - py * bh))
    x1, y1 = min(w, round(x + bw + px * bw)), min(h, round(y + bh + py * bh))
    return [x0, y0, x1 - x0, y1 - y0]


def feather(bw, bh):
    f = max(3, int(0.18 * min(bw, bh)))
    m = np.zeros((bh, bw), np.float32)
    m[f:bh - f, f:bw - f] = 1
    m = cv2.GaussianBlur(m, (0, 0), f / 2)
    return np.clip(m * 1.15, 0, 1)


def cut_part(src, base, rect):
    x, y, bw, bh = rect
    a = feather(bw, bh)
    crop = src[y:y + bh, x:x + bw].astype(np.float32)
    ref = base[y:y + bh, x:x + bw].astype(np.float32)
    ring = (a > 0.05) & (a < 0.7)   # match the skin around the feature to the outline's
    if ring.sum() > 20:
        gain = np.clip(ref[ring].mean(axis=0) / np.maximum(crop[ring].mean(axis=0), 1), 0.85, 1.15)
        crop = np.clip(crop * gain, 0, 255)
    return np.dstack([crop.astype(np.uint8), (a * 255).astype(np.uint8)])


def cut_parts(c, p):
    """Eyes, nose and mouth patches from every expression/nose drawing, using outline 1's boxes."""
    d = os.path.join(cdir(c["name"]), "portrait")
    base = rgb(os.path.join(d, p["bases"][0]["file"]))
    h, w = base.shape[:2]
    boxes = p["bases"][0]["boxes"]
    os.makedirs(os.path.join(d, "parts"), exist_ok=True)
    parts = {"eyes": [], "nose": [], "mouth": []}
    sources = [("neutral", base)] + [(e, rgb(os.path.join(d, f"expr-{e}.png"))) for e in p["expressions"]
                                     if os.path.exists(os.path.join(d, f"expr-{e}.png"))]
    for kind in ("eyes", "mouth"):
        rect = padded(boxes[kind], kind, w, h)
        for e, img in sources:
            f = f"parts/{kind}-{e}.png"
            Image.fromarray(cut_part(img, base, rect), "RGBA").save(os.path.join(d, f))
            parts[kind].append({"name": e, "file": f, "rect": rect})
    rect = padded(boxes["nose"], "nose", w, h)
    for n, img in [("base", base)] + [(n, rgb(os.path.join(d, f"nose-{n}.png"))) for n in p["noses"]
                                      if os.path.exists(os.path.join(d, f"nose-{n}.png"))]:
        f = f"parts/nose-{n}.png"
        Image.fromarray(cut_part(img, base, rect), "RGBA").save(os.path.join(d, f))
        parts["nose"].append({"name": n, "file": f, "rect": rect})
    p["parts"] = parts
    print(f"  parts: {len(parts['eyes'])} eyes, {len(parts['nose'])} noses, {len(parts['mouth'])} mouths")


def portrait_json(c):
    return os.path.join(cdir(c["name"]), "portrait", "portrait.json")


def cmd_portrait(a):
    c = load(a.name)
    d = os.path.join(cdir(c["name"]), "portrait")
    os.makedirs(d, exist_ok=True)
    pj = portrait_json(c)
    p = json.load(open(pj)) if os.path.exists(pj) else {"bases": [], "expressions": [], "noses": [],
                                                         "saved": [], "size": list(PORTRAIT_SIZE)}
    W, H = PORTRAIT_SIZE
    size = f"{W}x{H}"
    concept = os.path.join(cdir(c["name"]), "concept.png")
    base1 = os.path.join(d, "base-1.png")
    only = {s.strip() for s in a.only.split(",")} if a.only else None
    if a.add:
        key = slug(a.add, 24) or "custom"
        EXPRESSIONS[key] = a.add
        c.setdefault("custom_expressions", {})[key] = a.add
        only = (only or set()) | {key}
        if key not in p["expressions"]:
            p["expressions"].append(key)
    EXPRESSIONS.update(c.get("custom_expressions", {}))
    if not os.path.exists(base1) or a.new_base:
        print("== the bust (outline 1)", flush=True)
        t = time.time()
        ref_img = bust_reference(c, concept, os.path.join(d, "bust-reference.png"))
        write_png(base1, lemon.edit_image(PORTRAIT.format(style=style_text(c), desc=c["description"].rstrip(".") + "."),
                                          [ref_img], size=size, seed=a.seed)[0])
        print(f"  base-1.png  ({time.time() - t:.0f}s)")
        p["bases"] = [{"file": "base-1.png", "shape": "as drawn"}]
        p["expressions"] = p["expressions"] if only else []
        only = None   # a new bust: everything is redrawn
    ref = rgb(base1)
    if only is None:
        p["expressions"] = [e.strip() for e in (a.expressions or ",".join(EXPRESSIONS)).split(",") if e.strip()]
        for e in p["expressions"]:
            if e not in EXPRESSIONS:
                sys.exit(f"unknown expression '{e}' (built in: {', '.join(EXPRESSIONS)}; or --add \"winking\")")
        # face outlines: edits of the bust, so they stay lined up with it
        p["bases"] = p["bases"][:1]
        print(f"== {a.outlines - 1} more face outline(s)", flush=True)
        for k in range(2, a.outlines + 1):
            shape = FACE_SHAPES[(k - 2) % len(FACE_SHAPES)]
            f = os.path.join(d, f"base-{k}.png")
            t = time.time()
            write_png(f, lemon.edit_image(f"Change only the shape of the face to {shape}. Keep the same eyes, "
                                          f"eyebrows, nose, mouth and expression. {KEEP}", [base1],
                                          size=size, seed=a.seed + k)[0])
            img, ok = align(rgb(f), ref)
            Image.fromarray(img).save(f)
            p["bases"].append({"file": f"base-{k}.png", "shape": shape})
            print(f"  base-{k}.png: {shape}  ({time.time() - t:.0f}s{'' if ok else ', not aligned'})", flush=True)
    todo = [e for e in p["expressions"] if only is None or e in only]
    print(f"== {len(todo)} expression(s)", flush=True)
    for i, e in enumerate(todo):
        progress.report(0.15 + 0.65 * i / max(len(todo), 1), f"expression {e}")
        f = os.path.join(d, f"expr-{e}.png")
        t = time.time()
        write_png(f, lemon.edit_image(f"Change only the facial expression to {EXPRESSIONS[e]}. {KEEP}", [base1],
                                      size=size, seed=a.seed + 101 + i + (500 if only else 0))[0])
        img, ok = align(rgb(f), ref)
        Image.fromarray(img).save(f)
        print(f"  {e}  ({time.time() - t:.0f}s{'' if ok else ', not aligned'})", flush=True)
    if only is None:
        p["noses"] = list(NOSES)
        print(f"== {len(NOSES)} noses", flush=True)
        for i, (n, desc) in enumerate(NOSES.items()):
            f = os.path.join(d, f"nose-{n}.png")
            write_png(f, lemon.edit_image(f"Change only the nose to {desc}. {KEEP}", [base1],
                                          size=size, seed=a.seed + 301 + i)[0])
            img, _ = align(rgb(f), ref)
            Image.fromarray(img).save(f)
            print(f"  {n}", flush=True)
    if only is None or not p["bases"][0].get("boxes"):
        exprs = [rgb(os.path.join(d, f"expr-{e}.png")) for e in p["expressions"]
                 if os.path.exists(os.path.join(d, f"expr-{e}.png"))]
        boxes, how = feature_boxes(ref, exprs), "from the expression differences"
        if not boxes:
            boxes, how = vision_boxes(base1, W, H), "from the vision model"
        if not boxes:
            boxes, how = default_boxes(W, H), "default positions: adjust them in the portal"
        print(f"  face parts found {how}: " + ", ".join(f"{k} {v}" for k, v in boxes.items()))
        for b in p["bases"]:
            b["boxes"] = json.loads(json.dumps(boxes))
    cut_parts(c, p)
    save_json(pj, p)
    save(c)
    print(f"  {pj}")


def cmd_cut(a):
    c = load(a.name)
    pj = portrait_json(c)
    if not os.path.exists(pj):
        sys.exit("no portrait yet")
    p = json.load(open(pj))
    cut_parts(c, p)
    save_json(pj, p)


# ------------------------------------------------------------------ main

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("new", help="concept art (drawn, or your own image)")
    s.add_argument("name")
    s.add_argument("description", nargs="?")
    s.add_argument("--image", help="use this concept art instead of drawing one")
    s.add_argument("--style", default="anime", help=f"{', '.join(STYLES)}, or your own words")
    s.add_argument("--options", type=int, default=4, help="concept options to draw (default 4)")
    s.add_argument("--seed", type=int, default=42)
    s.add_argument("--force", action="store_true")
    s = sub.add_parser("pick", help="use one of the concept options")
    s.add_argument("name")
    s.add_argument("option", type=int)
    for cmd in ("sprites", "pack"):
        s = sub.add_parser(cmd, help="draw sprite sets" if cmd == "sprites" else "re-make the sized sprites")
        s.add_argument("name")
        s.add_argument("--sizes", help=f"cell sizes in pixels (default {','.join(map(str, SIZES))})")
        s.add_argument("--look", choices=list(SPRITE_LOOKS), help="pixel (default) or smooth")
        s.add_argument("--colors", type=int, help="palette size for the pixel look (default by size)")
        s.add_argument("--outline", choices=["auto", "on", "off"], default="auto",
                       help="1-pixel outline (auto: at 48 px and smaller)")
        if cmd == "sprites":
            s.add_argument("--sets", help=f"comma-separated, default {','.join(DEFAULT_SETS)} "
                                          f"(also: {', '.join(k for k in SETS if k not in DEFAULT_SETS)})")
            s.add_argument("--add", help="a new set from a prompt, e.g. 'casting a fireball'")
            s.add_argument("--frames", type=int, help="with --add: how many frames (default: the model decides)")
            s.add_argument("--only", help="redraw these frames of the set, e.g. 2,4")
            s.add_argument("--redraw", action="store_true", help="redraw frames that already exist")
            s.add_argument("--new-base", action="store_true", help="redraw the side-view sprite base first")
            s.add_argument("--tries", type=int, default=2, help="tries per frame, the best is kept (default 2)")
            s.add_argument("--seed", type=int, default=42)
    s = sub.add_parser("portrait", help="visual novel portrait parts")
    s.add_argument("name")
    s.add_argument("--outlines", type=int, default=3, help="face outlines (default 3)")
    s.add_argument("--expressions", help=f"comma-separated (default: all of {', '.join(EXPRESSIONS)})")
    s.add_argument("--add", help="one more expression from a description, e.g. 'winking playfully'")
    s.add_argument("--only", help="redraw just these expressions")
    s.add_argument("--new-base", action="store_true", help="redraw the bust (and so everything)")
    s.add_argument("--seed", type=int, default=42)
    s = sub.add_parser("cut", help="re-cut the portrait parts after moving their boxes")
    s.add_argument("name")
    a = ap.parse_args()
    if getattr(a, "options", None) is not None and not 1 <= a.options <= 8:
        sys.exit("--options must be 1 to 8")
    if getattr(a, "outlines", None) is not None and not 1 <= a.outlines <= 1 + len(FACE_SHAPES):
        sys.exit(f"--outlines must be 1 to {1 + len(FACE_SHAPES)}")
    if getattr(a, "only", None) and a.cmd == "sprites" and not (a.sets and "," not in a.sets):
        sys.exit("--only needs one set, e.g. --sets run --only 2")
    {"new": cmd_new, "pick": cmd_pick, "sprites": cmd_sprites, "pack": cmd_pack,
     "portrait": cmd_portrait, "cut": cmd_cut}[a.cmd](a)


if __name__ == "__main__":
    main()
