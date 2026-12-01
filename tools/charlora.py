"""Train a LoRA so Flux draws one character, object or style consistently.

From a storyboard's cast member (training pictures drawn by Flux from their character sheet):
  charlora dataset STORY CHARACTER     # ~24 training pictures + captions (~25 min)
  charlora train STORY CHARACTER       # train and install (~3 h on Strix Halo)
  charlora all STORY CHARACTER         # both in a row

From your own pictures (a gallery):
  charlora new NAME --kind character|object|style [--base flux|zimage|chroma] [--subject "a woman"]
  charlora add NAME PICTURE...         # copy pictures into the training set
  charlora caption NAME                # vision model writes the missing captions (~5 s each)
  charlora train NAME                  # train and install

  charlora install NAME [--checkpoint 1000]   # (re)install, e.g. an earlier save

Projects live in out/loras/<name>/ (see loras.py): data/ holds each picture with a .txt caption.

Captions say what varies from picture to picture and leave out what the LoRA should learn, so
that the trigger word absorbs it: a character's face, hair, build (and outfit, unless it changes),
an object's design, or a style's medium and technique. A style caption describes only the content.

train: ai-toolkit in its own Python 3.12 environment with ROCm PyTorch (see README, "LoRAs";
LORA_TRAIN, default ~/apps/lora-train), on FLUX.2 Klein base 4B. Lemonade's models are unloaded
first: training needs ~22 GB of GPU memory and most of the system RAM. Under the portal (a
systemd service with a memory cap) the trainer runs in its own systemd scope, outside that cap.

install: models/flux2/loras/<name>.safetensors + <name>.json (trigger, kind, strength), so
makeimage --lora NAME and the portal's 2D tab can use it; a storyboard character's cast entry
also gets "lora", "trigger" and "lora_weight", and their shots are drawn with it.
"""
import argparse, json, os, re, shutil, subprocess, sys

TOOLS = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, TOOLS)
import lemon  # noqa: E402
import loras  # noqa: E402
import progress  # noqa: E402

ROOT = os.path.dirname(TOOLS)
TOTAL_CUS = 40   # Strix Halo (Radeon 8060S)
TRAIN = loras.TRAIN
STEPS = 1250
SECS_PER_STEP = {"flux": 9.1, "zimage": 10.4, "chroma": 19.9}   # measured with 8 CUs reserved (see README)
MIN_IMAGES = 10

VARIATIONS = [   # (size, what varies)
    ("768x1024", "head and shoulders portrait, facing the camera, neutral expression, soft window light, plain grey wall behind"),
    ("768x1024", "close-up of the face, three-quarter view to the left, slight smile, golden hour sunlight, blurred city street behind"),
    ("768x1024", "close-up of the face in profile facing right, serious expression, overcast daylight, blurred office behind"),
    ("768x1024", "medium shot from the waist up, arms crossed, confident smile, bright modern office"),
    ("1024x768", "medium shot, sitting at a desk typing on a laptop, focused expression, evening desk lamp light"),
    ("768x1024", "full body, standing on a city sidewalk, hands in pockets, morning light"),
    ("768x1024", "full body, walking towards the camera on a tree-lined street, mid-stride, sunset backlight"),
    ("1024x768", "medium shot, laughing, looking off to the right, cafe interior, warm light"),
    ("768x1024", "close-up, looking down at a phone in the hand, concentrating, night street with neon light"),
    ("768x1024", "head and shoulders, looking up and to the left, thoughtful, soft studio light on a dark background"),
    ("1024x768", "medium shot from a low angle, standing by a black car, proud expression, daylight"),
    ("768x1024", "close-up, surprised expression with raised eyebrows, flat even light, white background"),
    ("768x1024", "three-quarter view from behind the right shoulder, turning the head towards the camera, office corridor"),
    ("1024x768", "wide shot, standing in a large empty lobby with marble floors, small in the frame, cool light"),
    ("768x1024", "medium shot, bowing politely with hands at the sides, plain street background"),
    ("768x1024", "close-up from a high angle, looking up at the camera, friendly smile, outdoor shade"),
    ("1024x768", "medium shot, shaking hands with someone off-screen on the right, only their arm visible, office"),
    ("768x1024", "head and shoulders, three-quarter view to the right, slight frown, rainy window behind"),
    ("768x1024", "full body, sitting on a park bench, relaxed, afternoon sun"),
    ("1024x768", "medium close-up, talking with a hand raised in explanation, conference room, daylight"),
    ("768x1024", "close-up, eyes closed, calm, soft backlight rim light"),
    ("768x1024", "medium shot, holding a small box with both hands, excited smile, street at golden hour"),
    ("1024x768", "medium shot in profile facing left, looking through a glass door, reflections, evening"),
    ("768x1024", "head and shoulders, big open-mouthed laugh, bright daylight, green trees behind"),
]

CHECK = ("Image 1 is a reference photo of a person. Is image 2 the same person (same face, hair, glasses "
         "or other accessories, clothes)? Also: is image 2 a clean realistic photo with exactly one person, "
         'no extra limbs, no text? Answer JSON only: {"same": 0-10, "clean": 0-10, "note": "a few words"}')

CONFIG = """job: extension
config:
  name: "{name}"
  process:
    - type: 'sd_trainer'
      training_folder: "{out}"
      device: cuda:0
      trigger_word: "{trigger}"
      performance_log_every: 50
      network: {{type: "lora", linear: 16, linear_alpha: 16}}
      save: {{dtype: float16, save_every: 250, max_step_saves_to_keep: 8, push_to_hub: false}}
      datasets:
        - folder_path: "{data}"
          caption_ext: "txt"
          caption_dropout_rate: 0.05
          cache_latents_to_disk: {cache}
          resolution: [512, 768]
      train:
        batch_size: 1
        steps: {steps}
        gradient_accumulation_steps: 1
        train_unet: true
        train_text_encoder: false
        gradient_checkpointing: true
        noise_scheduler: "flowmatch"
        timestep_type: "weighted"
        optimizer: "adamw"
        lr: 1e-4
        unload_text_encoder: false
        ema_config: {{use_ema: false}}
        dtype: bf16
      model:
{model}
        quantize: false
        quantize_te: false
      sample:
        sampler: "flowmatch"
        sample_every: 250
        skip_first_sample: true
        width: 512
        height: 704
{sample}
        seed: 42
        walk_seed: false
        prompts:
{prompts}
"""

# What each base trains on (ai-toolkit `model:` lines) and how its test pictures are drawn.
# Z-Image Turbo is distilled: the training adapter undoes that while training and is taken out
# again for the test pictures and in the saved LoRA, so it applies to Turbo (and its fine-tunes).
BASE_CONFIG = {
# cache: caching latents first moves the diffusion model and text encoder to system RAM while the
# VAE works (ai-toolkit's "cache_latents" device preset). This machine has ~30 GB of RAM: Chroma
# (17.8 + 9.5 GB) was killed there, so Z-Image and Chroma encode each picture as they go instead.
    "flux": {"cache": "true", "model": ['arch: "flux2_klein_4b"', 'name_or_path: "black-forest-labs/FLUX.2-klein-base-4B"'],
             "sample": ["guidance_scale: 4", "sample_steps: 20"]},
    "zimage": {"cache": "false", "model": ['arch: "zimage"', 'name_or_path: "Tongyi-MAI/Z-Image-Turbo"',
                         'assistant_lora_path: "ostris/zimage_turbo_training_adapter/zimage_turbo_training_adapter_v2.safetensors"'],
               "sample": ["guidance_scale: 1", "sample_steps: 8"]},
    "chroma": {"cache": "false", "model": ['arch: "chroma"', 'name_or_path: "lodestones/Chroma1-HD"'],
               # real guidance encodes a negative prompt too: ai-toolkit's default (False) crashes the tokenizer
               "sample": ["guidance_scale: 4", "sample_steps: 20", 'neg: ""']},
}

SAMPLE_PROMPTS = {   # what training shows every 250 steps: one familiar setting, one new one
    "character": ["{prefix} Medium shot, standing in a busy train station, evening light.",
                  "{prefix} Close-up portrait, smiling, outdoors in soft daylight."],
    "object": ["{prefix} On a wooden table in a sunlit workshop.",
               "{prefix} Held in someone's hand, outdoors, shallow depth of field."],
    "style": ["A lighthouse on a cliff above stormy waves, {prefix}.",
              "A woman reading a book in a cafe by the window, {prefix}."],
}

# ---------------------------------------------------------------- captions

# Characters and objects: the model fills in separate fields and the caption is built from them,
# so what the LoRA should absorb (looks, clothes, design) can be left out reliably: told "don't
# describe the clothes" in free text, it still wrote "in a blue suit" every time.
FIELDS = {
    "character": [   # (key, what to put there); "clothes" is dropped when the outfit is part of them
        ("framing", "close-up / head and shoulders / medium shot / full body / wide shot"),
        ("angle", "camera angle and which way they face, e.g. 'three-quarter view to the left, low angle'"),
        ("pose", "pose and action, e.g. 'arms crossed', 'walking towards the camera'"),
        ("expression", "facial expression, or empty if the face isn't visible"),
        ("holding", "what they hold or use, or empty"),
        ("clothes", "what they wear, briefly"),
        ("setting", "where they are and the background"),
        ("lighting", "light and time of day"),
        ("medium", "only if it isn't a photo: 'drawing', '3D render'... else empty"),
    ],
    "object": [
        ("viewpoint", "viewpoint and angle, e.g. 'three-quarter view from above'"),
        ("visible", "how much of it is visible, e.g. 'whole', 'close-up of the handle'"),
        ("placement", "where it is and what is next to it, e.g. 'lying on a stone floor beside a torch'"),
        ("held", "who holds or uses it and how, or empty"),
        ("setting", "the background"),
        ("lighting", "light and time of day"),
        ("medium", "only if it isn't a photo: 'drawing', '3D render'... else empty"),
    ],
}
CAPTION_ASK = {
    "character": (
        "This picture is training data for a LoRA that teaches an image model one specific {subject}, "
        "called '{trigger}'. Describe the picture in the fields below, a few words each. The name stands for "
        "their face, eyes, skin, hair, age and build{outfit}, so never describe those, in any field. Don't use "
        "their name, 'a person' or 'the {noun}' anywhere."),
    "object": (
        "This picture is training data for a LoRA that teaches an image model one specific object, {subject}, "
        "called '{trigger}'. Describe the picture in the fields below, a few words each. The name stands for "
        "its shape, colours, materials, markings and design, so never describe those, in any field, and "
        "don't name it."),
    "style": (
        "This picture is training data for a LoRA that teaches an image model an art style, called "
        "'{trigger} style'. Write the caption for it. Describe only the content, plainly: the subject, what "
        "it is doing, the setting, the composition and framing, the time of day, and colours of things only "
        "where needed to tell them apart. Do NOT name or describe the style, medium or technique (no "
        "'painting', 'illustration', 'anime', 'watercolour', 'photo', 'line art', 'brush strokes', "
        "'palette', 'shading', 'rendered', 'stylised', and no mood or quality words): the style name stands "
        "for all of that."),
}
CAPTION_PROBLEMS = {
    "character": "more than one person, the face hidden, turned away or tiny, heavy blur, text, a watermark or "
                 "logo, a collage of several pictures, a heavy filter",
    "object": "several of them, mostly hidden or cut off, heavy blur, text, a watermark or logo, a collage",
    "style": "text, a watermark or signature, a frame or border, a collage of several pictures, very low "
             "resolution, a photo of a screen or page",
}
PROBLEM_ASK = ("\nAlso say if the picture is a poor training example because of: {problems}. Leave 'problem' "
               "empty if it is fine.")
# Asked of every picture, whatever the kind: Z-Image and Chroma LoRAs may not be trained on sets
# that show real people (loras.py, POLICY). Drawings and stylised art of people don't count.
REAL_PERSON_ASK = ("\nAlso answer 'real_person': true if a real, photographic-looking human being is shown with "
                   "their face visible (a photo, or a photorealistic render of a person), false otherwise "
                   "(drawings, paintings, cartoons, anime, stylised 3D, no face, no person).")


def fields_for(meta):
    f = FIELDS.get(meta["kind"])
    if f and meta["kind"] == "character" and meta.get("outfit", True):
        f = [x for x in f if x[0] != "clothes"]
    return f


def caption_question(meta):
    k = meta["kind"]
    subject = meta["subject"] or loras.DEFAULT_SUBJECT[k]
    noun = re.sub(r"^(a|an|the)\s+", "", subject)
    q = CAPTION_ASK[k].format(subject=subject, noun=noun, trigger=meta["trigger"],
                              outfit=", clothes and accessories" if meta.get("outfit", True) else "")
    if meta.get("notes", "").strip():
        q += " Notes from the person who made the set (follow them): " + meta["notes"].strip()
    q += PROBLEM_ASK.format(problems=CAPTION_PROBLEMS[k]) + REAL_PERSON_ASK
    f = fields_for(meta)
    if f:
        q += "\nFields:\n" + "\n".join(f"- {key}: {what}" for key, what in f)
        shape = ", ".join(f'"{key}": "..."' for key, _ in f)
        return q + f'\nAnswer JSON only: {{{shape}, "problem": "", "real_person": false}}'
    return q + (" Keep it to one or two plain sentences, 12-40 words, no preamble.\n"
                'Answer JSON only: {"caption": "...", "problem": "", "real_person": false}')


def clean_desc(meta, desc):
    """Strip what the model wasn't meant to say: a leading 'The man...' or the trigger itself."""
    desc = re.sub(r"\s+", " ", desc or "").strip().strip('"')
    desc = re.sub(rf"\b{re.escape(meta['trigger'])}\b( style)?,?\s*", "", desc, flags=re.I)
    desc = re.sub(r"^(this|the) (picture|image|photo)( shows| is)?\s*", "", desc, flags=re.I)
    return desc


def _real_person(j):
    """The model's real_person answer as True/False, or None if it gave none (asked again later)."""
    v = j.get("real_person")
    if isinstance(v, bool):
        return v
    if str(v).strip().lower() in ("true", "yes"):
        return True
    if str(v).strip().lower() in ("false", "no"):
        return False
    return None


def caption_one(meta, image_path, tries=3):
    """(caption, problem, real_person) for one training picture."""
    q = caption_question(meta)
    last = ""
    for _ in range(tries):
        txt = lemon.describe_image(image_path, q, max_tokens=300)
        last = txt
        real = None
        try:
            j = json.loads(txt[txt.index("{"):txt.rindex("}") + 1])
            problem = str(j.get("problem") or "")
            real = _real_person(j)
            f = fields_for(meta)
            if f:
                parts = [re.sub(r"\s+", " ", str(j.get(key) or "")).strip().strip(".") for key, _ in f]
                desc = ", ".join(p for p in parts if p and p.lower() not in ("none", "n/a", "empty", "nothing"))
            else:
                desc = str(j.get("caption") or "")
        except ValueError:   # no JSON: take the text as the caption if it looks like one
            desc, problem = (txt if 6 <= len(txt.split()) <= 80 and "{" not in txt else ""), ""
        desc = clean_desc(meta, desc)
        if len(desc.split()) >= 4:
            problem = problem.strip().rstrip(".")
            if re.fullmatch(r"(none|no|fine|n/?a|ok|empty|nothing|no problems?|-)?", problem.lower()):
                problem = ""
            return loras.assemble(meta, desc), problem[:160], real
    raise RuntimeError(f"the vision model gave no usable caption ({last[:120]!r})")


PERSON_CHECK = ("Is a real, photographic-looking human being shown in this picture with their face visible (a "
                "photo, or a photorealistic render of a person)? Drawings, paintings, cartoons, anime and "
                'stylised 3D don\'t count. Answer JSON only: {"real_person": true or false}')


def check_person(image_path, tries=3):
    """True if the picture shows a real-looking person. Unclear answers count as True (fail closed)."""
    for _ in range(tries):
        txt = lemon.describe_image(image_path, PERSON_CHECK, max_tokens=40)
        try:
            v = _real_person(json.loads(txt[txt.index("{"):txt.rindex("}") + 1]))
        except ValueError:
            v = None
        if v is not None:
            return v
    return True


def real_person_gate(meta):
    """POLICY (loras.py): a Z-Image or Chroma LoRA may not learn real people. Checks every picture
    not checked yet, then refuses the set if more than lora_limit show a real-looking person."""
    if meta["base"] in loras.CHARACTER_BASES:
        return
    flagged, unchecked = loras.real_people(meta["name"])
    if unchecked:
        print(f"== checking {len(unchecked)} picture(s) for real people ({loras.BASES[meta['base']]['label']} "
              f"LoRAs may not learn them)", flush=True)
    for im in unchecked:
        note = loras.read_note(meta["name"], im) or {}
        note["real_person"] = check_person(os.path.join(loras.data_dir(meta["name"]), im))
        loras.write_note(meta["name"], im, note)
        if note["real_person"]:
            flagged.append(im)
    if len(flagged) > loras.lora_limit:
        sys.exit(f"{len(flagged)} pictures show a real-looking person ({', '.join(sorted(flagged)[:8])}). "
                 f"{loras.BASES[meta['base']]['label']} LoRAs can't be trained on real people; remove those "
                 "pictures, or make this LoRA for Flux instead.")


# ---------------------------------------------------------------- storyboard cast

def story(name):
    d = os.path.join(ROOT, "out", "story", name)
    p = os.path.join(d, "storyboard.json")
    if not os.path.exists(p):
        sys.exit(f"no storyboard {name}")
    return d, json.load(open(p))


def member(sb, who):
    c = next((c for c in sb.get("cast") or [] if c["name"] == who), None)
    if not c:
        sys.exit(f"{who} isn't in the cast: {', '.join(c['name'] for c in sb.get('cast') or [])}")
    return c


def noun_for(c):
    m = re.match(r"(?:the |a |an )?(man|woman|boy|girl)\b", c.get("tag", ""), re.I)
    return f"a {m.group(1).lower()}" if m else "a person"


def best_frame(d, sb, who):
    """The film frame that shows them best: alone, closest framing, best check score."""
    rank = {"close-up": 0, "reaction": 1, "medium": 2, "over-the-shoulder": 4, "wide": 5, "insert": 9}
    best = None
    for i, k in enumerate(sb["keyframes"]):
        p = os.path.join(d, f"key-{i:02d}.png")
        if k.get("who") != [who] or not os.path.exists(p):
            continue
        c = (sb.get("checks") or {}).get(str(i)) or {}
        m = re.search(r"matches (\d+)", c.get("note", ""))
        key = (rank.get(k.get("size"), 6), -(int(m.group(1)) if m else 0))
        if best is None or key < best[0]:
            best = (key, p)
    return best[1] if best else None


def story_refs(d, sb, who):
    sheet = os.path.join(d, "refs", f"{who}.png")
    film = best_frame(d, sb, who)
    return [p for p in (sheet, film) if p and os.path.exists(p)], film or sheet


def project_for_story(story_name, who):
    """The LoRA project for a cast member (made on first use)."""
    meta = loras.load(who)
    if meta:
        src = meta.get("source") or {}
        if src.get("story") not in (None, story_name):
            sys.exit(f"a LoRA project called {who} already exists for {src.get('story') or 'a gallery'}")
        if not src:
            meta["source"] = {"story": story_name, "character": who}
            loras.save(meta)
        return meta
    d, sb = story(story_name)
    c = member(sb, who)
    return loras.create(who, "character", subject=noun_for(c), source={"story": story_name, "character": who})


def cmd_dataset(a, meta):
    src = meta.get("source") or {}
    if not src.get("story"):
        sys.exit("dataset draws training pictures for a storyboard character; for your own pictures use add")
    d, sb = story(src["story"])
    c = member(sb, src["character"])
    refs, check_ref = story_refs(d, sb, c["name"])
    if not refs:
        sys.exit(f"no character sheet (refs/{c['name']}.png) or frame of {c['name']} alone")
    out = loras.data_dir(meta["name"])
    os.makedirs(out, exist_ok=True)
    trig = meta["trigger"]
    look = re.sub(r"\s+", " ", c.get("look", ""))[:500]
    print(f"== training pictures for {c['name']} (trigger {trig}) from "
          f"{', '.join(os.path.basename(r) for r in refs)} -> {out}")
    todo = [i for i in range(len(VARIATIONS)) if not os.path.exists(os.path.join(out, f"{i:02d}.png"))]
    for n, i in enumerate(todo):
        size, what = VARIATIONS[i]
        progress.report(n / len(todo), f"picture {n + 1} of {len(todo)}")
        png = os.path.join(out, f"{i:02d}.png")
        for attempt in range(3):
            prompt = (f"A realistic photograph of the same person as in the reference images: the same face, "
                      f"hair, glasses and clothes. {look} {what[0].upper() + what[1:]}. Natural skin texture, "
                      f"sharp focus. Only this one person, no other people, no text.")
            tmp = png + ".try.png"
            open(tmp, "wb").write(lemon.edit_image(prompt, refs, size=size, seed=1000 + 17 * i + attempt)[0])
            txt = lemon.describe_image([check_ref, tmp], CHECK, max_tokens=150)
            try:
                j = json.loads(txt[txt.index("{"):txt.rindex("}") + 1])
            except ValueError:
                j = {"same": 0, "clean": 0, "note": "unreadable"}
            ok = float(j.get("same", 0)) >= 7 and float(j.get("clean", 0)) >= 7
            print(f"  {i:02d} try {attempt + 1}: same {j.get('same')}/10, clean {j.get('clean')}/10"
                  f"{'' if ok else ': ' + str(j.get('note', ''))[:80]}", flush=True)
            if ok:
                os.replace(tmp, png)
                loras.write_caption(meta["name"], f"{i:02d}.png", loras.assemble(meta, what))
                break
        else:
            try:
                os.remove(tmp)
            except OSError:
                pass
    n = len(loras.images(meta["name"]))
    progress.report(1.0, f"{n} pictures")
    print(f"  {n} training pictures in {out}: look through them and delete any that aren't {c['name']}")


# ---------------------------------------------------------------- gallery

def cmd_add(a, meta):
    if not a.pictures:
        sys.exit("add: name the pictures to copy in")
    os.makedirs(loras.data_dir(meta["name"]), exist_ok=True)
    for p in a.pictures:
        ext = os.path.splitext(p)[1].lower()
        if ext not in loras.IMAGE_EXT or not os.path.isfile(p):
            print(f"  skipped {p}: not a png, jpg or webp picture")
            continue
        dst = loras.next_stem(meta["name"]) + (".jpg" if ext == ".jpeg" else ext)
        shutil.copy(p, os.path.join(loras.data_dir(meta["name"]), dst))
        print(f"  {os.path.basename(p)} -> {dst}")


def cmd_caption(a, meta):
    ims = loras.images(meta["name"])
    if a.only:
        want = set(a.only.split(","))
        ims = [i for i in ims if i in want or os.path.splitext(i)[0] in want]
    todo = [i for i in ims if a.redo or not loras.read_caption(meta["name"], i)]
    results = {}
    if not a.json:
        print(f"== captions for {len(todo)} picture(s) of {meta['name']} ({meta['kind']}, trigger {meta['trigger']})")
    for n, im in enumerate(todo):
        progress.report(n / max(len(todo), 1), f"caption {n + 1} of {len(todo)}")
        path = os.path.join(loras.data_dir(meta["name"]), im)
        if not os.path.exists(path):   # removed while we worked
            continue
        before = os.path.getmtime(loras.caption_path(meta["name"], im)) \
            if os.path.exists(loras.caption_path(meta["name"], im)) else None
        cap, problem, real = caption_one(meta, path)
        if not os.path.exists(path):
            continue
        now = os.path.getmtime(loras.caption_path(meta["name"], im)) \
            if os.path.exists(loras.caption_path(meta["name"], im)) else None
        if now != before:   # someone wrote this caption by hand meanwhile: theirs wins
            continue
        note = {"problem": problem, "by": "vision"}
        if real is not None:
            note["real_person"] = real
        loras.write_caption(meta["name"], im, cap, note)
        results[im] = {"caption": cap, "problem": problem, "real_person": real}
        if not a.json:
            print(f"  {im}: {cap}" + (f"\n    ! {problem}" if problem else ""), flush=True)
    progress.report(1.0)
    if a.json:
        print(json.dumps(results))


# ---------------------------------------------------------------- training

def prepare_captions(meta):
    """Every picture needs a caption with the trigger word in it."""
    ims = loras.images(meta["name"])
    missing = [i for i in ims if not loras.read_caption(meta["name"], i)]
    if missing:
        sys.exit(f"{len(missing)} picture(s) have no caption ({', '.join(missing[:5])}): run charlora caption first")
    for im in ims:
        c = loras.read_caption(meta["name"], im)
        if not loras.has_trigger(meta, c):
            loras.write_caption(meta["name"], im, loras.assemble(meta, c))
    return ims


def cmd_train(a, meta):
    py = os.path.join(TRAIN, "venv", "bin", "python")
    tk = os.path.join(TRAIN, "ai-toolkit")
    if not (os.path.exists(py) and os.path.isdir(tk)):
        sys.exit(f"the training environment isn't set up in {TRAIN}: see README, 'LoRAs'")
    try:   # POLICY (loras.py), again here: lora.json is a plain file anyone could edit
        loras.check_base(meta["kind"], meta["base"])
    except ValueError as e:
        sys.exit(str(e))
    if a.base and a.base != meta["base"]:
        sys.exit(f"{meta['name']} is a {loras.BASES[meta['base']]['label']} LoRA, not {a.base}")
    ims = prepare_captions(meta)
    if len(ims) < MIN_IMAGES:
        sys.exit(f"only {len(ims)} training pictures; at least {MIN_IMAGES} are needed (15-40 is best)")
    real_person_gate(meta)   # POLICY: no real people in Z-Image/Chroma sets
    name = loras.output_name(meta)
    bc = BASE_CONFIG[meta["base"]]
    cfg = os.path.join(TRAIN, "configs", f"{meta['name']}.yaml")
    os.makedirs(os.path.dirname(cfg), exist_ok=True)
    pre = loras.prefix(meta)
    prompts = "\n".join(f"          - {json.dumps(p.format(prefix=pre))}" for p in SAMPLE_PROMPTS[meta["kind"]])
    open(cfg, "w").write(CONFIG.format(name=name, out=os.path.join(TRAIN, "output"), trigger=meta["trigger"],
                                       data=loras.data_dir(meta["name"]), steps=a.steps, prompts=prompts,
                                       cache=bc["cache"], model="\n".join("        " + x for x in bc["model"]),
                                       sample="\n".join("        " + x for x in bc["sample"])))
    if os.path.isdir(loras.output_dir(meta)) and not a.resume:
        # a fresh run: ai-toolkit would otherwise carry on from the last save
        old = loras.output_dir(meta) + ".old"
        shutil.rmtree(old, ignore_errors=True)
        os.replace(loras.output_dir(meta), old)
        print(f"  earlier training moved to {old}")
    if lemon.is_local():
        print("== unloading Lemonade's models (they reload when next used)")
        try:
            lemon._post("unload", b"{}", "application/json")
        except Exception as e:
            print(f"  couldn't unload: {e}")
    print(f"== training {name} for {loras.BASES[meta['base']]['label']} on {len(ims)} pictures: {a.steps} steps "
          f"(about {a.steps * SECS_PER_STEP[meta['base']] / 3600:.1f} h on Strix Halo)", flush=True)
    progress.report(0.0, "loading the model")
    env = dict(os.environ, HF_HOME=os.path.join(TRAIN, "hf"))
    env.pop("MAKE3D_PROGRESS", None)
    # leave the desktop some of the GPU: the compositor shares it with training, and a GPU
    # saturated for minutes made amdgpu reset its rings (screen corruption until reboot).
    # HSA_CU_MASK keeps training off the last few compute units (about 3% slower with 8
    # reserved); the memory cap leaves room for the desktop's buffers in the shared pool
    if a.reserve_cus > 0:
        env.setdefault("HSA_CU_MASK", f"0:0-{TOTAL_CUS - a.reserve_cus - 1}")
    print(f"  GPU: compute units {env.get('HSA_CU_MASK', 'all')}, memory cap {a.gpu_mem:.0%}")
    launch = ("import runpy, sys, torch; torch.cuda.set_per_process_memory_fraction(%r); "
              "sys.argv = ['run.py', %r]; runpy.run_path('run.py', run_name='__main__')" % (a.gpu_mem, cfg))
    cmd = [py, "-u", "-c", launch]
    # Training runs in a systemd scope of its own: under the portal (MemoryMax 20G) it would hit
    # the service's cap (Flux and Z-Image peak at 23-24 GB), and with a ceiling of its own a
    # training that runs out of memory is the only thing killed. A system-wide out-of-memory has
    # taken Lemonade down with it before. It stays in our process group, so cancelling still works.
    if shutil.which("systemd-run") and os.environ.get("XDG_RUNTIME_DIR"):
        total_gb = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2 ** 30
        cmd = ["systemd-run", "--user", "--scope", "--quiet", "--collect",
               f"--unit=charlora-{meta['name']}-{os.getpid()}",
               f"--property=MemoryMax={max(8, int(total_gb) - a.keep_ram)}G", "--"] + cmd
    p = subprocess.Popen(cmd, cwd=tk, env=env, stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT, text=True, bufsize=1)
    last = -1
    log = open(os.path.join(TRAIN, f"train-{meta['name']}.log"), "w")
    buf = ""
    for ch in iter(lambda: p.stdout.read(1), ""):
        log.write(ch)
        if ch in "\r\n":
            log.flush()
            m = re.search(r"(\d+)/(\d+) \[([^\]<]+)<([^,\]]+)", buf)
            if m and name in buf:
                step, total = int(m.group(1)), int(m.group(2))
                progress.report(0.03 + 0.95 * step / total, f"step {step} of {total}")
                if step // 50 != last:
                    last = step // 50
                    print(f"  step {step}/{total}  ({m.group(3)} so far, ~{m.group(4)} left)", flush=True)
            elif "Generating Samples" in buf:
                progress.report(0, "drawing test pictures")
            elif re.search(r"Traceback|Error|Killed", buf):
                print("  " + buf.strip()[:300], flush=True)
            buf = ""
        else:
            buf += ch
    if p.wait() != 0:
        sys.exit(f"training failed; see {log.name}")
    print(f"  done: {os.path.join(loras.output_dir(meta), name + '.safetensors')}")
    if not a.no_install:
        cmd_install(a, meta)


def cmd_install(a, meta):
    try:   # POLICY (loras.py)
        loras.check_base(meta["kind"], meta["base"])
    except ValueError as e:
        sys.exit(str(e))
    name = loras.output_name(meta)
    src = os.path.join(loras.output_dir(meta), f"{name}.safetensors")
    if a.checkpoint:
        src = os.path.join(loras.output_dir(meta), f"{name}_{a.checkpoint:09d}.safetensors")
    if not os.path.exists(src):
        sys.exit(f"no trained LoRA at {src}")
    dest = loras.BASES[meta["base"]]["dir"]   # the base's own folder: where it's found decides where it's used
    os.makedirs(dest, exist_ok=True)
    shutil.copy(src, os.path.join(dest, f"{meta['name']}.safetensors"))
    loras.write_installed(meta, a.weight)
    meta["installed"] = {"checkpoint": a.checkpoint or "final", "weight": a.weight}
    loras.save(meta)
    # the test pictures ai-toolkit drew along the way, to see what it learned
    sd = os.path.join(loras.output_dir(meta), "samples")
    if os.path.isdir(sd):
        dst = os.path.join(loras.project_dir(meta["name"]), "samples")
        shutil.rmtree(dst, ignore_errors=True)
        shutil.copytree(sd, dst)
    print(f"installed {meta['name']}.safetensors for {loras.BASES[meta['base']]['label']} "
          f"(strength {a.weight:g}, trigger {meta['trigger']}).")
    src = meta.get("source") or {}
    if src.get("story") and meta["base"] == "flux":
        d, sb = story(src["story"])
        p = os.path.join(d, "storyboard.json")
        for m in sb["cast"]:
            if m["name"] == src["character"]:
                m.update(lora=meta["name"], trigger=meta["trigger"], lora_weight=a.weight)
        json.dump(sb, open(p + ".tmp", "w"), indent=1)
        os.replace(p + ".tmp", p)
        shots = [str(i) for i, k in enumerate(sb["keyframes"]) if src["character"] in (k.get("who") or [])]
        print(f"{src['character']}'s shots in {src['story']} are now drawn with it. Redraw them: "
              f"storyboard frames {src['story']} --only {','.join(shots)}")
    else:
        print(f"Use it: makeimage \"{meta['name']} ...\" --lora {meta['name']}"
              + (f" --model {meta['base']}" if meta["base"] != "flux" else ""))


def cmd_new(a, meta):
    print(f"made {meta['name']}: a {meta['kind']} LoRA, trigger {meta['trigger']}. "
          f"Next: charlora add {meta['name']} PICTURES...")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["new", "add", "caption", "dataset", "train", "install", "all"])
    ap.add_argument("target", help="a LoRA name, or a storyboard name followed by a cast name")
    ap.add_argument("rest", nargs="*", help="the cast name (storyboard), or pictures (add)")
    ap.add_argument("--kind", choices=loras.KINDS, default="character", help="new: what the LoRA learns")
    ap.add_argument("--base", choices=list(loras.BASES),
                    help="new: the image model it's for (default flux; characters: flux only)")
    ap.add_argument("--subject", default="", help='new: what it is, e.g. "a woman", "a sword" (not for styles)')
    ap.add_argument("--trigger", default="", help="new: the word that calls it up (default: from the name)")
    ap.add_argument("--clothes-vary", action="store_true",
                    help="new, characters: their clothes change between pictures, so captions describe them")
    ap.add_argument("--notes", default="", help="new: guidance for the captions, e.g. 'she always wears a red scarf'")
    ap.add_argument("--only", help="caption: these pictures (comma-separated)")
    ap.add_argument("--redo", action="store_true", help="caption: rewrite existing captions too")
    ap.add_argument("--json", action="store_true", help="caption: print the results as JSON")
    ap.add_argument("--steps", type=int, default=STEPS, help=f"training steps (default {STEPS})")
    ap.add_argument("--resume", action="store_true", help="train: carry on from the last save")
    ap.add_argument("--no-install", action="store_true", help="train: don't install when done")
    ap.add_argument("--weight", type=float, default=1.1,
                    help="strength when drawing (default 1.1; the LoRA is trained on the base model and the "
                         "distilled one draws, so 1.0 is a little weak; 1.4 looks airbrushed)")
    ap.add_argument("--reserve-cus", type=int, default=8,
                    help="train: GPU compute units kept free for the desktop, of 40 (default 8; 0 = none)")
    ap.add_argument("--keep-ram", type=int, default=4,
                    help="train: GB of system RAM kept for everything else; training is stopped, not the rest, "
                         "if it needs more (default 4)")
    ap.add_argument("--gpu-mem", type=float, default=0.8,
                    help="train: share of GPU memory training may use (default 0.8)")
    ap.add_argument("--checkpoint", type=int, help="install: an earlier save, e.g. 1000")
    a = ap.parse_args()
    a.pictures = []
    loras.migrate_legacy()
    if a.step == "new":
        try:
            meta = loras.create(a.target, a.kind, a.subject, a.trigger, not a.clothes_vary, a.notes,
                                base=a.base or "flux")
        except ValueError as e:
            sys.exit(str(e))
    elif a.step == "add":
        meta, a.pictures = loras.load(a.target), a.rest
    elif len(a.rest) == 1 and a.step in ("dataset", "train", "install", "all"):   # STORY CHARACTER
        meta = project_for_story(a.target, a.rest[0])
    else:
        meta = loras.load(a.target)
    if not meta:
        sys.exit(f"no LoRA project {a.target} (make one with: charlora new {a.target} --kind ...)")
    steps = {"all": ["dataset", "train"]}.get(a.step, [a.step])
    for step in steps:
        {"new": cmd_new, "add": cmd_add, "caption": cmd_caption, "dataset": cmd_dataset,
         "train": cmd_train, "install": cmd_install}[step](a, meta)


if __name__ == "__main__":
    try:
        main()
    except RuntimeError as e:
        sys.exit(f"\nerror: {e}")
