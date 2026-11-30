"""Train a character LoRA for a storyboard's cast member, so Flux draws the same person in
every first frame.

  charlora dataset STORY CHARACTER     # ~24 training photos + captions (~25 min)
  charlora train STORY CHARACTER       # LoRA on FLUX.2 Klein base 4B (~3 h on Strix Halo)
  charlora install STORY CHARACTER     # copy it to models/flux2/loras, switch it on in the storyboard
  charlora all STORY CHARACTER         # the three in a row

dataset: Flux edits from the character sheet (refs/<name>.png) and the best film frame of
them, in varied framings, angles, lighting and expressions; each is checked by the vision
model against the film frame and redrawn up to 3 times. Captions are "<trigger>, <a man|a
woman|a person>. <what varies>", leaving out what should stick to the trigger (face, hair,
clothes).

train: ai-toolkit in its own Python 3.12 environment with ROCm PyTorch (see README,
"Character LoRAs"; LORA_TRAIN, default ~/apps/lora-train). Lemonade's models are unloaded
first: training needs ~22 GB of GPU memory and most of the system RAM.

install: the storyboard's cast entry gets "lora", "trigger" and "lora_weight" (1.1); shots
with that person are then drawn by sd-cli with the LoRA (fluxcli.py) instead of Lemonade.
"""
import argparse, json, os, re, shutil, subprocess, sys

TOOLS = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, TOOLS)
import fluxcli  # noqa: E402
import lemon  # noqa: E402

ROOT = os.path.dirname(TOOLS)
TOTAL_CUS = 40   # Strix Halo (Radeon 8060S)
TRAIN = os.path.expanduser(os.environ.get("LORA_TRAIN", "~/apps/lora-train"))
STEPS = 1250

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
      save: {{dtype: float16, save_every: 250, max_step_saves_to_keep: 6, push_to_hub: false}}
      datasets:
        - folder_path: "{data}"
          caption_ext: "txt"
          caption_dropout_rate: 0.05
          cache_latents_to_disk: true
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
        arch: "flux2_klein_4b"
        name_or_path: "black-forest-labs/FLUX.2-klein-base-4B"
        quantize: false
        quantize_te: false
      sample:
        sampler: "flowmatch"
        sample_every: 250
        skip_first_sample: true
        width: 512
        height: 704
        guidance_scale: 4
        sample_steps: 20
        seed: 42
        walk_seed: false
        prompts:
          - "{trigger}, {noun}. Medium shot, standing in a busy train station, evening light."
"""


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


def trigger_for(who):
    """A rare token for the person: 'devman1' -> 'dvmn1'."""
    t = re.sub(r"[aeiou_\-\s]", "", who.lower()) or who.lower()
    return t if len(t) >= 4 else t + "x7"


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


def cmd_dataset(a, d, sb, c):
    sheet = os.path.join(d, "refs", f"{c['name']}.png")
    film = best_frame(d, sb, c["name"])
    refs = [p for p in (sheet, film) if p and os.path.exists(p)]
    if not refs:
        sys.exit(f"no character sheet (refs/{c['name']}.png) or frame of {c['name']} alone")
    check_ref = film or sheet
    out = os.path.join(TRAIN, "data", c["name"])
    os.makedirs(out, exist_ok=True)
    trig, noun = trigger_for(c["name"]), noun_for(c)
    look = re.sub(r"\s+", " ", c.get("look", ""))[:500]
    print(f"== dataset for {c['name']} (trigger {trig}) from {', '.join(os.path.basename(r) for r in refs)} -> {out}")
    for i, (size, what) in enumerate(VARIATIONS):
        png = os.path.join(out, f"{i:02d}.png")
        if os.path.exists(png):
            continue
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
                open(os.path.join(out, f"{i:02d}.txt"), "w").write(f"{trig}, {noun}. {what}.")
                break
            os.remove(tmp)
    n = len([f for f in os.listdir(out) if f.endswith(".png") and not f.endswith(".try.png")])
    print(f"  {n} images. Look through them and delete any that aren't clearly {c['name']} before training.")


def cmd_train(a, d, sb, c):
    py = os.path.join(TRAIN, "venv", "bin", "python")
    tk = os.path.join(TRAIN, "ai-toolkit")
    if not (os.path.exists(py) and os.path.isdir(tk)):
        sys.exit(f"the training environment isn't set up in {TRAIN}: see README, 'Character LoRAs'")
    data = os.path.join(TRAIN, "data", c["name"])
    if not os.path.isdir(data) or len([f for f in os.listdir(data) if f.endswith(".txt")]) < 10:
        sys.exit(f"too few training images in {data}: run charlora dataset first")
    name = f"{c['name']}_klein4b"
    cfg = os.path.join(TRAIN, "configs", f"{c['name']}.yaml")
    os.makedirs(os.path.dirname(cfg), exist_ok=True)
    open(cfg, "w").write(CONFIG.format(name=name, out=os.path.join(TRAIN, "output"), trigger=trigger_for(c["name"]),
                                       data=data, steps=a.steps, noun=noun_for(c)))
    if lemon.is_local():
        print("== unloading Lemonade's models (they reload when next used)")
        try:
            lemon._post("unload", b"{}", "application/json")
        except Exception as e:
            print(f"  couldn't unload: {e}")
    print(f"== training {name}: {a.steps} steps (about 9 s a step on Strix Halo)")
    env = dict(os.environ, HF_HOME=os.path.join(TRAIN, "hf"))
    # leave the desktop some of the GPU: the compositor shares it with training, and a GPU
    # saturated for minutes made amdgpu reset its rings (screen corruption until reboot).
    # HSA_CU_MASK keeps training off the last few compute units (about 3% slower with 8
    # reserved); the memory cap leaves room for the desktop's buffers in the shared pool
    if a.reserve_cus > 0:
        env.setdefault("HSA_CU_MASK", f"0:0-{TOTAL_CUS - a.reserve_cus - 1}")
    print(f"  GPU: compute units {env.get('HSA_CU_MASK', 'all')}, memory cap {a.gpu_mem:.0%}")
    launch = ("import runpy, sys, torch; torch.cuda.set_per_process_memory_fraction(%r); "
              "sys.argv = ['run.py', %r]; runpy.run_path('run.py', run_name='__main__')" % (a.gpu_mem, cfg))
    p = subprocess.Popen([py, "-u", "-c", launch], cwd=tk, env=env, stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT, text=True, bufsize=1)
    last = -1
    log = open(os.path.join(TRAIN, f"train-{c['name']}.log"), "w")
    buf = ""
    for ch in iter(lambda: p.stdout.read(1), ""):
        log.write(ch)
        if ch in "\r\n":
            m = re.search(r"(\d+)/(\d+) \[([^\]<]+)<([^,\]]+)", buf)
            if m and int(m.group(1)) // 50 != last:
                last = int(m.group(1)) // 50
                print(f"  step {m.group(1)}/{m.group(2)}  ({m.group(3)} so far, ~{m.group(4)} left)", flush=True)
            elif re.search(r"Traceback|Error|Killed", buf):
                print("  " + buf.strip()[:300], flush=True)
            buf = ""
        else:
            buf += ch
    if p.wait() != 0:
        sys.exit(f"training failed; see {log.name}")
    print(f"  done: {os.path.join(TRAIN, 'output', name, name + '.safetensors')}")


def cmd_install(a, d, sb, c):
    name = f"{c['name']}_klein4b"
    src = os.path.join(TRAIN, "output", name, f"{name}.safetensors")
    if a.checkpoint:
        src = os.path.join(TRAIN, "output", name, f"{name}_{a.checkpoint:09d}.safetensors")
    if not os.path.exists(src):
        sys.exit(f"no trained LoRA at {src}")
    os.makedirs(fluxcli.LORA_DIR, exist_ok=True)
    shutil.copy(src, os.path.join(fluxcli.LORA_DIR, f"{c['name']}.safetensors"))
    p = os.path.join(d, "storyboard.json")
    sb = json.load(open(p))
    for m in sb["cast"]:
        if m["name"] == c["name"]:
            m.update(lora=c["name"], trigger=trigger_for(c["name"]), lora_weight=a.weight)
    json.dump(sb, open(p + ".tmp", "w"), indent=1)
    os.replace(p + ".tmp", p)
    print(f"installed {c['name']}.safetensors; {c['name']}'s shots in {a.story} are drawn with it at {a.weight:g}.\n"
          f"Redraw them: storyboard frames {a.story} --only "
          + ",".join(str(i) for i, k in enumerate(sb["keyframes"]) if c["name"] in (k.get("who") or [])))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["dataset", "train", "install", "all"])
    ap.add_argument("story")
    ap.add_argument("character", help="cast name, e.g. devman1")
    ap.add_argument("--steps", type=int, default=STEPS, help=f"training steps (default {STEPS})")
    ap.add_argument("--weight", type=float, default=1.1,
                    help="strength when drawing (default 1.1; the LoRA is trained on the base model and the "
                         "distilled one draws, so 1.0 is a little weak; 1.4 looks airbrushed)")
    ap.add_argument("--reserve-cus", type=int, default=8,
                    help="train: GPU compute units kept free for the desktop, of 40 (default 8; 0 = none)")
    ap.add_argument("--gpu-mem", type=float, default=0.8,
                    help="train: share of GPU memory training may use (default 0.8)")
    ap.add_argument("--checkpoint", type=int, help="install: an earlier save, e.g. 1000")
    a = ap.parse_args()
    d, sb = story(a.story)
    c = member(sb, a.character)
    for step in (["dataset", "train", "install"] if a.step == "all" else [a.step]):
        {"dataset": cmd_dataset, "train": cmd_train, "install": cmd_install}[step](a, d, sb, c)


if __name__ == "__main__":
    try:
        main()
    except RuntimeError as e:
        sys.exit(f"\nerror: {e}")
