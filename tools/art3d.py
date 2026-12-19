#!/usr/bin/env python3
"""Your own character art (any pose, any angle) -> A/T-pose concept -> 3D -> rigged files.

  1. The vision chat model describes the character and picks the closest body template.
  2. Flux redraws the character onto the pose template (several candidates).
  3. Each candidate is scored with pose detection against the template, and the hands
     are checked; the best one wins. A contact sheet shows them all.
  4. The winner goes through the normal make3d chain (TRELLIS, game-ready, rig).

Examples:
  art3d my-hero.png
  art3d my-hero.png --pose t --name hero
  art3d my-hero.png --stop                      # only make and score the candidates
  art3d my-hero.png --hint "she carries no weapon, the cloak is dark green"
  art3d me.png --face                           # match the face closely (people who agreed to it)
  art3d my-hero.png --style art                 # keep your art's own style (anime art stays anime)
  art3d photo.jpg --style realistic             # or any make3d style, or describe one
  make3d --image ~/3d/out/hero/pose-option-3.png --name hero   # use a different candidate

Output: ~/3d/out/<name>/  (art copy, pose-option-N.png, pose-options.png, then make3d files)
"""
import argparse, json, os, re, shutil, subprocess, sys, time

TOOLS = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, TOOLS)
import lemon  # noqa: E402
import progress  # noqa: E402
import styles  # noqa: E402
from make3d import HAND_MODES, HOME3D, hands_text, draw, log, style_lora  # noqa: E402

VENV_PY = os.path.join(HOME3D, "venv", "bin", "python")
BUILDS = ("male", "female", "stocky")

ASK = ("This is concept art of a game character. Reply with JSON only, no other text:\n"
       '{"description": "...", "build": "male|female|stocky", "humanoid": true}\n'
       "description: one dense paragraph a 3D artist could model from: species, age, body shape, "
       "face, hair, every piece of clothing and armour with its colours and materials, from head "
       "to feet. Describe only the character, not the pose, action, background or art style. "
       "Leave out anything held in the hands (weapons, tools, shields).\n"
       "build: male = average or slim masculine body, female = feminine body, stocky = short, "
       "wide, heavy or chubby body (dwarves, goblins, ogres).\n"
       "humanoid: false if it is not a two-armed, two-legged figure.")

ART_STYLE = ("Keep the art style of the second image: draw the character the way that artwork "
             "draws it, with its proportions, shapes, colours and rendering, as a clean full-body "
             "character sheet.")


def redraw_prompt(desc, style=None, extra="", hands=None):
    """Flux prompt: the mannequin (image 1) redrawn as the character (image 2), in a style.
    style "art" keeps the look of the art itself; otherwise a styles.py name or description."""
    if (style or "").strip().lower() == "art":
        look, same_body = ART_STYLE, False
    else:
        look, same_body = styles.resolve(style)
    keep = ("pose, body proportions, camera angle and framing" if same_body else
            "pose, camera angle and framing (the body's proportions may follow the art style)")
    return ("The first image is a mannequin in the target pose. The second image is concept art of "
            "a character. Redraw the mannequin from the first image as the character from the "
            f"second image: {desc} Copy the character's design, outfit, colours and materials from "
            f"the second image, but keep exactly the mannequin's {keep} from the first image: "
            "front view facing the viewer, full body from head to feet, arms held away from the "
            "body exactly as the mannequin. Nothing in the hands. "
            + hands_text(hands) + styles.LIGHTING + " " + look + extra)

FACE_ASK = ("Describe this person's face for a portrait artist who must make it recognisably "
            "the same person, in one dense paragraph: face shape, jaw and chin, cheekbones, eye "
            "shape and colour, eyebrows, nose shape and size, mouth and lips, skin tone, apparent "
            "age and wrinkles, facial hair, hairline and hairstyle, glasses or other features. "
            "Reply with the description only.")

FACE_PROMPT = ("The third image is a close-up of the character's face. The face is the most "
               "important part: it must be this exact person, recognisably the same at a glance, "
               "with the same face shape, eyes, nose, mouth, skin tone, age, hair and glasses. Do "
               "not make it a generic, younger or idealised face. Face details: {face} ")

LIKENESS = ("Image 1 is the face of a character from concept art. Image 2 is a face from a "
            "redrawing of that character. How closely does face 2 match face 1 in identity "
            "(face shape, eyes, nose, mouth, skin tone, age, hair, glasses)? Ignore lighting, "
            "angle, image quality and art style. Reply with JSON only: "
            '{"likeness": 0-10, "note": "a few words on the biggest difference"}')

KEY = ["l_shoulder", "r_shoulder", "l_elbow", "r_elbow", "l_wrist", "r_wrist",
       "l_hip", "r_hip", "l_knee", "r_knee", "l_ankle", "r_ankle"]


def joints(img, out_json):
    r = subprocess.run([VENV_PY, "-I", os.path.join(TOOLS, "detect_joints.py"), img, out_json],
                       capture_output=True, text=True)
    return json.load(open(out_json)) if r.returncode == 0 else None


def normalised(j):
    """Key landmarks relative to the hip centre, scaled by shoulder-to-ankle height."""
    b = j["body"]
    W, H = j["size"]
    pt = lambda n: (b[n][0] * W, b[n][1] * H)
    mid = lambda a, c: ((pt(a)[0] + pt(c)[0]) / 2, (pt(a)[1] + pt(c)[1]) / 2)
    hip, sh, an = mid("l_hip", "r_hip"), mid("l_shoulder", "r_shoulder"), mid("l_ankle", "r_ankle")
    scale = max(1.0, ((an[0] - sh[0]) ** 2 + (an[1] - sh[1]) ** 2) ** 0.5)
    return {n: ((pt(n)[0] - hip[0]) / scale, (pt(n)[1] - hip[1]) / scale) for n in KEY}, \
        min(b[n][2] for n in KEY)


def score(cand, ref):
    """Lower is better: pose distance to the template, plus penalties."""
    if not cand:
        return 9.0, "no body found"
    c, vis = normalised(cand)
    r, _ = normalised(ref)
    dist = sum(((c[n][0] - r[n][0]) ** 2 + (c[n][1] - r[n][1]) ** 2) ** 0.5 for n in KEY) / len(KEY)
    s, notes = dist, [f"pose {dist:.3f}"]
    if vis < 0.5:
        s += 0.3
        notes.append(f"low visibility {vis:.2f}")
    hands = len(cand.get("hands", {}))
    s -= 0.02 * hands
    notes.append(f"hands seen {hands}/2")
    return s, ", ".join(notes)


def face_crop(img, j, out):
    """Square crop around the face from pose landmarks, enlarged to 512 px. False if no face."""
    if not j:
        return False
    b, (W, H) = j["body"], j["size"]
    pts = [(b[n][0] * W, b[n][1] * H) for n in ("nose", "l_eye", "r_eye", "l_ear", "r_ear", "mouth_l", "mouth_r")
           if n in b and b[n][2] > 0.3]
    if len(pts) < 4:
        return False
    xs, ys = [p[0] for p in pts], [p[1] for p in pts]
    cx, cy = (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2
    half = max(max(xs) - min(xs), max(ys) - min(ys), 8) * 1.3   # ears to ears, plus hair and chin
    cy -= half * 0.15
    box = [int(cx - half), int(cy - half), int(cx + half), int(cy + half)]
    r = subprocess.run([VENV_PY, "-I", "-c", """
import sys
from PIL import Image
im = Image.open(sys.argv[1]).convert('RGB')
im.crop(tuple(int(v) for v in sys.argv[3:7])).resize((512, 512), Image.LANCZOS).save(sys.argv[2])
""", img, out, *map(str, box)], capture_output=True, text=True)
    return r.returncode == 0


def likeness(art_face, cand_face):
    """0-10 from the vision model, or None if it can't tell."""
    try:
        txt = lemon.describe_image([art_face, cand_face], LIKENESS, max_tokens=200)
        d = json.loads(txt[txt.index("{"):txt.rindex("}") + 1])
        return max(0.0, min(10.0, float(d.get("likeness")))), str(d.get("note", ""))[:80]
    except Exception as e:
        return None, f"likeness check failed: {str(e)[:80]}"


def contact_sheet(paths, labels, out):
    sheet = [VENV_PY, "-I", "-c", """
import sys
from PIL import Image, ImageDraw
out, items = sys.argv[1], sys.argv[2:]
ims = [Image.open(p).convert('RGB') for p in items[0::2]]
ims = [i.resize((int(i.width * 700 / i.height), 700)) for i in ims]
s = Image.new('RGB', (sum(i.width for i in ims), 760), 'white')
d = ImageDraw.Draw(s)
x = 0
for im, lab in zip(ims, items[1::2]):
    s.paste(im, (x, 60))
    d.text((x + 10, 10), lab, fill='black', font_size=22)
    x += im.width
s.save(out)
""", out]
    for p, l in zip(paths, labels):
        sheet += [p, l]
    subprocess.run(sheet, check=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("art", help="your character art (png/jpg/webp)")
    ap.add_argument("--name", help="output name (default: from the file name)")
    ap.add_argument("--pose", choices=["a", "t"], default="a", help="A-pose (default) or T-pose")
    ap.add_argument("--template", help="force a template (name in ~/3d/templates or a path) "
                                       "instead of letting the vision model pick the build")
    ap.add_argument("--hint", default="", help="extra description to add (fixes what the vision model gets wrong)")
    ap.add_argument("--options", type=int, default=3, help="candidates to make (default 3)")
    ap.add_argument("--stop", action="store_true", help="stop after making and scoring the candidates")
    ap.add_argument("--face", action="store_true",
                    help="match the face closely: adds a face close-up and a detailed face description "
                         "to the redraw, and ranks candidates by likeness too (about 1 min slower)")
    ap.add_argument("--hands", choices=list(HAND_MODES), default="separate",
                    help="separate: fingers apart for finger bones (default); natural: relaxed hands")
    ap.add_argument("--style", help="look of the redraw: art (keep your art's style), " + ", ".join(styles.STYLES)
                    + " (default game), or describe one")
    ap.add_argument("--lora", help="a style LoRA from models/flux2/loras (see charlora)")
    ap.add_argument("--lora-weight", type=float)
    ap.add_argument("--seed", type=int, default=42)
    a, passthrough = ap.parse_known_args()   # --resolution, --height, --tris, --tex, --no-rig go to make3d

    if not os.path.exists(a.art):
        sys.exit(f"not found: {a.art}")
    try:
        lora_list, lora_text = style_lora(a.lora, a.lora_weight)
    except ValueError as e:
        sys.exit(str(e))
    name = a.name or re.sub(r"[^a-z0-9]+", "-", os.path.splitext(os.path.basename(a.art))[0].lower()).strip("-")
    out = os.path.join(HOME3D, "out", name)
    os.makedirs(out, exist_ok=True)
    art = os.path.join(out, "art" + os.path.splitext(a.art)[1].lower())
    if os.path.abspath(a.art) != os.path.abspath(art):
        shutil.copy(a.art, art)
    t0 = time.time()

    # 1. Describe
    log("describe: reading your art with the vision model")
    desc, build = a.hint, "male"
    try:
        txt = lemon.describe_image(art, ASK)
        info = json.loads(txt[txt.index("{"):txt.rindex("}") + 1])
        desc = (info.get("description", "").strip() + " " + a.hint).strip()
        build = info.get("build") if info.get("build") in BUILDS else "male"
        if info.get("humanoid") is False:
            print("  warning: this doesn't look like a two-armed, two-legged figure; "
                  "the pose templates and rig assume one")
    except Exception as e:
        print(f"  (vision model unavailable: {str(e)[:200]}; using only the art and --hint)")
    if not desc.endswith("."):
        desc += "."
    print(f"  {desc}")
    open(os.path.join(out, "description.txt"), "w").write(desc + "\n")

    # 1b. Face (optional)
    art_face, face_text = None, ""
    if a.face:
        log("face: close-up and description")
        art_face = os.path.join(out, "face-ref.png")
        if face_crop(art, joints(art, os.path.join(out, "art-joints.json")), art_face):
            print(f"  {art_face}")
        else:
            art_face = None
            print("  no face found in the art (too small, hidden or turned away); "
                  "using the description only")
        try:
            face_text = lemon.describe_image(art_face or art, FACE_ASK).strip()
            print(f"  {face_text}")
        except Exception as e:
            print(f"  (vision model unavailable: {str(e)[:200]})")

    # 2. Template
    if a.template:
        tpl = a.template if os.path.exists(a.template) else os.path.join(HOME3D, "templates", f"{a.template}.png")
    else:
        tpl = os.path.join(HOME3D, "templates", f"{a.pose}-pose-{build}.png")
        if not os.path.exists(tpl):   # no t-pose-stocky yet
            print(f"  no {os.path.basename(tpl)}; using {a.pose}-pose-male")
            tpl = os.path.join(HOME3D, "templates", f"{a.pose}-pose-male.png")
    if not os.path.exists(tpl):
        sys.exit(f"template not found: {tpl}")
    print(f"  template: {os.path.basename(tpl)}")
    ref = joints(tpl, os.path.join(out, "template-joints.json"))
    if not ref:
        sys.exit("pose detection failed on the template")

    # 3. Candidates
    size = "1024x1024" if "t-pose" in os.path.basename(tpl) else "640x1024"
    log(f"pose: redrawing your character onto the template ({a.options} candidates, ~1 min each)")
    results = []
    pre = 1.0 if a.stop else 0.3   # the candidates' share; make3d does the rest
    for i in range(a.options):
        progress.report(pre * (0.1 + 0.9 * i / a.options), f"pose candidate {i + 1} of {a.options}")
        path = os.path.join(out, f"pose-option-{i + 1}.png")
        prompt, images = redraw_prompt(desc, a.style, lora_text, a.hands), [tpl, art]
        if a.face:
            prompt = prompt.replace("Nothing in the hands. ",
                                    "Nothing in the hands. " + FACE_PROMPT.format(face=face_text or "see the images."))
            if art_face:
                images.append(art_face)
        open(path, "wb").write(draw(prompt, images, size, a.seed + i, lora_list))
        cj = joints(path, os.path.join(out, f"pose-option-{i + 1}.json"))
        s, note = score(cj, ref)
        if art_face:   # likeness counts too: a perfect pose with the wrong face loses
            cf = os.path.join(out, f"pose-option-{i + 1}-face.png")
            like, why = likeness(art_face, cf) if face_crop(path, cj, cf) else (None, "no face found")
            if like is not None:
                s += 0.02 * (10 - like)
                note += f", likeness {like:.0f}/10" + (f" ({why})" if why else "")
            else:
                note += f", {why}"
        results.append((s, i + 1, path, note))
        print(f"  option {i + 1}: score {s:.3f} ({note})")
    for f in os.listdir(out):
        if re.fullmatch(r"(pose-option-\d+|template-joints|art-joints)\.json", f):
            os.remove(os.path.join(out, f))
    best = min(results)
    contact_sheet([art] + [r[2] for r in results],
                  ["your art"] + [f"option {r[1]}  score {r[0]:.2f}" + ("  BEST" if r is best else "")
                                  for r in results],
                  os.path.join(out, "pose-options.png"))
    print(f"  best: option {best[1]}   sheet: {out}/pose-options.png")
    if best[0] > 0.5:
        print("  warning: no candidate matched the pose well; check the sheet before using it")

    if a.stop:
        print(f"\nTo continue with a candidate:\n  make3d --image {out}/pose-option-N.png --name {name}")
        return

    # 4. The rest of the chain
    log(f"handing option {best[1]} to make3d ({(time.time() - t0) / 60:.1f} min so far)")
    sys.stdout.flush()
    with progress.part(pre, 1.0):
        r = subprocess.run([sys.executable, "-I", os.path.join(TOOLS, "make3d.py"),
                            "--image", best[2], "--name", name, "--seed", str(a.seed), *passthrough],
                           env=progress.child_env())
    if r.returncode == 0:
        print(f"  other candidates: {out}/pose-options.png  (rerun with make3d --image ... --name {name})")
    sys.exit(r.returncode)


if __name__ == "__main__":
    try:
        main()
    except RuntimeError as e:
        sys.exit(f"\nerror: {e}")
