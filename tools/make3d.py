#!/usr/bin/env python3
"""Description -> concept image -> 3D model -> game-ready (and rigged) files.

Characters (default): the concept is drawn over a pose template, so it comes
out in an A- or T-pose with spread fingers, then it is auto-rigged.
Props (--prop): plain concept image, no template, no rig.

Examples:
  make3d "a knight in silver plate armour with a blue tabard"
  make3d "a stocky green goblin in ragged leather" --template a-pose-stocky
  make3d "a wooden treasure chest with iron bands" --prop
  make3d "an old fisherman" --preset npc        # 12k tris, 1024 textures
  make3d "a stone watchtower" --preset structure-complex
  make3d "a knight" --options 4          # just make 4 concepts to choose from
  make3d "a swordswoman in a red coat" --style anime     # also realistic, cartoon, painted
  make3d "a ranger" --style "gritty dark fantasy oil painting"   # or describe a look
  make3d "a ranger" --lora inkwash       # a style LoRA trained with charlora
  make3d --image my-concept.png --name hero   # start from your own image
  make3d --raw ~/3d/out/hero/raw.glb --name hero   # redo only the Blender steps
  make3d "a woman in her 30s with short red hair" --body human   # a template human (below)

Output: ~/3d/out/<name>/  (concept.png, raw.glb, <name>.glb/.fbx/.blend, preview.png)
Characters get the concept's face painted on after rigging (facepaint.py; --no-facepaint skips it).

--body human: instead of TRELLIS guessing the whole shape, a MakeHuman template body is shaped to
the concept (human_spec.py reads it, human_build.py builds it): real anatomy, a mesh made to
bend, separate eyes, teeth, tongue, hair and clothes, the ARKit face shapes and visemes, and the
concept's face fitted and painted on. People only; clothes and hair come from a small library
for now. Output as usual, plus human-spec.json (edit it and rerun with --rebuild) and face.png.
"""
import argparse, os, re, shutil, subprocess, sys, time

TOOLS = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, TOOLS)
import lemon  # noqa: E402
import loras  # noqa: E402
import styles  # noqa: E402
import progress  # noqa: E402
from presets import PRESETS, DEFAULTS  # noqa: E402

HOME3D = os.path.dirname(TOOLS)   # the repo root
BLENDER = os.environ.get("BLENDER") or os.path.expanduser("~/apps/blender/blender")

# The rigger finds each finger from the gaps between them in the mesh, so the fingers must not
# touch; but asking for a "starfish" spread made Flux draw oversized, splayed, stretched hands.
HANDS = ("Hands: both hands open and relaxed, palms turned as in the reference, with natural "
         "anatomy: normal hand size and finger length in proportion to the body, never oversized or "
         "stretched. The fingers are straight and slightly apart, with a small visible gap of "
         "background between neighbouring fingers and between the thumb and the index finger, "
         "not splayed wide. Hands are empty, not holding anything, not clenched, not curled. If "
         "wearing gloves or gauntlets, they have five separate fingers, never mittens. ")
# --hands natural: for stills, renders and prints, where finger bones don't matter. Fingers may
# touch, so the rigger may give a hand no finger bones (it still bends at the wrist).
HANDS_NATURAL = ("Hands: relaxed and natural, as a person standing at ease holds them, fingers "
                 "gently together and slightly curved, natural size in proportion to the body. "
                 "Hands are empty. ")
HAND_MODES = {"separate": HANDS, "natural": HANDS_NATURAL}


def hands_text(mode=None):
    return HAND_MODES[mode or "separate"]


def character_prompt(desc, style=None, extra="", hands=None):
    """Flux prompt that redraws the pose template as the character, in a style (see styles.py)."""
    look, same_body = styles.resolve(style)
    keep = ("pose, body proportions, camera angle and framing" if same_body else
            "pose, camera angle and framing (the body's proportions may follow the art style)")
    return (f"Redraw the mannequin in the reference image as {desc}. Keep exactly the same {keep}: "
            "front view, full body from head to feet, arms held away from the body exactly as in the "
            "reference. " + hands_text(hands) + styles.LIGHTING + " " + look + extra)


def prop_prompt(desc, style=None, extra=""):
    look, _ = styles.resolve(style)
    return (f"{desc}, a single object shown whole and centered, three-quarter view from slightly "
            "above. " + styles.LIGHTING + " " + look + extra)


def style_lora(name, weight=None):
    """(sd-cli LoRA list, prompt addition) for a style LoRA, or ([], "") for none."""
    if not name:
        return [], ""
    info = loras.installed(name)
    loras.check_use(info, "flux")   # raises ValueError
    if info["kind"] != "style":
        raise ValueError(f"{name} is a {info['kind']} LoRA; make3d takes style LoRAs only")
    w = weight if weight is not None else info["weight"]
    return [(name, w)], f" In {info['trigger']} style."


def draw(prompt, images, size, seed, lora_list):
    """One concept PNG: Lemonade's Flux, or sd-cli when a LoRA is applied."""
    if lora_list:
        import fluxcli
        return fluxcli.edit_image(prompt, images, size=size, seed=seed, loras=lora_list)[0]
    if images:
        return lemon.edit_image(prompt, images, size=size, seed=seed)[0]
    return lemon.generate_image(prompt, size=size, seed=seed)[0]


def log(msg):
    print(f"\n== {msg}", flush=True)


def blender(script, *args, optional=False):
    cmd = [BLENDER, "-b", "--factory-startup", "--python-exit-code", "1",
           "--python", os.path.join(TOOLS, script), "--", *args]
    r = subprocess.run(cmd, capture_output=True, text=True)
    for line in r.stdout.splitlines():
        if line.startswith(("[gameready", "[rig", "[face", "GAMEREADY", "RIG_DONE", "FACE_DONE", "PREVIEW_STATS")):
            print("  " + line)
    if r.returncode != 0:
        if optional:   # a nice-to-have step: say why and carry on
            why = [l for l in (r.stdout + r.stderr).splitlines() if l.strip()][-1:] or ["?"]
            log(f"{script} skipped: {why[0][:200]}")
            return False
        sys.exit(f"{script} failed:\n{(r.stdout + r.stderr)[-3000:]}")
    return True


def main():
    epilog = "presets (explicit options override them):\n" + "\n".join(
        f"  {k:18} {p['label']}: {p['tris']:,} tris, {p['tex']} tex, res {p['resolution']}"
        + f"  ({p['note']})" for k, p in PRESETS.items())
    ap = argparse.ArgumentParser(description=__doc__, epilog=epilog,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("description", nargs="?", help="what to make")
    ap.add_argument("--name", help="output folder/file name (default: from the description)")
    ap.add_argument("--prop", action="store_true", help="an object, not a character (no template, no rig)")
    ap.add_argument("--preset", choices=list(PRESETS), help="asset type: sets tris, tex, resolution, height "
                    "(and --prop for objects, creatures and structures); see the list below")
    ap.add_argument("--template",
                    help="pose template in ~/3d/templates (a-pose-male, a-pose-female, "
                         "a-pose-stocky, t-pose-male, ...) or a path to an image (default a-pose-male)")
    ap.add_argument("--hands", choices=list(HAND_MODES), default="separate",
                    help="separate: fingers apart so each gets a bone (games, animation; default). "
                         "natural: relaxed hands for stills and prints; fingers may not be rigged")
    ap.add_argument("--style", help="look of the concept, so of the model: " + ", ".join(styles.STYLES)
                    + ' (default game), or describe one, e.g. "dark fantasy oil painting"')
    ap.add_argument("--lora", help="a style LoRA from models/flux2/loras (see charlora); slower: draws with sd-cli")
    ap.add_argument("--lora-weight", type=float, help="LoRA strength (default: the one it was installed with)")
    ap.add_argument("--image", help="skip concept generation and use this image")
    ap.add_argument("--raw", help="skip concept and TRELLIS; reprocess this raw .glb")
    ap.add_argument("--options", type=int, default=1,
                    help="make this many concepts and stop, so you can pick one (use with --image)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--resolution", type=int, choices=[512, 1024, 1536],
                    help="TRELLIS detail level (default 1024 characters, 512 props; "
                         "higher uses more RAM and time)")
    ap.add_argument("--height", type=float, help="final height in metres (default 1.8 characters, 1.0 props)")
    ap.add_argument("--tris", type=int, help="triangle budget (default 30000)")
    ap.add_argument("--tex", type=int, help="texture size (default 2048)")
    ap.add_argument("--no-rig", action="store_true")
    ap.add_argument("--body", choices=["generated", "human"], default="generated",
                    help="generated: TRELLIS makes the whole shape (any character; default). human: a template "
                         "human body shaped and painted to match the concept (people; realistic)")
    ap.add_argument("--outfit", choices=["library", "generated"], default="library",
                    help="--body human: library: the nearest of MakeHuman's outfits (fast; default). generated: "
                         "the concept's own clothes, built by TRELLIS and fitted over the body (about 15 min more)")
    ap.add_argument("--hair", choices=["library", "generated"], default="library",
                    help="--body human: library: the nearest of MakeHuman's ten haircuts (default). generated "
                         "(experimental): the concept's own hair from TRELLIS (runs it if --outfit isn't generated "
                         "too); works for short, stiff styles, long hair often ends up patchy")
    ap.add_argument("--side", help="--body human: a photo of the head from the side (either way; the tilt is taken "
                                   "out): the profile and where the hair falls are fitted to it")
    ap.add_argument("--front", help="--body human: a real photo of the face from the front, looking at the camera: the "
                                    "face is fitted to it and painted from it, instead of from a redrawn portrait")
    ap.add_argument("--rebuild", action="store_true",
                    help="--body human: build again from the existing human-spec.json (after editing it)")
    ap.add_argument("--no-facepaint", action="store_true",
                    help="keep TRELLIS's face (by default the concept's face is painted on: sharp eyes, brows, lips)")
    a = ap.parse_args()
    human = a.body == "human"
    if human and (a.prop or a.raw):
        ap.error("--body human makes people: not with --prop or --raw")
    if a.side:
        a.side = os.path.abspath(os.path.expanduser(a.side))
        if not human:
            ap.error("--side goes with --body human")
        if not os.path.isfile(a.side):
            ap.error(f"--side {a.side}: no such file")
    if a.front:
        a.front = os.path.abspath(os.path.expanduser(a.front))
        if not human:
            ap.error("--front goes with --body human")
        if not os.path.isfile(a.front):
            ap.error(f"--front {a.front}: no such file")
    if not a.description and not a.image and not a.raw and not (human and a.rebuild and a.name):
        ap.error("give a description, --image or --raw")
    p = PRESETS.get(a.preset, {})
    a.prop = a.prop or p.get("kind") == "prop"
    for k in ("tris", "tex", "resolution", "height"):
        if getattr(a, k) is None:
            setattr(a, k, p.get(k) or DEFAULTS.get(k))
    a.template = a.template or p.get("template") or "a-pose-male"
    try:
        lora_list, lora_text = style_lora(a.lora, a.lora_weight)
    except ValueError as e:
        ap.error(str(e))
    if p:
        log(f"preset {a.preset} ({p['label']}): {a.tris} tris, {a.tex} textures, "
            f"{'prop, no rig' if a.prop else 'character'}")

    name = a.name or re.sub(r"[^a-z0-9]+", "-", (a.description or "model").lower()).strip("-")[:40]
    out = os.path.join(HOME3D, "out", name)
    os.makedirs(out, exist_ok=True)
    t0 = time.time()

    # Progress: each phase's share of the time, from typical runs on the development machine
    makes_concept = not a.raw and not a.image and not (human and a.rebuild)
    rig = not a.prop and not a.no_rig
    res = a.resolution or (512 if a.prop else 1024)
    if human:
        gen = "generated" in (a.outfit, a.hair) and not (a.rebuild and os.path.isfile(os.path.join(out, "trellis", f"{name}.blend")))
        secs = {"concept": 35 if makes_concept else 0, "spec": 0 if a.rebuild else 40,
                "outfit": 900 if gen else 0, "build": 25, "preview": 20}
    else:
        secs = {"concept": 35 if makes_concept else 0, "trellis": 0 if a.raw else {512: 300, 1024: 540}.get(res, 600),
                "game": 240, "rig": 160 if rig else 5, "preview": 20}
    starts, acc = {}, 0
    for k, v in secs.items():
        starts[k], acc = acc, acc + v
    phase = lambda k, msg: progress.report(starts[k] / acc, msg)

    # 1. Concept image
    if a.raw or (human and a.rebuild):
        pass
    elif a.image:
        concept = os.path.join(out, "concept" + os.path.splitext(a.image)[1].lower())
        if os.path.abspath(a.image) != os.path.abspath(concept):
            shutil.copy(a.image, concept)
    else:
        look = f"style {styles.label(a.style)}" + (f" + LoRA {a.lora}" if a.lora else "")
        if a.prop:
            log(f"concept: generating {a.options} image(s) with Flux, {look}")
            prompt = prop_prompt(a.description, a.style, lora_text)
            make = lambda seed: draw(prompt, [], "1024x1024", seed, lora_list)
        else:
            tpl = a.template if os.path.exists(a.template) else os.path.join(HOME3D, "templates", f"{a.template}.png")
            if not os.path.exists(tpl):
                sys.exit(f"template not found: {tpl}")
            size = "1024x1024" if "t-pose" in os.path.basename(tpl) else "640x1024"
            log(f"concept: drawing over template {os.path.basename(tpl)} with Flux, {look}")
            prompt = character_prompt(a.description, a.style, lora_text, a.hands)
            make = lambda seed: draw(prompt, [tpl], size, seed, lora_list)
        with open(os.path.join(out, "concept-prompt.txt"), "w") as f:
            f.write(prompt + "\n")
        if a.options > 1:
            for i in range(a.options):
                progress.report(i / a.options, f"concept option {i + 1} of {a.options}")
                path = os.path.join(out, f"concept-option-{i + 1}.png")
                open(path, "wb").write(make(a.seed + i))
                print(f"  {path}")
            print(f"\nPick one and run:\n  make3d --image {out}/concept-option-N.png --name {name}"
                  + (" --prop" if a.prop else ""))
            return
        concept = os.path.join(out, "concept.png")
        phase("concept", "drawing the concept")
        open(concept, "wb").write(make(a.seed))
        print(f"  {concept}")

    if human:
        return make_human(a, name, out, t0, None if a.rebuild else concept, phase)

    # 2. Image -> 3D
    raw = os.path.join(out, "raw.glb")
    a.resolution = a.resolution or (512 if a.prop else 1024)
    if a.raw:
        if os.path.abspath(a.raw) != os.path.abspath(raw):
            shutil.copy(a.raw, raw)
    else:
        log(f"3D: TRELLIS at resolution {a.resolution} (takes a few minutes)")
        phase("trellis", "TRELLIS: image to 3D")
        t = time.time()
        open(raw, "wb").write(lemon.image_to_3d(concept, resolution=a.resolution, seed=a.seed))
        print(f"  {raw} ({time.time() - t:.0f}s)")

    # 3. Game-ready
    log("game-ready: scale, rebuild, reduce, bake textures")
    phase("game", "game-ready: rebuild, reduce, bake")
    height = a.height or (1.0 if a.prop else 1.8)
    game_dir = os.path.join(out, "unrigged")
    blender("gameready.py", raw, game_dir, "--height", str(height), "--tris", str(a.tris),
            "--tex", str(a.tex), "--name", name)
    final = os.path.join(game_dir, f"{name}.glb")

    # 4. Rig
    if not a.prop and not a.no_rig:
        log("rig: skeleton, fingers and skin weights")
        phase("rig", "rigging")
        blender("rig.py", final, out, "--name", name)
        final = os.path.join(out, f"{name}.glb")
        if not a.no_facepaint:
            log("face: paint the concept's face on (eyes, brows, lips)")
            blender("facepaint.py", out, "--name", name, optional=True)
    else:
        for ext in ("glb", "fbx", "blend"):
            shutil.copy(os.path.join(game_dir, f"{name}.{ext}"), out)
        final = os.path.join(out, f"{name}.glb")

    # 5. Preview
    phase("preview", "preview render")
    blender("preview.py", final, os.path.join(out, "preview.png"), "512")
    for f in os.listdir(out):
        if f.startswith("preview-") and f.endswith(".png"):
            os.remove(os.path.join(out, f))

    log(f"done in {(time.time() - t0) / 60:.1f} min")
    print(f"  model:   {out}/{name}.glb  (also .fbx, .blend)")
    print(f"  preview: {out}/preview.png")
    print(f"  open:    {BLENDER} --python {TOOLS}/open_in_blender.py -- {out}/{name}.glb")


VENV_PY = os.path.join(HOME3D, "venv", "bin", "python")


def make_human(a, name, out, t0, concept, phase):
    """--body human: read the concept into a spec, build the template human, preview."""
    spec = os.path.join(out, "human-spec.json")
    if concept:
        log("reading the concept: body, hair, colours; a front-on face portrait")
        phase("spec", "reading the concept")
        cmd = [VENV_PY, os.path.join(TOOLS, "human_spec.py"), concept, spec,
               "--face", os.path.join(out, "face.png")]
        if a.description:
            cmd += ["--desc", a.description]
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode != 0:
            sys.exit(f"human_spec.py failed:\n{(r.stdout + r.stderr)[-2000:]}")
        print("  " + r.stdout.strip().splitlines()[-1])
    elif not os.path.isfile(spec):
        sys.exit(f"no {spec} to rebuild from")
    if a.side:
        import json as _json
        import shutil as _shutil
        kept = os.path.join(out, "side" + os.path.splitext(a.side)[1].lower())     # its own copy, for rebuilds
        if a.side != kept:
            _shutil.copyfile(a.side, kept)
        sp = _json.load(open(spec))
        sp["side"] = kept
        _json.dump(sp, open(spec, "w"), indent=2)
    if a.front:
        r = subprocess.run([VENV_PY, os.path.join(TOOLS, "human_spec.py"), "--front", a.front, spec],
                           capture_output=True, text=True)
        if r.returncode != 0:
            sys.exit(f"--front: {(r.stderr or r.stdout).strip().splitlines()[-1]}")
        print("  " + r.stdout.strip().splitlines()[-1])
    tdir = os.path.join(out, "trellis")
    tblend = os.path.join(tdir, f"{name}.blend")
    if "generated" in (a.outfit, a.hair):
        if not os.path.isfile(tblend):
            src = concept or next((os.path.join(out, f) for f in os.listdir(out) if f.startswith("concept.")), None)
            if not src:
                sys.exit("no concept picture to build the outfit from")
            res = a.resolution or 1024
            log(f"outfit: TRELLIS at resolution {res}, game-ready, rigged (takes a while)")
            phase("outfit", "outfit: TRELLIS")
            os.makedirs(tdir, exist_ok=True)
            raw = os.path.join(tdir, "raw.glb")
            open(raw, "wb").write(lemon.image_to_3d(src, resolution=res, seed=a.seed))
            blender("gameready.py", raw, os.path.join(tdir, "unrigged"), "--height", "1.8",
                    "--tris", str(a.tris), "--tex", str(a.tex), "--name", name)
            blender("rig.py", os.path.join(tdir, "unrigged", f"{name}.glb"), tdir, "--name", name)
        import json as _json
        sp = _json.load(open(spec))
        sp["outfit"] = tblend
        sp["outfit_clothes"] = a.outfit == "generated"
        sp["hair_from_outfit"] = a.hair == "generated"
        sp["clothes"] = [] if a.outfit == "generated" else (sp.get("library_clothes") or sp.get("clothes") or [])
        _json.dump(sp, open(spec, "w"), indent=2)
    else:
        import json as _json
        sp = _json.load(open(spec))
        if sp.get("outfit"):   # back to the library's clothes and hair
            for k in ("outfit", "outfit_clothes", "hair_from_outfit"):
                sp.pop(k, None)
            sp["clothes"] = sp.get("library_clothes") or sp.get("clothes") or []
            _json.dump(sp, open(spec, "w"), indent=2)
    log("template human: body, face fit and paint, hair, clothes, face shapes")
    phase("build", "building the body")
    r = subprocess.run([BLENDER, "-b", "--factory-startup", "--python-exit-code", "1",
                        "--python", os.path.join(TOOLS, "human_build.py"), "--", out, "--spec", spec,
                        "--name", name], capture_output=True, text=True)
    for line in r.stdout.splitlines():
        if line.startswith(("[human", "HUMAN_DONE")):
            print("  " + line)
    if r.returncode != 0 or "HUMAN_DONE" not in r.stdout:
        sys.exit(f"human_build.py failed:\n{(r.stdout + r.stderr)[-3000:]}")
    final = os.path.join(out, f"{name}.glb")
    phase("preview", "preview render")
    blender("preview.py", final, os.path.join(out, "preview.png"), "512")
    for f in os.listdir(out):
        if f.startswith("preview-") and f.endswith(".png"):
            os.remove(os.path.join(out, f))
    log(f"done in {(time.time() - t0) / 60:.1f} min")
    print(f"  model:   {out}/{name}.glb  (also .fbx, .blend)")
    print(f"  spec:    {spec}  (edit and rerun with --rebuild --name {name} --body human)")
    print(f"  preview: {out}/preview.png")


if __name__ == "__main__":
    try:
        main()
    except RuntimeError as e:
        sys.exit(f"\nerror: {e}")
