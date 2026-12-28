#!/usr/bin/env python3
"""Character pack: a VRM companion and everything that goes with it, from one YAML file.

  makepack --init mira            # copy the template to out/mira/charpack.yaml, then edit it
  makepack mira                   # build everything the file asks for
  makepack mira --only animations # redo one part (model, vrm, looks, animations,
                                  #   backgrounds, voice, persona, previews)

Animations go to out/<name>/voice-animations/, next to the hand-keyed clips makevrm puts
there (tools/vrma.py): <id>.vrma for idles, thinking, listening, speaking and emotes (Kimodo
text-to-motion, see makevrma). Pack clips win where names match; the hand-keyed ones fill in
any Open WebUI state or gesture the pack doesn't have. voice-animations/openwebui.json says
which clip goes where. The rest goes to out/<name>/pack/ (the zip has both):
  <name>.vrm             avatar: humanoid rig, feet on the floor, blink, moods, mouth shapes
  looks/<id>.vrm         extra outfits (same character, redrawn by Flux, rebuilt by make3d)
  backgrounds/<id>.png   scene backgrounds (makeimage)
  voice.wav              a voice sample (your reference clip, or MOSS-TTS from the description)
  persona.txt            name, personality and system prompt to paste into Utsuwa
  utsuwa.json            animation names/descriptions for Utsuwa's Animations settings
  openwebui.json         voice-avatar states and gestures for Open WebUI
  faces.png, animations.png   previews rendered with three-vrm
  check.png, check.json       template humans: faults found in motion, if any (checkavatar; not in the zip)
  README.md              upload steps for Utsuwa and Open WebUI

Template: templates/charpack.yaml (fields documented there).
"""
import argparse, json, math, os, re, shutil, struct, subprocess, sys, time

TOOLS = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, TOOLS)
import progress  # noqa: E402
BLENDER = os.environ.get("BLENDER") or os.path.expanduser("~/apps/blender/blender")
import vrma  # noqa: E402

HOME3D = os.path.dirname(TOOLS)
OUT = os.path.join(HOME3D, "out")
TEMPLATE = os.path.join(HOME3D, "templates", "charpack.yaml")
PY = sys.executable
PARTS = ["model", "vrm", "looks", "animations", "backgrounds", "voice", "persona", "previews"]
ID_RE = re.compile(r"^[a-z][a-z0-9_]{0,47}$")
GROUPS = (("idles", True), ("thinking", True), ("listening", True), ("speaking", True), ("emotes", False))


def anim_dir(name):
    """Where a pack's clips go: the character's voice-animations folder, shared with makevrm."""
    return os.path.join(OUT, name, "voice-animations")


def log(msg):
    print(msg, flush=True)


def run(tool, *args):
    """Run another make3d tool, streaming its output (indented)."""
    cmd = [PY, "-I", "-u", os.path.join(TOOLS, tool), *map(str, args)]
    log("  $ " + " ".join([os.path.basename(tool)] + [str(a) for a in args])[:220])
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                         env=progress.child_env())   # the sub-tool's 0-100 % fills our current slice
    for line in p.stdout:
        print("    " + line.rstrip(), flush=True)
    if p.wait() != 0:
        raise RuntimeError(f"{tool} failed (exit {p.returncode})")


def slug(s):   # same form as the portal's pack names: "Sydney Sweeney" -> sydney-sweeney
    s = re.sub(r"[^a-z0-9]+", "-", s.lower()).strip("-")
    return s if s and s[0].isalpha() else "c-" + s


def load(name_or_path):
    import yaml
    p = os.path.expanduser(name_or_path)
    if os.path.isdir(p):
        p = os.path.join(p, "charpack.yaml")
    elif not p.endswith((".yaml", ".yml")):
        p = os.path.join(OUT, p, "charpack.yaml")
    if not os.path.isfile(p):
        sys.exit(f"no {p}\nStart one with: makepack --init <name>")
    cfg = yaml.safe_load(open(p)) or {}
    return p, cfg


def check(cfg):
    errs = problems(cfg)
    if errs:
        sys.exit("charpack.yaml problems:\n  - " + "\n  - ".join(errs))


def problems(cfg):
    """Everything wrong with a pack's settings, as readable sentences (empty list: fine)."""
    errs = []
    ch = cfg.get("character") or {}
    if not (ch.get("name") or "").strip():
        errs.append("character.name is empty")
    anims = cfg.get("animations") or {}
    seen = set()
    for group, _ in GROUPS:
        for c in anims.get(group) or []:
            cid = c.get("id", "")
            if not ID_RE.match(cid):
                errs.append(f"animations.{group}: id {cid!r} must start with a letter, then a-z 0-9 _ (max 48)")
            if cid in seen:
                errs.append(f"animations: id {cid!r} is used twice")
            seen.add(cid)
            if not (c.get("prompt") or "").strip() and cid not in keyed():
                errs.append(f"animations.{group}.{cid}: no prompt (only {', '.join(keyed())} can do without)")
            if not 0.5 <= float(c.get("seconds", 4)) <= 10:
                errs.append(f"animations.{group}.{cid}: seconds must be 0.5-10")
            if len(c.get("name", "")) > 60:
                errs.append(f"animations.{group}.{cid}: name over 60 characters (Utsuwa)")
            if len(c.get("description", "")) > 300:
                errs.append(f"animations.{group}.{cid}: description over 300 characters (Utsuwa)")
    if len(anims.get("emotes") or []) > 16:
        errs.append("animations.emotes: Open WebUI takes at most 16 gestures")
    for lk in cfg.get("looks") or []:
        if not ID_RE.match(lk.get("id", "")):
            errs.append(f"looks: id {lk.get('id')!r} must start with a letter, then a-z 0-9 _")
        if not (lk.get("prompt") or "").strip():
            errs.append(f"looks.{lk.get('id')}: describe the outfit")
    for b in cfg.get("backgrounds") or []:
        if not ID_RE.match(b.get("id", "")):
            errs.append(f"backgrounds: id {b.get('id')!r} must start with a letter, then a-z 0-9 _")
        if not (b.get("prompt") or "").strip():
            errs.append(f"backgrounds.{b.get('id')}: describe the picture")
    m = cfg.get("model") or {}
    if m.get("source", "prompt") == "prompt" and not (m.get("prompt") or "").strip():
        errs.append("model: describe the character")
    if m.get("source") == "art" and not (m.get("image") or "").strip():
        errs.append("model: pick the picture to build from")
    if m.get("outfit") not in (None, "", "library", "generated"):
        errs.append("model.outfit must be library or generated")
    if m.get("body") not in (None, "", "generated", "human"):
        errs.append("model.body must be generated or human")
    if m.get("source") not in (None, "prompt", "art", "existing"):
        errs.append("model.source must be prompt, art or existing")
    return errs


# ------------------------------------------------------------------ time
# Expected seconds per part on the development machine (Strix Halo). They set each part's share
# of the progress bar, and the portal's time estimate, so a part that has nothing to do (a model
# that's already built) doesn't take 40 % of the bar in a second.
def plan(cfg, name, parts=None, rebuild_model=False, rebuild_looks=False, clips=None):
    m = cfg.get("model") or {}
    src = m.get("source", "prompt")
    built = lambda n: os.path.isfile(os.path.join(OUT, n, f"{n}.blend"))
    base = (m.get("name") or name) if src == "existing" else name
    cl = clip_list(cfg)
    if clips:
        cl = [c for c in cl if c["id"] in clips]
    v = cfg.get("voice") or {}
    human = m.get("body") == "human"
    new_model = (110 + (900 if m.get("outfit") == "generated" else 0)) if human else (910 if src == "art" else 960)
    new_look = 30 if human else 540
    t = {"model": 1 if src == "existing" or (built(name) and not rebuild_model) else new_model,
         "vrm": 15,
         "looks": sum(15 if built(f"{base}_{lk.get('id')}") and not rebuild_looks else new_look
                      for lk in cfg.get("looks") or []) or 1,
         "animations": (8 + sum(3 + 2.6 * float(c.get("seconds", 4)) for c in cl)) if cl else 1,
         "backgrounds": 45 * len(cfg.get("backgrounds") or []) or 1,
         "voice": 2 if v.get("reference_wav") else 60,
         "persona": 1, "previews": 20}
    return {p: t[p] for p in (parts or PARTS)}


# ------------------------------------------------------------------ parts
def part_model(cfg, name, force):
    m = cfg.get("model") or {}
    src = m.get("source", "prompt")
    if src == "existing":
        base = m.get("name") or name
        if not os.path.isfile(os.path.join(OUT, base, f"{base}.blend")):
            sys.exit(f"model.source is existing but out/{base}/{base}.blend doesn't exist")
        return base
    if os.path.isfile(os.path.join(OUT, name, f"{name}.blend")) and not force:
        log(f"  out/{name}/{name}.blend exists; keeping it (use --rebuild-model to remake it)")
        return name
    args = ["--name", name]
    if m.get("build"):
        args += ["--template", m["build"]]
    if m.get("style"):
        args += ["--style", m["style"]]
    if m.get("seed") is not None:
        args += ["--seed", m["seed"]]
    if m.get("body") == "human":   # a template human: make3d --body human (from art: its --image)
        args += ["--body", "human", "--outfit", m.get("outfit") or "library"]
        if (m.get("side") or "").strip():
            side = os.path.expanduser(m["side"])
            if not os.path.isfile(side):
                sys.exit(f"model.side {side!r} isn't a file")
            args += ["--side", side]
        if (m.get("front") or "").strip():
            front = os.path.expanduser(m["front"])
            if not os.path.isfile(front):
                sys.exit(f"model.front {front!r} isn't a file")
            args += ["--front", front]
        if src == "art":
            img = os.path.expanduser(m.get("image") or "")
            if not os.path.isfile(img):
                sys.exit(f"model.source is art but model.image {img!r} isn't a file")
            run("make3d.py", "--image", img, *args)
        else:
            if not (m.get("prompt") or "").strip():
                sys.exit("model.prompt is empty")
            run("make3d.py", m["prompt"].strip(), *args)
        return name
    if src == "art":
        img = os.path.expanduser(m.get("image") or "")
        if not os.path.isfile(img):
            sys.exit(f"model.source is art but model.image {img!r} isn't a file")
        run("art3d.py", img, *args)
    else:
        if not (m.get("prompt") or "").strip():
            sys.exit("model.prompt is empty")
        run("make3d.py", m["prompt"].strip(), *args)
    return name


def vrm_height(path):
    """Rest height of a VRM's mesh (vertex positions, ignoring node transforms: make3d meshes
    aren't scaled), from the GLB's accessor bounds."""
    d = open(path, "rb").read()
    n = struct.unpack("<I", d[12:16])[0]
    g = json.loads(d[20:20 + n])
    pos = [g["accessors"][pr["attributes"]["POSITION"]] for m in g.get("meshes", [])
           for pr in m["primitives"] if "POSITION" in pr["attributes"]]
    pos = [a for a in pos if "min" in a and "max" in a]
    if not pos:
        return None
    return max(a["max"][1] for a in pos) - min(a["min"][1] for a in pos)


def part_vrm(cfg, base, pack, name):   # makevrm also writes the hand-keyed clips
    e = cfg.get("expressions") or {}
    args = [base]
    if e.get("enabled") is False:
        args.append("--no-expressions")
    run("makevrm.py", *args, "--author", (cfg.get("character") or {}).get("author") or "make3d")
    src = os.path.join(OUT, base, f"{base}.vrm")
    dst = os.path.join(pack, f"{name}.vrm")
    shutil.copy2(src, dst)
    log(f"  -> {os.path.relpath(dst, OUT)}")
    if base != name:   # an existing model: its clips went to out/<base>; the pack's folder needs them
        vrma.make_all(anim_dir(name))
    return dst


def part_looks(cfg, name, base, pack, force):
    looks = cfg.get("looks") or []
    if not looks:
        log("  no looks in the file"); return
    import lemon
    concept = os.path.join(OUT, base, "concept.png")
    if not os.path.isfile(concept):
        sys.exit(f"no {concept}: looks are redrawn from the base model's concept picture")
    main_h = vrm_height(os.path.join(pack, f"{name}.vrm"))
    os.makedirs(os.path.join(pack, "looks"), exist_ok=True)
    for k, lk in enumerate(looks):
        with progress.part(k / len(looks), (k + 1) / len(looks), f"look {lk['id']}"):
            make_look(lk, base, concept, pack, main_h, force)


def make_human_look(lk, base, ln, ldir):
    """A template human's look: the same body and face (the base's spec), other clothes from
    the library, picked for the look's description. No redraw, so the face can't drift."""
    import human_spec
    spec = json.load(open(os.path.join(OUT, base, "human-spec.json")))
    for k in ("face", "concept", "front", "side"):   # the base's pictures, by absolute path
        if spec.get(k) and not os.path.isabs(spec[k]):
            spec[k] = os.path.join(OUT, base, spec[k])
    spec.pop("outfit", None)   # the base's own generated clothes stay with the base
    spec["clothes"] = human_spec.choose_clothes(lk["prompt"], (spec.get("read") or {}).get("sex") == "male")
    spec["look"] = lk["prompt"].strip()
    os.makedirs(ldir, exist_ok=True)
    sp = os.path.join(ldir, "human-spec.json")
    json.dump(spec, open(sp, "w"), indent=2)
    log(f"  look {lk['id']}: same body, wearing {', '.join(spec['clothes'])}")
    r = subprocess.run([BLENDER, "-b", "--factory-startup", "--python-exit-code", "1",
                        "--python", os.path.join(TOOLS, "human_build.py"), "--", ldir, "--spec", sp, "--name", ln],
                       capture_output=True, text=True)
    for line in r.stdout.splitlines():
        if line.startswith("[human"):
            print("    " + line, flush=True)
    if r.returncode != 0 or "HUMAN_DONE" not in r.stdout:
        sys.exit(f"human_build.py failed for look {lk['id']}:\n{(r.stdout + r.stderr)[-2000:]}")


def make_look(lk, base, concept, pack, main_h, force):
    import lemon
    lid, ln = lk["id"], f"{base}_{lk['id']}"
    ldir = os.path.join(OUT, ln)
    if os.path.isfile(os.path.join(OUT, base, f"{base}-human.json")):
        if not (os.path.isfile(os.path.join(ldir, f"{ln}.blend")) and not force):
            make_human_look(lk, base, ln, ldir)
    elif not (os.path.isfile(os.path.join(ldir, f"{ln}.blend")) and not force):
        os.makedirs(ldir, exist_ok=True)
        img = os.path.join(ldir, "look-concept.png")
        log(f"  look {lid}: redrawing the outfit")
        png = lemon.edit_image(
            "Image 1 shows a character. Draw exactly the same person, same face, hair, body, "
            "pose, framing, lighting and plain background, but wearing: " + lk["prompt"].strip()
            + ". Keep the arms and fingers exactly where they are.", [concept], seed=int(lk.get("seed", 42)))[0]
        open(img, "wb").write(png)
        run("make3d.py", "--image", img, "--name", ln)
    run("makevrm.py", ln)
    dst = os.path.join(pack, "looks", f"{lid}.vrm")
    shutil.copy2(os.path.join(ldir, f"{ln}.vrm"), dst)
    h = vrm_height(dst)
    warn = ""
    if main_h and h and abs(h - main_h) / main_h > 0.2:
        warn = f"  WARNING: {h:.2f} m vs {main_h:.2f} m (Utsuwa warns above 20 %)"
    log(f"  -> looks/{lid}.vrm{warn}")

def keyed():
    """The hand-keyed clips (tools/vrma.py): a clip in the file with one of these ids and no prompt."""
    return {**vrma.STATES, **{n: fn for n, (fn, _) in vrma.GESTURES.items()}}


def clip_list(cfg):
    a = cfg.get("animations") or {}
    clips = []
    for group, loop in GROUPS:
        for c in a.get(group) or []:
            c = dict(c, loop=c.get("loop", loop), group=group)
            if not (c.get("prompt") or "").strip():
                c["prompt"] = ""
                c.setdefault("description", vrma.GESTURES.get(c["id"], (None, "Hand-keyed."))[1])
            clips.append(c)
    return clips


def part_animations(cfg, name, only_clips=None):
    clips = clip_list(cfg)
    if only_clips:
        missing = set(only_clips) - {c["id"] for c in clips}
        if missing:
            sys.exit(f"no animation(s) {', '.join(sorted(missing))} in charpack.yaml")
        clips = [c for c in clips if c["id"] in only_clips]
    if not clips:
        log("  no animations in the file"); return
    adir = anim_dir(name)
    os.makedirs(adir, exist_ok=True)
    for c in [c for c in clips if not c["prompt"]]:
        old = os.path.join(adir, f"{c['id']}.json")       # (says the clip there was made from text)
        if os.path.exists(old):
            os.remove(old)
        vrma.write_vrma(os.path.join(adir, f"{c['id']}.vrma"), *keyed()[c["id"]](math.radians(74)))
        log(f"  -> voice-animations/{c['id']}.vrma (hand-keyed)")
    clips = [c for c in clips if c["prompt"]]
    if clips:
        batch = os.path.join(adir, ".clips.json")
        json.dump(clips, open(batch, "w"), indent=1)
        run("makevrma.py", "--batch", batch, "--out-dir", adir)
        os.remove(batch)
    idle = next((c["id"] for c in clip_list(cfg) if c["group"] == "idles"), "idle")
    vrma.lay_over_idle(adir, f"{idle}.vrma")   # nod, head shake and listening move with the character's idle


def part_backgrounds(cfg, name, pack):
    bgs = cfg.get("backgrounds") or []
    if not bgs:
        log("  no backgrounds in the file"); return
    bdir = os.path.join(pack, "backgrounds")
    os.makedirs(bdir, exist_ok=True)
    for b in bgs:
        bn = f"{name}-bg-{b['id']}".replace("_", "-")   # makeimage uses hyphens in names
        run("makeimage.py", b["prompt"].strip(), "--shape", b.get("shape", "landscape"), "--name", bn,
            *(["--seed", b["seed"]] if b.get("seed") is not None else []))
        imgs = sorted(f for f in os.listdir(os.path.join(OUT, "images", bn)) if f.endswith(".png"))
        shutil.copy2(os.path.join(OUT, "images", bn, imgs[-1]), os.path.join(bdir, f"{b['id']}.png"))
        log(f"  -> backgrounds/{b['id']}.png")


def part_voice(cfg, pack):
    v = cfg.get("voice") or {}
    dst = os.path.join(pack, "voice.wav")
    ref = os.path.expanduser(v.get("reference_wav") or "")
    if ref:
        if not os.path.isfile(ref):
            sys.exit(f"voice.reference_wav {ref!r} isn't a file")
        shutil.copy2(ref, dst)
        log("  -> voice.wav (your reference clip)")
        return
    import lemon
    name = (cfg.get("character") or {}).get("name") or "your companion"
    line = v.get("sample_text") or f"Hi, I'm {name}. It's really nice to meet you. What would you like to talk about?"
    open(dst, "wb").write(lemon.speech(line, v.get("description") or "a warm, friendly, natural voice"))
    log("  -> voice.wav (MOSS-TTS from the description; description voices vary a little each time,"
        " so use this clip as the reference for a steady voice)")


def part_persona(cfg, pack, name):
    ch = cfg.get("character") or {}
    v = cfg.get("voice") or {}
    lines = [f"Name: {ch.get('name', '').strip()}", "", "Personality:", (ch.get("personality") or "").strip(), ""]
    if (ch.get("system_prompt") or "").strip():
        lines += ["System prompt:", ch["system_prompt"].strip(), ""]
    lines += [f"Companion mode: {ch.get('app_mode', 'companion')}",
              f"Voice: {(v.get('description') or '').strip()}"]
    open(os.path.join(pack, "persona.txt"), "w").write("\n".join(lines) + "\n")

    clips = clip_list(cfg)
    ut = {"character": {"name": ch.get("name"), "personality": (ch.get("personality") or "").strip(),
                        "system_prompt": (ch.get("system_prompt") or "").strip(),
                        "app_mode": ch.get("app_mode", "companion")},
          "idle": [c["id"] for c in clips if c["group"] == "idles"],
          "thinking": next((c["id"] for c in clips if c["group"] == "thinking"), None),
          "emotes": [{"file": f"voice-animations/{c['id']}.vrma", "action_id": c["id"],
                      "name": c.get("name") or c["id"].replace("_", " ").title(),
                      "description": c.get("description") or c["prompt"], "companion_can_use": True}
                     for c in clips if c["group"] == "emotes"]}
    json.dump(ut, open(os.path.join(pack, "utsuwa.json"), "w"), indent=1, ensure_ascii=False)

    # Open WebUI: the pack's clips first, the hand-keyed ones for whatever is missing
    adir = anim_dir(name)
    made = lambda cid: os.path.isfile(os.path.join(adir, f"{cid}.vrma"))
    first = lambda *gs: next((c["id"] for g in gs for c in clips if c["group"] == g), None)
    states = {}
    for st, pick in (("idle", first("idles")),
                     ("listening", first("listening") or ("listening" if made("listening") else first("thinking"))),
                     ("speaking", first("speaking") or ("speaking" if made("speaking") else None))):
        if pick or made(st):
            states[st] = pick or st
    gestures = [(c["id"], c.get("description") or c["prompt"]) for c in clips if c["group"] == "emotes"]
    taken = {c["id"] for c in clips}
    gestures += [(n, d) for n, (_, d) in vrma.GESTURES.items() if n not in taken and made(n)]
    os.makedirs(adir, exist_ok=True)
    m = vrma.write_manifest(adir, states, gestures, pack=True)
    ow = {"voice_avatar": f"{name}.vrm",
          "states": {k: f"voice-animations/{f}" for k, f in m["states"].items()},
          "gestures": [dict(g, file=f"voice-animations/{g['file']}") for g in m["gestures"]]}
    json.dump(ow, open(os.path.join(pack, "openwebui.json"), "w"), indent=1, ensure_ascii=False)
    log("  -> persona.txt, utsuwa.json, openwebui.json")


def fit_clips(name, base, pack):
    """Template humans: keep the hands out of the clothes, in every outfit."""
    vrm = os.path.join(pack, f"{name}.vrm")
    if os.path.isfile(vrm) and os.path.isdir(anim_dir(name)) and os.path.isfile(os.path.join(OUT, base, f"{base}-human.json")):
        import vrma_preview
        looks = os.path.join(pack, "looks")
        vrma_preview.fit_hands([vrm] + sorted(os.path.join(looks, f) for f in (os.listdir(looks) if os.path.isdir(looks) else [])
                                              if f.endswith(".vrm")), anim_dir(name))


def part_previews(cfg, name, base, pack):
    import vrma_preview
    vrm = os.path.join(pack, f"{name}.vrm")
    if not os.path.isfile(vrm):
        log("  no avatar yet (build the vrm part first); skipping previews")
        return
    vrma_preview.render_expressions(vrm, os.path.join(pack, "faces.png"))
    adir = anim_dir(name)
    clips = [os.path.join(adir, f"{c['id']}.vrma") for c in clip_list(cfg)
             if os.path.isfile(os.path.join(adir, f"{c['id']}.vrma"))]
    if clips:
        vrma_preview.render(vrm, clips, os.path.join(pack, "animations.png"))
    log("  -> faces.png" + (", animations.png" if clips else ""))
    if os.path.isfile(os.path.join(OUT, base, f"{base}-human.json")):
        vrma_preview.quality_check(vrm, adir, os.path.join(pack, "check"))   # now with the pack's own clips


def write_readme(cfg, name, pack):
    ch = cfg.get("character") or {}
    clips = clip_list(cfg)
    have = lambda p: os.path.exists(os.path.join(pack, p))
    em = [c for c in clips if c["group"] == "emotes"]
    r = [f"# {ch.get('name', name)}: character pack", "",
         f"Made by `makepack` on {time.strftime('%Y-%m-%d %H:%M')} from `charpack.yaml`.", "",
         "| File | What it is |", "|---|---|",
         f"| `{name}.vrm` | The avatar (VRM 1.0): humanoid rig, blink, happy/angry/sad/relaxed/surprised, aa/ih/ou/ee/oh |"]
    if have("looks"):
        r.append("| `looks/*.vrm` | Extra outfits of the same character |")
    if os.path.isdir(anim_dir(name)):
        r.append("| `voice-animations/*.vrma` | " + ", ".join(c["id"] for c in clips)
                 + ", plus the hand-keyed idle/listening/speaking and gestures (in the zip, or"
                 f" `~/3d/out/{name}/voice-animations/`) |")
    if have("backgrounds"):
        r.append("| `backgrounds/*.png` | Scene backgrounds |")
    r += ["| `voice.wav` | Voice sample / reference clip |",
          "| `persona.txt`, `utsuwa.json`, `openwebui.json` | Text and settings to enter in the apps |",
          "| `faces.png`, `animations.png` | Previews (three-vrm) |", "",
          "## Utsuwa", "",
          "1. **Settings > Character > Appearance > Add Custom**: drop in `%s.vrm`." % name,
          "2. **Settings > Character**: paste the name and personality from `persona.txt` "
          "(and the system prompt, if there is one).",
          "3. **Settings > Animations**, upload each `.vrma`:"]
    for c in clips:
        if c["group"] == "idles":
            r.append(f"   - `{c['id']}.vrma` as an **idle**")
        elif c["group"] == "thinking":
            r.append(f"   - `{c['id']}.vrma` as the **thinking** clip")
        elif c["group"] == "listening":
            pass   # Open WebUI only
    for c in em:
        r.append(f"   - `{c['id']}.vrma` as an **emote**: name \"{c.get('name') or c['id']}\", description "
                 f"\"{c.get('description') or c['prompt']}\", and turn on **Companion can use**")
    if have("looks"):
        r.append("4. **Wardrobe**: add each `looks/*.vrm` as a look.")
    if have("backgrounds"):
        r.append("5. **Backgrounds**: upload the pictures in `backgrounds/`.")
    r += ["", "Voice is a global setting in Utsuwa (Settings > TTS), not part of the character.", "",
          "## Open WebUI voice calls", "",
          "**Workspace > Models >** edit the model **> Voice avatar**:", "",
          f"1. Upload `{name}.vrm`."]
    ow = json.load(open(os.path.join(pack, "openwebui.json"))) if have("openwebui.json") else {}
    for st, f in (ow.get("states") or {}).items():
        r.append(f"   - State **{st}**: `{f}`")
    if ow.get("gestures"):
        r.append("2. Gestures (the model plays them by name and description):")
        for g in ow["gestures"]:
            r.append(f"   - `{g['name']}`: {g['description']}  (`{g['file']}`)")
    r += ["", "Leave \"no emojis\" style rules out of the model's system prompt if you use emoji reactions in calls.", ""]
    open(os.path.join(pack, "README.md"), "w").write("\n".join(r))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pack", help="character name in ~/3d/out (with charpack.yaml), or a charpack.yaml path")
    ap.add_argument("--init", action="store_true", help="copy the template to out/<name>/charpack.yaml")
    ap.add_argument("--only", help="comma-separated parts: " + ",".join(PARTS))
    ap.add_argument("--rebuild-model", action="store_true", help="remake the 3D model even if it exists")
    ap.add_argument("--rebuild-looks", action="store_true", help="redraw and remake the outfit models")
    ap.add_argument("--clips", help="with the animations part: only these ids (comma-separated)")
    a = ap.parse_args()

    if a.init:
        name = slug(a.pack)
        d = os.path.join(OUT, name)
        os.makedirs(d, exist_ok=True)
        dst = os.path.join(d, "charpack.yaml")
        if os.path.exists(dst):
            sys.exit(f"{dst} already exists")
        txt = open(TEMPLATE).read().replace("name: Mira", f"name: {a.pack.strip().title()}", 1)
        open(dst, "w").write(txt)
        print(f"{dst}\nEdit it, then run: makepack {name}")
        return

    path, cfg = load(a.pack)
    check(cfg)
    # files picked in the portal are stored next to charpack.yaml, by name
    for sect, key in (("voice", "reference_wav"), ("model", "image"), ("model", "side"), ("model", "front")):
        v = (cfg.get(sect) or {}).get(key) or ""
        if v and not os.path.isabs(os.path.expanduser(v)):
            cfg[sect][key] = os.path.join(os.path.dirname(os.path.abspath(path)), v)
    # the pack's folder name as it is (the portal names them like sydney-sweeney); only a loose
    # yaml file gets a name made from the character's
    folder = os.path.basename(os.path.dirname(os.path.abspath(path)))
    name = folder if os.path.basename(path) == "charpack.yaml" and re.fullmatch(r"[a-z][a-z0-9_-]*", folder) \
        else slug(cfg["character"]["name"])
    pack = os.path.join(OUT, name, "pack")
    os.makedirs(pack, exist_ok=True)
    parts = a.only.split(",") if a.only else PARTS
    bad = [p for p in parts if p not in PARTS]
    if bad:
        sys.exit(f"unknown part(s): {', '.join(bad)}; choose from {', '.join(PARTS)}")
    shutil.copy2(path, os.path.join(pack, "charpack.yaml"))

    t0 = time.time()
    weights = plan(cfg, name, parts, a.rebuild_model, a.rebuild_looks, a.clips.split(",") if a.clips else None)
    total = sum(weights[p] for p in parts)
    done = 0
    m = cfg.get("model") or {}
    base = (m.get("name") or name) if m.get("source") == "existing" else name
    refit = False   # the clips, or what they are worn with, changed
    for p in parts:
        with progress.part(done / total, (done + weights[p]) / total, p):
            if p == "previews" and refit:
                fit_clips(name, base, pack)
                refit = False
            log(f"== {p}")
            if p == "model":
                base = part_model(cfg, name, a.rebuild_model)
            elif p == "vrm":
                part_vrm(cfg, base, pack, name)
            elif p == "looks":
                part_looks(cfg, name, base, pack, a.rebuild_looks)
            elif p == "animations":
                part_animations(cfg, name, a.clips.split(",") if a.clips else None)
            elif p == "backgrounds":
                part_backgrounds(cfg, name, pack)
            elif p == "voice":
                part_voice(cfg, pack)
            elif p == "persona":
                part_persona(cfg, pack, name)
            elif p == "previews":
                part_previews(cfg, name, base, pack)
        refit = refit or p in ("vrm", "looks", "animations")
        done += weights[p]
    if refit:
        fit_clips(name, base, pack)
    if os.path.exists(os.path.join(pack, "openwebui.json")):
        write_readme(cfg, name, pack)
    progress.report(1.0)
    log(f"\n== done in {(time.time() - t0) / 60:.1f} min: {pack}")
    for f in sorted(os.listdir(pack)):
        log(f"  {f}")


if __name__ == "__main__":
    main()
