#!/usr/bin/env python3
"""Rigged 3D character -> VRM voice avatar for Open WebUI voice calls.

Takes a character made by make3d or art3d (it needs the rig) and writes <name>.vrm:
the arms re-posed into the T-pose VRM players expect, feet on the floor, face expressions
(blink, happy/angry/sad/relaxed/surprised, and the aa/ih/ou/ee/oh mouth shapes) and the
VRM humanoid bone map. Takes a few seconds.

Template humans (make3d --body human) go through human_vrm.py instead: they already have a
T-pose and the ARKit face shapes and visemes, so their expressions are those (teeth and tongue
move with the mouth) and their eyes can follow a gaze (lookUp/Down/Left/Right).

It also writes body animations to <name>/voice-animations/ (tools/vrma.py): idle, listening
and speaking clips, so the avatar visibly changes state in a call (without them Open WebUI
plays the same built-in idle for all three), and gestures the chat model can play: wave, nod,
head_shake, shrug, think, bow, clap. They work on any VRM, so one set serves every avatar.
A character pack (makepack) adds its text-to-motion clips to the same folder; those win over
these where the names match, and are never overwritten here.

Examples:
  makevrm knight                     # ~/3d/out/knight/knight.vrm
  makevrm ~/3d/out/knight --mouth 1.4   # open the jaw wider
  makevrm knight --no-mouth          # no lip sync (Open WebUI moves the body instead)
  makevrm knight --no-expressions    # jaw only (no blink or mood faces)
  makevrm knight --arms 65           # animations hold the arms further out (bulky outfits)

In Open WebUI: Workspace > Models > edit the model > Voice avatar > upload the .vrm, then
the idle/listening/speaking clips to their states, and each gesture with its name and the
description, all listed in voice-animations/openwebui.json. The avatar shows in voice calls.
"""
import argparse, glob, os, subprocess, sys, time

TOOLS = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, TOOLS)
import progress  # noqa: E402
import vrma  # noqa: E402
import vrma_preview  # noqa: E402

HOME3D = os.path.dirname(TOOLS)
OUT = os.path.join(HOME3D, "out")
BLENDER = os.environ.get("BLENDER") or os.path.expanduser("~/apps/blender/blender")
MAX_MIB = 25   # Open WebUI's avatar limit


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model", help="model name in ~/3d/out, or its folder")
    ap.add_argument("--mouth", type=float, default=1.0,
                    help="how far the jaw opens, 0.3-2 (default 1: about 18 degrees at full voice)")
    ap.add_argument("--no-mouth", action="store_true", help="no face shapes at all (no lip sync)")
    ap.add_argument("--no-expressions", action="store_true",
                    help="jaw only: no blink, moods (happy/angry/sad/relaxed/surprised) or extra mouth shapes")
    ap.add_argument("--author", default="make3d", help="author name stored in the VRM")
    ap.add_argument("--arms", type=float, default=74.0,
                    help="in the animations, arms hang this many degrees below horizontal (default 74; lower for bulky outfits)")
    ap.add_argument("--no-animations", action="store_true", help="skip the idle/listening/speaking and gesture clips")
    ap.add_argument("--no-check", action="store_true",
                    help="template humans: skip the quality check (skin through clothes, holes, stretched cloth...)")
    a = ap.parse_args()
    if not 0.3 <= a.mouth <= 2:
        sys.exit("--mouth must be between 0.3 and 2")

    p = os.path.expanduser(a.model)
    d = os.path.abspath(p if os.sep in p else os.path.join(OUT, p))   # a bare name is a model in out/
    name = os.path.basename(d.rstrip("/"))
    if not os.path.isfile(os.path.join(d, f"{name}.blend")):
        sys.exit(f"no rigged model at {d}/{name}.blend (make it with make3d or art3d first)")

    t0 = time.time()
    print(f"== voice avatar for {name}", flush=True)
    progress.report(0.05, "making the VRM")
    human = os.path.isfile(os.path.join(d, f"{name}-human.json"))
    script = "human_vrm.py" if human else "vrm_export.py"
    cmd = [BLENDER, "-b", "--factory-startup", "--python-exit-code", "1",
           "--python", os.path.join(TOOLS, script), "--", d, "--name", name,
           "--mouth", str(a.mouth), "--author", a.author] + (["--no-mouth"] if a.no_mouth else []) \
        + (["--no-expressions"] if a.no_expressions else [])
    r = subprocess.run(cmd, capture_output=True, text=True)
    for line in r.stdout.splitlines():
        if line.startswith(("[vrm", "VRM_DONE")):
            print("  " + line, flush=True)
    if r.returncode != 0:
        err = [l for l in (r.stdout + r.stderr).splitlines() if l.strip() and not l.startswith(("Fra:", "Blender"))]
        sys.exit(f"{script} failed:\n" + "\n".join(err[-25:]))
    anims = None
    if not a.no_animations:
        progress.report(0.45 if human and not a.no_check else 0.95, "body animations")
        anims = vrma.make_all(os.path.join(d, "voice-animations"), a.arms)
    vrm = os.path.join(d, f"{name}.vrm")
    if human and anims:   # a character pack's outfits wear the same clips
        looks = sorted(glob.glob(os.path.join(glob.escape(d), "pack", "looks", "*.vrm")))
        vrma_preview.fit_hands([vrm] + looks, os.path.join(d, "voice-animations"))
    for ext in (".png", ".json"):   # the last avatar's
        if os.path.isfile(os.path.join(d, f"{name}-check{ext}")):
            os.remove(os.path.join(d, f"{name}-check{ext}"))
    if human and not a.no_check:
        progress.report(0.75, "checking it in motion")
        vrma_preview.quality_check(vrm, os.path.join(d, "voice-animations"), os.path.join(d, f"{name}-check"))
    progress.report(1.0)

    mib = os.path.getsize(vrm) / 2 ** 20
    print(f"\n== done in {time.time() - t0:.0f} s")
    print(f"  avatar:  {vrm}  ({mib:.1f} MiB)")
    mouth = "mouth=yes" in r.stdout
    print(f"  picture: {d}/{name}-vrm.png  (T-pose" + ("; mouth closed and open)" if mouth else ")"))
    if not mouth:
        print("  no mouth: Open WebUI will move the body to the speech instead")
    if mib > MAX_MIB:
        print(f"  warning: Open WebUI takes up to {MAX_MIB} MiB; re-make the model with a smaller --tex")
    if anims:
        print(f"  animations: {d}/voice-animations/")
        if anims.get("pack"):
            print("    (character pack clips, plus the hand-keyed ones it doesn't replace)")
        print("    states:   " + ", ".join(f"{s}: {f}" for s, f in anims["states"].items()))
        print("    gestures (name: description to paste):")
        for g in anims["gestures"]:
            print(f"      {g['name']}: {g['description']}")
    print("  Open WebUI: Workspace > Models > edit a model > Voice avatar > upload the .vrm"
          + (", then each state's clip and the gestures" if anims else ""))


if __name__ == "__main__":
    main()
