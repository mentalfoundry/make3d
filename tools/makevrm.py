#!/usr/bin/env python3
"""Rigged 3D character -> VRM voice avatar for Open WebUI voice calls.

Takes a character made by make3d or art3d (it needs the rig) and writes <name>.vrm:
the arms re-posed into the T-pose VRM players expect, a jaw that opens with the voice
(the "aa" expression), and the VRM humanoid bone map. Takes a few seconds.

Examples:
  makevrm knight                     # ~/3d/out/knight/knight.vrm
  makevrm ~/3d/out/knight --mouth 1.4   # open the jaw wider
  makevrm knight --no-mouth          # no lip sync (Open WebUI moves the body instead)

In Open WebUI: Workspace > Models > edit the model > Voice avatar > upload the .vrm.
The avatar shows in voice calls (Standard or Realtime call mode).
"""
import argparse, os, subprocess, sys, time

TOOLS = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, TOOLS)
import progress  # noqa: E402

HOME3D = os.path.dirname(TOOLS)
OUT = os.path.join(HOME3D, "out")
BLENDER = os.environ.get("BLENDER") or os.path.expanduser("~/apps/blender/blender")
MAX_MIB = 25   # Open WebUI's avatar limit


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model", help="model name in ~/3d/out, or its folder")
    ap.add_argument("--mouth", type=float, default=1.0,
                    help="how far the jaw opens, 0.3-2 (default 1: about 18 degrees at full voice)")
    ap.add_argument("--no-mouth", action="store_true", help="no jaw shape key")
    ap.add_argument("--author", default="make3d", help="author name stored in the VRM")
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
    cmd = [BLENDER, "-b", "--factory-startup", "--python-exit-code", "1",
           "--python", os.path.join(TOOLS, "vrm_export.py"), "--", d, "--name", name,
           "--mouth", str(a.mouth), "--author", a.author] + (["--no-mouth"] if a.no_mouth else [])
    r = subprocess.run(cmd, capture_output=True, text=True)
    for line in r.stdout.splitlines():
        if line.startswith(("[vrm", "VRM_DONE")):
            print("  " + line, flush=True)
    if r.returncode != 0:
        err = [l for l in (r.stdout + r.stderr).splitlines() if l.strip() and not l.startswith(("Fra:", "Blender"))]
        sys.exit("vrm_export.py failed:\n" + "\n".join(err[-25:]))
    progress.report(1.0)

    vrm = os.path.join(d, f"{name}.vrm")
    mib = os.path.getsize(vrm) / 2 ** 20
    print(f"\n== done in {time.time() - t0:.0f} s")
    print(f"  avatar:  {vrm}  ({mib:.1f} MiB)")
    mouth = "mouth=yes" in r.stdout
    print(f"  check:   {d}/{name}-vrm.png  (T-pose" + ("; mouth closed and open)" if mouth else ")"))
    if not mouth:
        print("  no mouth: Open WebUI will move the body to the speech instead")
    if mib > MAX_MIB:
        print(f"  warning: Open WebUI takes up to {MAX_MIB} MiB; re-make the model with a smaller --tex")
    print("  Open WebUI: Workspace > Models > edit a model > Voice avatar > upload the .vrm")


if __name__ == "__main__":
    main()
