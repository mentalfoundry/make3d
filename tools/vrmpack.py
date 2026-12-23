"""Shared VRM 1.0 pieces: read a GLB, map Mixamo-named bones to VRM's humanoid bones, write the
VRMC_vrm extension back into the GLB. Used by vrm_export.py (TRELLIS models) and human_vrm.py
(template humans). Plain Python, no Blender needed."""
import json, struct

MAX_BYTES = 25 * 1024 * 1024   # Open WebUI's avatar limit (utils/voice_avatar.py)

VRM_BONES = {"Hips": "hips", "Spine": "spine", "Spine1": "chest", "Spine2": "upperChest",
             "Neck": "neck", "Head": "head"}
for _side, _s in (("Left", "left"), ("Right", "right")):
    VRM_BONES.update({f"{_side}Shoulder": f"{_s}Shoulder", f"{_side}Arm": f"{_s}UpperArm",
                      f"{_side}ForeArm": f"{_s}LowerArm", f"{_side}Hand": f"{_s}Hand",
                      f"{_side}UpLeg": f"{_s}UpperLeg", f"{_side}Leg": f"{_s}LowerLeg",
                      f"{_side}Foot": f"{_s}Foot", f"{_side}ToeBase": f"{_s}Toes"})
    for _f, _parts in (("Thumb", ("Metacarpal", "Proximal", "Distal")),
                       ("Index", ("Proximal", "Intermediate", "Distal")),
                       ("Middle", ("Proximal", "Intermediate", "Distal")),
                       ("Ring", ("Proximal", "Intermediate", "Distal")),
                       ("Pinky", ("Proximal", "Intermediate", "Distal"))):
        _vf = "Little" if _f == "Pinky" else _f
        for _i, _p in enumerate(_parts):
            VRM_BONES[f"{_side}Hand{_f}{_i + 1}"] = f"{_s}{_vf}{_p}"

REQUIRED = ("hips", "spine", "head", "leftUpperArm", "leftLowerArm", "leftHand", "rightUpperArm",
            "rightLowerArm", "rightHand", "leftUpperLeg", "leftLowerLeg", "leftFoot",
            "rightUpperLeg", "rightLowerLeg", "rightFoot")


def read_glb(path):
    """(gltf json dict, binary chunk bytes)"""
    raw = open(path, "rb").read()
    jlen = struct.unpack_from("<I", raw, 12)[0]
    gl = json.loads(raw[20:20 + jlen])
    blen = struct.unpack_from("<I", raw, 20 + jlen)[0]
    return gl, raw[28 + jlen:28 + jlen + blen]


def humanoid(gl):
    """VRM humanBones for a GLB whose skeleton uses Mixamo names (no prefix). Raises
    ValueError when a bone VRM requires is missing."""
    node_of = {n.get("name"): i for i, n in enumerate(gl["nodes"])}
    human = {dst: {"node": node_of[src]} for src, dst in VRM_BONES.items() if src in node_of}
    # VRM needs a finger's earlier joints whenever it has a later one
    for s in ("left", "right"):
        for f, parts in (("Thumb", ("Metacarpal", "Proximal", "Distal")),) + tuple(
                (f, ("Proximal", "Intermediate", "Distal")) for f in ("Index", "Middle", "Ring", "Little")):
            names = [f"{s}{f}{p}" for p in parts]
            for i, n in enumerate(names):
                if n in human and not all(m in human for m in names[:i]):
                    del human[n]
    for req in REQUIRED:
        if req not in human:
            raise ValueError(f"exported skeleton has no {req} bone")
    return human


def meta(name, author):
    return {
        "name": name, "version": "1", "authors": [author],
        "licenseUrl": "https://vrm.dev/licenses/1.0/",
        "avatarPermission": "onlyAuthor", "allowExcessivelyViolentUsage": False,
        "allowExcessivelySexualUsage": False, "commercialUsage": "personalNonProfit",
        "allowPoliticalOrReligiousUsage": False, "allowAntisocialOrHateUsage": False,
        "creditNotation": "unnecessary", "allowRedistribution": False, "modification": "allowModification",
    }


def pack(gl, bin_chunk, vrm, generator="make3d"):
    """GLB bytes with the VRMC_vrm extension `vrm` added."""
    gl.setdefault("extensionsUsed", [])
    if "VRMC_vrm" not in gl["extensionsUsed"]:
        gl["extensionsUsed"].append("VRMC_vrm")
    gl.setdefault("extensions", {})["VRMC_vrm"] = vrm
    gl.setdefault("asset", {})["generator"] = generator + " + " + gl.get("asset", {}).get("generator", "")
    js = json.dumps(gl, separators=(",", ":")).encode()
    js += b" " * (-len(js) % 4)
    bin_chunk += b"\0" * (-len(bin_chunk) % 4)
    return (struct.pack("<3I", 0x46546C67, 2, 12 + 8 + len(js) + 8 + len(bin_chunk))
            + struct.pack("<2I", len(js), 0x4E4F534A) + js
            + struct.pack("<2I", len(bin_chunk), 0x004E4942) + bin_chunk)
