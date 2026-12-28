#!/usr/bin/env python3
"""Read a character picture into a body spec for human_build.py (the template-human path).

Run with the 3d venv (MediaPipe, OpenCV, PIL):
  ~/3d/venv/bin/python human_spec.py CONCEPT.png OUT.json [--desc "what the character is"]

The vision model reads sex, age, build, height, ancestry, hair and the outfit; the skin and iris
colours are measured from the picture where the face landmarker finds the face. The result is
plain JSON (see SPEC below) that human_build.py turns into a MakeHuman body: it can be edited
by hand before building.
"""
import argparse, json, os, sys

TOOLS = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, TOOLS)

# The MakeHuman CC0 system assets human_build.py can dress a body in (data/ of the MPFB add-on).
OUTFITS = {
    "female_casualsuit01": "fitted t-shirt and long jeans",
    "female_casualsuit02": "fitted t-shirt and denim shorts",
    "female_elegantsuit01": "long-sleeved blouse and knee-length pencil skirt (office wear)",
    "female_sportsuit01": "cropped sports top and leggings",
    "male_casualsuit01": "long-sleeved button-up denim shirt and jeans",
    "male_casualsuit02": "long-sleeved t-shirt and jeans",
    "male_casualsuit03": "long-sleeved button-up shirt and jeans",
    "male_casualsuit04": "t-shirt and jeans",
    "male_casualsuit05": "padded jacket over a shirt, and jeans",
    "male_casualsuit06": "plain t-shirt and jeans",
    "male_elegantsuit01": "dark business suit with shirt and tie",
    "male_worksuit01": "t-shirt and denim work overalls",
}
SHOES = {
    "shoes01": "brown leather shoes", "shoes02": "worn sneakers", "shoes03": "black boots",
    "shoes04": "black dress shoes", "shoes05": "white sneakers", "shoes06": "blue sneakers",
}
HAIR = ["afro01", "bob01", "bob02", "braid01", "long01", "ponytail01", "short01", "short02",
        "short03", "short04"]
EYES = ["brown", "brownlight", "blue", "bluegreen", "deepblue", "green", "grey", "ice", "lightblue"]

ASK = """You are setting up a 3D human body to match the character in this picture{desc}.
Answer with one JSON object only, no other text:
{{"species": "human"|"elf"|"orc"|"goblin"|"dwarf"|"troll"|"other humanoid" (fantasy art counts: a short,
   stocky, heavily bearded fantasy figure is a dwarf; green or grey skin with a heavy jaw is an orc or goblin),
 "ears": "round"|"pointed"|"long pointed", "tusks": true|false,
 "beard": null or {{"length": "stubble"|"short"|"long", "color": "#rrggbb"}},
 "sex": "female"|"male", "age_years": number, "build": "slim"|"average"|"athletic"|"muscular"|"heavy",
 "height": "short"|"average"|"tall",
 "ancestry": {{"european": 0-1, "african": 0-1, "east_asian": 0-1}} (sums to 1),
 "bust": "small"|"medium"|"large" (female only, else "medium"),
 "hair": {{"length": "bald"|"buzz"|"short"|"chin"|"shoulder"|"long",
           "style": "straight"|"wavy"|"curly"|"afro"|"ponytail"|"braid"|"bun",
           "fringe": true|false, "color": "#rrggbb"}},
 "eyes_color": "#rrggbb", "skin_color": "#rrggbb", "brows": "thin"|"medium"|"thick",
 "glasses": null or {{"shape": "rectangular"|"round"|"oval"|"cat-eye"|"aviator", "frame": "thin metal"|"thick plastic", "color": "#rrggbb"}},
 "outfit": "one short sentence describing the clothes",
 "closest_outfit": one of {outfits},
 "closest_shoes": one of {shoes}}}
Outfits: {outfit_list}
Shoes: {shoe_list}"""


def age_macro(years):
    """MakeHuman's age slider: 0 = 1 year, 0.1875 = 11, 0.5 = 25, 1 = 90."""
    y = max(1.0, min(90.0, float(years)))
    if y <= 11:
        return (y - 1) / 10 * 0.1875
    if y <= 25:
        return 0.1875 + (y - 11) / 14 * 0.3125
    return 0.5 + (y - 25) / 65 * 0.5


BUILD = {"slim": (0.45, 0.3), "average": (0.5, 0.5), "athletic": (0.72, 0.42),
         "muscular": (0.92, 0.55), "heavy": (0.45, 0.85)}   # (muscle, weight)


# Humanoid species: the template body pushed further (MakeHuman sliders, applied before the
# face fit, so the skeleton follows), plus what the vision model says about the ears.
SPECIES = {
    "dwarf": {"pheno": {"height": 0.0, "proportions": 0.15},
              "targets": {"upperlegs-height-decr": 0.9, "lowerlegs-height-decr": 0.9,
                          "measure-upperarm-length-decr": 0.4, "measure-lowerarm-length-decr": 0.5,
                          "torso-scale-horiz-incr": 0.5, "measure-shoulder-dist-incr": 0.6,
                          "torso-scale-depth-incr": 0.4, "neck-scale-vert-decr": 0.7,
                          "head-scale-horiz-incr": 0.3, "head-scale-vert-incr": 0.2,
                          "nose-scale-horiz-incr": 0.5, "nose-volume-incr": 0.6}},
    "orc": {"pheno": {"height": 0.85, "muscle": 1.0},
            "targets": {"chin-width-incr": 0.8, "chin-bones-incr": 0.8, "forehead-trans-forward": 0.6,
                        "eyebrows-trans-forward": 0.8, "nose-scale-horiz-incr": 0.6, "nose-flaring-incr": 0.8,
                        "mouth-scale-horiz-incr": 0.3, "measure-neck-circ-incr": 0.8, "neck-scale-horiz-incr": 0.8,
                        "torso-vshape-incr": 0.6, "measure-shoulder-dist-incr": 0.6,
                        "head-square": 0.6}},
    "troll": {"pheno": {"height": 1.0, "muscle": 0.9, "weight": 0.8},
              "targets": {"chin-width-incr": 1.0, "chin-prominent-incr": 0.8, "eyebrows-trans-forward": 1.0,
                          "nose-scale-vert-incr": 0.8, "nose-volume-incr": 1.0, "measure-neck-circ-incr": 1.0,
                          "measure-upperarm-length-incr": 0.6, "measure-lowerarm-length-incr": 0.6,
                          "head-scale-horiz-incr": 0.3}},
    "goblin": {"pheno": {"height": 0.1},
               "targets": {"nose-scale-vert-incr": 0.6, "nose-point-down": 0.5, "chin-prominent-incr": 0.5,
                           "head-scale-horiz-incr": 0.3, "mouth-scale-horiz-incr": 0.4,
                           "measure-upperarm-length-incr": 0.3, "measure-lowerarm-length-incr": 0.4}},
    "elf": {"pheno": {"proportions": 1.0, "height": 0.7},
            "targets": {"chin-triangle": 0.4, "head-oval": 0.4}},
}
EARS = {"pointed": {"ear-shape-pointed": 1.0, "ear-scale-vert-incr": 0.4},
        "long pointed": {"ear-shape-pointed": 1.0, "ear-scale-vert-incr": 1.0, "ear-scale-incr": 0.6,
                         "ear-rot-backward": 0.4, "ear-wing-incr": 0.5}}
DEFAULT_EARS = {"elf": "long pointed", "goblin": "long pointed", "orc": "pointed", "troll": "pointed"}


def species_targets(r):
    """(phenotype overrides, [{target, value}]) for the species and ears the vision model saw."""
    sp = SPECIES.get(r.get("species"), {})
    t = dict(sp.get("targets", {}))
    ears = r.get("ears") if r.get("ears") in EARS else DEFAULT_EARS.get(r.get("species"))
    for k, v in EARS.get(ears, {}).items():
        t["l-" + k] = t["r-" + k] = v
    return sp.get("pheno", {}), [{"target": k, "value": v} for k, v in t.items()]


def phenotype(r):
    male = r.get("sex") == "male"
    muscle, weight = BUILD.get(r.get("build"), BUILD["average"])
    anc = r.get("ancestry") or {}
    race = {"caucasian": float(anc.get("european", 0)), "african": float(anc.get("african", 0)),
            "asian": float(anc.get("east_asian", 0))}
    tot = sum(race.values()) or 1
    race = {k: round(v / tot, 3) for k, v in race.items()} if sum(race.values()) else \
        {"caucasian": 0.34, "african": 0.33, "asian": 0.33}
    return {"gender": 1.0 if male else 0.0, "age": round(age_macro(r.get("age_years", 25)), 3),
            "muscle": muscle, "weight": weight,
            "height": {"short": 0.3, "average": 0.5, "tall": 0.7}.get(r.get("height"), 0.5),
            "proportions": 0.65,
            "cupsize": 0.5 if male else {"small": 0.3, "medium": 0.5, "large": 0.75}.get(r.get("bust"), 0.5),
            "firmness": 0.5, "race": race}


def skin_asset(r):
    y = float(r.get("age_years", 25))
    age = "young" if y < 35 else "middleage" if y < 60 else "old"
    anc = r.get("ancestry") or {}
    top = max(("european", "african", "east_asian"), key=lambda k: float(anc.get(k, 0)))
    race = {"european": "caucasian", "african": "african", "east_asian": "asian"}[top]
    return f"{age}_{race}_{'male' if r.get('sex') == 'male' else 'female'}"


def hair_asset(r):
    h = r.get("hair") or {}
    length, style, fringe = h.get("length"), h.get("style"), bool(h.get("fringe"))
    male = r.get("sex") == "male"
    if length == "bald":
        return None
    if style == "afro":
        return "afro01"
    if style == "braid":
        return "braid01"
    if style in ("ponytail", "bun"):
        return "ponytail01"
    if length in ("long", "shoulder"):
        return "long01"
    if length == "chin":
        return "bob02" if fringe else "bob01"
    if length == "buzz":
        return "short04" if male else "short03"
    return ("short02" if male else "short03") if length == "short" else "short02"


def hexrgb(h, default=(0.5, 0.5, 0.5)):
    try:
        h = str(h).lstrip("#")
        return tuple(int(h[i:i + 2], 16) / 255 for i in (0, 2, 4))
    except (ValueError, TypeError):
        return default


def rgbhex(c):
    return "#" + "".join(f"{max(0, min(255, round(v * 255))):02x}" for v in c)


def eyes_asset(rgb):
    """The MakeHuman eye texture nearest in colour (the iris is recoloured to rgb anyway)."""
    ref = {"brown": (0.33, 0.18, 0.09), "brownlight": (0.55, 0.38, 0.2), "blue": (0.3, 0.45, 0.7),
           "bluegreen": (0.3, 0.5, 0.5), "deepblue": (0.15, 0.25, 0.55), "green": (0.32, 0.48, 0.28),
           "grey": (0.5, 0.52, 0.55), "ice": (0.7, 0.8, 0.85), "lightblue": (0.5, 0.65, 0.85)}
    return min(ref, key=lambda k: sum((a - b) ** 2 for a, b in zip(ref[k], rgb)))


def sample_colours(path):
    """Skin, iris and hair colour measured on the picture (sRGB 0-1), or None for each."""
    import cv2
    import numpy as np
    from face_warp import landmarks
    lm = landmarks(path)
    if not lm:
        return None, None, None
    img = cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2RGB).astype(np.float32) / 255
    H, W = img.shape[:2]
    P = np.array([(u * W, v * H) for u, v in lm])
    face_w = np.ptp(P[[234, 454], 0])

    def patch(i, r):
        x, y = P[i]
        r = max(2, int(r))
        return img[max(0, int(y) - r):int(y) + r, max(0, int(x) - r):int(x) + r].reshape(-1, 3)

    # cheeks and forehead; the median ignores a stray highlight or strand
    skin = np.concatenate([patch(i, face_w * 0.05) for i in (50, 280, 151)])
    if len(skin):   # the mid-tones: highlights (strong in stylised art) and shadow aren't the skin's colour
        lum = skin.mean(1)
        mid = (lum >= np.percentile(lum, 25)) & (lum <= np.percentile(lum, 60))
        skin = np.median(skin[mid] if mid.sum() > 10 else skin, 0)
    else:
        skin = None
    iris = None
    if len(P) >= 478:
        cols = []
        for c, edge in ((468, 469), (473, 474)):
            cx, cy = P[c]
            r = np.hypot(*(P[edge] - P[c]))
            if r < 1.5:
                continue
            yy, xx = np.mgrid[int(cy - r):int(cy + r) + 1, int(cx - r):int(cx + r) + 1]
            d = np.hypot(xx - cx, yy - cy) / r
            # (beside and below the pupil: above it are the lid, its shadow and the lashes)
            ok = (d > 0.45) & (d < 0.85) & (yy > cy - 0.1 * r) & (yy < cy + 0.7 * r)
            ok &= (yy >= 0) & (yy < H) & (xx >= 0) & (xx < W)
            px = img[yy[ok], xx[ok]]
            if len(px):
                lum = px.mean(1)
                px = px[(lum > np.percentile(lum, 15)) & (lum < np.percentile(lum, 85))]   # no pupil, no glint
                cols.append(px)
        if cols:
            iris = np.median(np.concatenate(cols), 0)
    # hair: above the forehead and beside the cheeks, minus the background and the skin
    fh = np.hypot(*(P[152] - P[10]))
    border = np.concatenate([img[0], img[-1], img[:, 0], img[:, -1]])
    bg = np.median(border, 0)
    # (only above the forehead: beside the face are ears, collars and background; and the
    # background test is tight, since grey or blonde hair is close to a white backdrop)
    boxes = [(P[10][0] - 0.3 * face_w, P[10][1] - 0.45 * fh, P[10][0] + 0.3 * face_w, P[10][1] - 0.05 * fh),
             # beside the face, below the ears: long hair's lengths (ears and neck are skin)
             (P[234][0] - 0.3 * face_w, P[152][1] - 0.3 * fh, P[234][0] - 0.06 * face_w, P[152][1] + 0.2 * fh),
             (P[454][0] + 0.06 * face_w, P[152][1] - 0.3 * fh, P[454][0] + 0.3 * face_w, P[152][1] + 0.2 * fh)]
    brow = np.median(patch(151, face_w * 0.06), 0)   # the forehead's own colour
    px = []
    for x0, y0, x1, y1 in boxes:
        x0, x1 = int(max(0, x0)), int(min(W, x1))
        y0, y1 = int(max(0, y0)), int(min(H, y1))
        if x1 > x0 and y1 > y0:
            px.append(img[y0:y1, x0:x1].reshape(-1, 3))
    hair = None
    if px:
        px = np.concatenate(px)
        keep = np.linalg.norm(px - bg, axis=1) > 0.06
        if skin is not None:
            keep &= np.linalg.norm(px - skin, axis=1) > 0.15
        keep &= np.linalg.norm(px - brow, axis=1) > 0.15
        if keep.sum() > 200:
            # the hair's own colour is in its lit strands, not the shadows between them
            hp = px[keep]
            lum = hp.mean(1)
            lit = (lum >= np.percentile(lum, 50)) & (lum <= np.percentile(lum, 92))
            hair = np.median(hp[lit], 0)
            if hair.max() - hair.min() < 0.12 * max(hair.max(), 1e-3) + 0.04 and hair.mean() > 0.4:
                hair = np.full(3, hair.mean())   # grey or white hair: no tint (dark hair keeps its own)
    return (tuple(float(v) for v in skin) if skin is not None else None,
            tuple(float(v) for v in iris) if iris is not None else None,
            tuple(float(v) for v in hair) if hair is not None else None)


PORTRAIT = ("A sharp, high-resolution, detailed restoration of this exact photo. Keep "
            "everything the same: the same person, face, expression, hair, skin tone, lighting, "
            "framing and background. Only add fine natural detail: crisp eyes, eyelashes, "
            "eyebrows, lips and skin texture.")


NO_GLASSES = (" The person is not wearing glasses here: show the bare eyes, eyelids and "
              "eyebrows clearly, with no glasses, frames or marks from them.")


def face_portrait(path, out, seed=7, glasses=False, species=None, read=None):
    """A large, front-on, evenly lit picture of the character's face, redrawn by Flux from the
    concept: full-body concepts give the face ~100 pixels, too few to fit or paint from.
    Returns out, or None when no face was found."""
    import cv2
    import numpy as np
    import lemon
    from face_warp import landmarks
    lm = landmarks(path)
    if not lm:
        return None
    img = cv2.imread(path)
    H, W = img.shape[:2]
    P = np.array([(u * W, v * H) for u, v in lm])
    cx, cy = P[:, 0].mean(), P[:, 1].mean()
    r = max(np.ptp(P[:, 0]), np.ptp(P[:, 1])) * 1.0
    x0, y0 = int(max(0, cx - r)), int(max(0, cy - r * 1.1))
    x1, y1 = int(min(W, cx + r)), int(min(H, cy + r * 0.9))
    crop = cv2.resize(img[y0:y1, x0:x1], (768, int(768 * (y1 - y0) / max(1, x1 - x0))),
                      interpolation=cv2.INTER_CUBIC)
    tmp = out + ".crop.png"
    cv2.imwrite(tmp, crop)
    try:
        # glasses are made as a 3D accessory; painted on, they'd be flat and bend with the face
        # name only what's there: a list of possible features gets them drawn in
        r = read or {}
        feats = ["its exact skin colour", "nose", "brow"]
        if r.get("ears") in ("pointed", "long pointed"):
            feats.append(f"{r['ears']} ears")
        if r.get("tusks"):
            feats.append("tusks")
        if r.get("beard"):
            feats.append("beard")
        keep = (f" This is a fantasy {species}, not a human: keep {', '.join(feats)} exactly."
                if species and species != "human" else " Keep the exact skin colour.")
        # a stylised or bearded face can leave the landmarker unsure: try a few draws
        for k in range(3):
            png = lemon.edit_image(PORTRAIT + keep + (NO_GLASSES if glasses else ""), [tmp], size="1024x1024",
                                   seed=seed + 101 * k)[0]
            with open(out, "wb") as f:
                f.write(png)
            if landmarks(out):
                return os.path.abspath(out)
    finally:
        os.remove(tmp)
    return None


def front_photo(path, out, tone=None):
    """A real photo of the face from the front, made ready to fit to and paint from: level, cropped
    to the head and enlarged. Not redrawn: Flux gives a person other brows, eyes and age. tone: the
    skin colour to bring it to (a flash or a sunset tints the skin, the lips and the eyes alike). Returns
    {"front": out, "eyes_color": ..., "eyes": ...}; raises ValueError when it won't do."""
    import cv2
    import numpy as np
    from face_warp import landmarks
    from PIL import Image, ImageOps
    img = cv2.cvtColor(np.array(ImageOps.exif_transpose(Image.open(path)).convert("RGB")), cv2.COLOR_RGB2BGR)
    tmp = out + ".tmp.png"
    cv2.imwrite(tmp, img)
    try:
        lm = landmarks(tmp)
        if not lm:
            raise ValueError("no face found in the front photo")
        P = np.array(lm) * (img.shape[1], img.shape[0])
        a, b = (P[33] + P[133]) / 2, (P[263] + P[362]) / 2
        apart = float(np.hypot(*(b - a)))
        if apart < 60:
            raise ValueError(f"the face in the front photo is too small ({apart:.0f} pixels between the eyes; 100 or more is good)")
        l, r = np.hypot(*(P[1] - P[234])), np.hypot(*(P[1] - P[454]))
        if abs(l - r) / (l + r) > 0.22:
            raise ValueError("the face in the front photo is turned to the side: use one that looks at the camera")
        k = max(1.0, 420 / apart)                       # (between the eyes: what the face texture has)
        M = cv2.getRotationMatrix2D(tuple(map(float, P[1])), float(np.degrees(np.arctan2(b[1] - a[1], b[0] - a[0]))), k)
        size = int(3.6 * apart * k)
        M[:, 2] += size / 2 - P[1]
        img = cv2.warpAffine(img, M, (size, size), flags=cv2.INTER_CUBIC if k > 1 else cv2.INTER_AREA,
                             borderMode=cv2.BORDER_REPLICATE)
        if k > 1.5:                                     # the squares of a small JPEG, smoothed; edges stay
            img = cv2.bilateralFilter(img, 0, 9, 1.2 * k)
        cv2.imwrite(out, img)
        skin, iris, _ = sample_colours(out)
        if tone is not None and skin:
            from face_warp import lin, srgb8
            gain = np.clip(lin(np.array(tone) * 255) / np.maximum(lin(np.array(skin) * 255), 1e-3), 0.6, 1.6)
            cv2.imwrite(out, srgb8(lin(img) * gain[::-1]).round().astype(np.uint8))
            iris = sample_colours(out)[1]
        # against the white of the eye, which the light tints as well
        P = np.array(landmarks(out)) * size
        seen, whites = cv2.imread(out)[..., ::-1] / 255.0, []
        for c, edge, corners in ((468, 469, (33, 133)), (473, 474, (263, 362))):
            r = np.hypot(*(P[edge] - P[c]))
            for q in corners:
                x, y = P[c] + (P[q] - P[c]) * (0.5 + 0.55 * r / max(np.hypot(*(P[q] - P[c])), 1))
                j = max(2, int(r * 0.12))
                whites.append(np.median(seen[int(y) - j:int(y) + j + 1, int(x) - j:int(x) + j + 1].reshape(-1, 3), 0))
        white = max(whites, key=lambda v: v.mean())
        if iris and white.mean() > 0.45:
            iris = tuple(np.clip(np.array(iris) * np.clip(white.mean() / white, 0.75, 1.35), 0, 1))
    finally:
        os.remove(tmp)
    res = {"front": os.path.abspath(out)}
    if iris and sum(iris) / 3 <= 0.62:
        res.update(eyes_color=rgbhex(iris), eyes=eyes_asset(iris))
    return res


def read_picture(path, desc=None):
    import lemon
    q = ASK.format(desc=f" ({desc})" if desc else "",
                   outfits="|".join(f'"{k}"' for k in OUTFITS), shoes="|".join(f'"{k}"' for k in SHOES),
                   outfit_list="; ".join(f"{k}: {v}" for k, v in OUTFITS.items()),
                   shoe_list="; ".join(f"{k}: {v}" for k, v in SHOES.items()))
    txt = lemon.describe_image(path, q, max_tokens=700)
    try:
        return json.loads(txt[txt.index("{"):txt.rindex("}") + 1])
    except ValueError:
        raise RuntimeError(f"the vision model didn't return JSON: {txt[:400]}") from None


def hair_colour(measured, guessed):
    """The measured hair colour, unless it's dark and colourless (photos flatten dark brown to
    grey): then the vision model's guess, which keeps the hue."""
    if measured is None:
        return guessed or "#3b2a1e"
    lo, hi = min(measured), max(measured)
    if sum(measured) / 3 < 0.4 and hi - lo < 0.06 and guessed:
        return guessed
    return rgbhex(measured)


def glasses_spec(g):
    """The vision model's glasses answer -> {shape, frame, color} or None."""
    if not g:
        return None
    if not isinstance(g, dict):
        g = {}
    shape = g.get("shape") if g.get("shape") in ("rectangular", "round", "oval", "cat-eye", "aviator") else "rectangular"
    frame = "thin metal" if "metal" in str(g.get("frame", "")) else "thick plastic"
    return {"shape": shape, "frame": frame, "color": rgbhex(hexrgb(g.get("color"), (0.08, 0.08, 0.08)))}


def make_spec(path, desc=None, face=None):
    """face: where to write the face portrait (default: next to the spec); False for none."""
    r = read_picture(path, desc)
    portrait = None
    if face is not False:
        try:
            portrait = face_portrait(path, face, glasses=bool(r.get("glasses")), species=r.get("species"), read=r)
        except Exception as e:   # Flux not running etc.: fit and paint from the concept itself
            print(f"face portrait failed ({e}); using the concept's face", file=sys.stderr)
    skin_rgb, iris_rgb, hair_rgb = sample_colours(portrait or path)
    if portrait and not all((skin_rgb, iris_rgb, hair_rgb)):
        s2 = sample_colours(path)
        skin_rgb, iris_rgb, hair_rgb = skin_rgb or s2[0], iris_rgb or s2[1], hair_rgb or s2[2]
    skin_rgb = skin_rgb or hexrgb(r.get("skin_color"), (0.85, 0.68, 0.58))
    iris_rgb = iris_rgb or hexrgb(r.get("eyes_color"), (0.3, 0.2, 0.12))
    if sum(iris_rgb) / 3 > 0.55:   # a highlight or the white of the eye, not an iris
        iris_rgb = hexrgb(r.get("eyes_color"), (0.3, 0.2, 0.12))
    male = r.get("sex") == "male"
    outfit = r.get("closest_outfit") if r.get("closest_outfit") in OUTFITS else \
        ("male_casualsuit04" if male else "female_casualsuit01")
    shoes = r.get("closest_shoes") if r.get("closest_shoes") in SHOES else "shoes05"
    hair = hair_asset(r)
    return {
        "version": 1,
        "concept": os.path.abspath(path),
        "read": r,
        "phenotype": {**phenotype(r), **species_targets(r)[0]},
        "species": r.get("species") or "human",
        "targets": species_targets(r)[1],   # extra MakeHuman sliders (species, ears)
        "tusks": bool(r.get("tusks")),
        "beard": r.get("beard") or None,
        "skin": skin_asset(r),
        "skin_color": rgbhex(skin_rgb),
        "eyes": eyes_asset(iris_rgb),
        "eyes_color": rgbhex(iris_rgb),
        "hair": hair,
        "hair_color": hair_colour(hair_rgb, (r.get("hair") or {}).get("color")) if hair else "#3b2a1e",
        "eyebrows": {"thin": "eyebrow003", "thick": "eyebrow002"}.get(r.get("brows"), "eyebrow001"),
        "eyelashes": "eyelashes01",   # subtle: the painted face brings its own lashes
        "clothes": [outfit, shoes],
        "library_clothes": [outfit, shoes],   # what --outfit library goes back to
        "fit_face": True,
        "paint_face": True,
        "glasses": glasses_spec(r.get("glasses")),   # a 3D accessory (human_build.make_glasses)
        "face": portrait,   # what the face is fitted to and painted from (else the concept)
    }


def choose_clothes(desc, male=False):
    """[outfit, shoes] from the asset library for a text description of an outfit (a pack
    look), picked by the chat model."""
    import lemon
    q = ("Pick the closest outfit and shoes from these lists for: " + desc.strip() + "\n"
         "Outfits: " + "; ".join(f"{k}: {v}" for k, v in OUTFITS.items()) + "\n"
         "Shoes: " + "; ".join(f"{k}: {v}" for k, v in SHOES.items()) + "\n"
         'Answer with JSON only: {"outfit": "<key>", "shoes": "<key>"}')
    try:
        j = lemon.chat_json(q, max_tokens=100, temperature=0.2)
    except RuntimeError:
        j = {}
    outfit = j.get("outfit") if j.get("outfit") in OUTFITS else ("male_casualsuit04" if male else "female_casualsuit01")
    shoes = j.get("shoes") if j.get("shoes") in SHOES else "shoes05"
    return [outfit, shoes]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("concept")
    ap.add_argument("out")
    ap.add_argument("--desc", help="what the character is, to help the vision model")
    ap.add_argument("--face", help="where to write the face portrait (default: OUT's folder/face.png)")
    ap.add_argument("--no-face", action="store_true", help="fit and paint from the concept's own face")
    ap.add_argument("--front", action="store_true",
                    help="CONCEPT is a real photo of the face from the front: add it to the spec OUT that's there")
    a = ap.parse_args()
    if a.front:
        with open(a.out) as f:
            spec = json.load(f)
        try:
            spec.update(front_photo(a.concept, os.path.join(os.path.dirname(os.path.abspath(a.out)), "front.png"),
                                    hexrgb(spec.get("skin_color"), None)))
        except (ValueError, OSError) as e:
            sys.exit(str(e))
        with open(a.out, "w") as f:
            json.dump(spec, f, indent=2)
        print(f"front photo: the face is fitted to it and painted from it; eyes {spec['eyes_color']}")
        return
    face = False if a.no_face else (a.face or os.path.join(os.path.dirname(os.path.abspath(a.out)), "face.png"))
    spec = make_spec(a.concept, a.desc, face)
    with open(a.out, "w") as f:
        json.dump(spec, f, indent=2)
    r = spec["read"]
    print(f"{r.get('sex')}, {r.get('age_years')}, {r.get('build')}, {r.get('height')}; hair {spec['hair']} "
          f"{spec['hair_color']}; eyes {spec['eyes_color']}; skin {spec['skin']} {spec['skin_color']}; "
          f"wearing {', '.join(spec['clothes'])}")


if __name__ == "__main__":
    main()
