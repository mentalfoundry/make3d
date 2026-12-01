#!/usr/bin/env python3
"""Describe an image as a prompt for one of the other tools, with the vision chat model.

  annotate photo.png                          # a Text to 2D prompt that redraws the picture
  annotate knight.png --for 3d                # one object or character, as a 3D asset
  annotate actor.jpg --for character          # appearance only, for storyboard casts and <refs>
  annotate street.png --for video             # the scene, plus motion and sound to animate it
  annotate poster.png --for style             # only the look: medium, palette, line work, mood
  annotate scene.png --detail short --focus "only the woman on the left"

Prints the description. Uses the chat model the pipeline uses (CHAT_MODEL, MAKE3D_UNCENSORED).
"""
import argparse, os, re, sys

TOOLS = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, TOOLS)
import lemon  # noqa: E402

COMMON = ("Write it as a single prompt for a generative model: plain prose, present tense, no "
          "preamble such as 'This image shows', no lists, no markdown, no quotation marks. Describe "
          "only what is visible; don't guess names. Never name or identify a real person.")

TARGETS = {
    "2d": ("Describe this picture so an image generator can recreate it closely: the subject(s) and "
           "what they are doing, composition and framing (camera angle, distance, where things sit "
           "in the frame), setting and background, lighting, colour palette, and the medium or art "
           "style (photo, oil painting, anime, pixel art...)."),
    "3d": ("Describe the main object or character in this picture as a standalone 3D game asset: "
           "overall shape and proportions, materials and surface finish, colours, and distinctive "
           "details; for a character, their build, clothing, hair, armour and accessories. Leave out "
           "the background, lighting, camera and pose: the asset is built on its own, characters "
           "standing in a neutral pose."),
    "character": ("Describe only the appearance of the main character or person so an artist can "
                  "draw them the same way every time: apparent age range, build, face shape, skin "
                  "tone, hair (colour, length, style), eyes, facial hair, clothing with colours and "
                  "materials, accessories and distinctive marks. Do not mention the pose, stance, "
                  "arms, expression, background or lighting at all."),
    "video": ("Describe this picture as the opening frame of a short video clip: first the scene "
              "(who and what is where, setting, lighting, style), then one or two natural movements "
              "that could happen next (people, objects, camera), then the sounds you would hear, "
              "starting that part with 'Sound:'. Only sounds the scene would really make; no "
              "flowery or poetic language."),
    "style": ("Describe only the visual style of this picture, not its content: medium, rendering "
              "technique, line work, shading, colour palette, lighting style, texture, level of "
              "detail and mood, in generic terms (no artist or franchise names), so the style can "
              "be applied to a different subject. Don't mention the subject, objects or setting, "
              "and don't repeat words."),
}
DETAIL = {   # instruction, max tokens
    "short": ("Keep it to one or two sentences, about 30 words: only the essentials.", 160),
    "normal": ("Use about 60 to 100 words.", 400),
    "detailed": ("Be thorough: about 150 to 250 words, covering every important detail.", 900),
}
STYLE_DETAIL = {"short": "Keep it to one sentence of 10 to 15 words.",
                "normal": "Use about 30 to 50 words.", "detailed": "Use about 80 to 120 words."}


def question(target, detail, focus=""):
    length = STYLE_DETAIL[detail] if target == "style" else DETAIL[detail][0]
    if target == "video" and detail == "detailed":   # LTX follows prompts under ~200 words best
        length = "Be thorough but keep it to about 120 to 180 words."
    q = f"{TARGETS[target]} {length} {COMMON}"
    if focus:
        q += f" Concentrate on this and leave out the rest unless it matters: {focus.strip()}"
    return q


def clean(text):
    text = re.sub(r"[*_#`]+", "", text).strip()
    text = re.sub(r"\s*\n+\s*", " ", text)   # one prompt, not paragraphs
    text = re.sub(r"^(here is|here's)[^:]*:\s*", "", text, flags=re.I)
    return text.strip().strip('"“”').strip()


def annotate(image, target="2d", detail="normal", focus=""):
    q = question(target, detail, focus)
    for _ in range(3):   # the model now and then answers with nothing; asking again fixes it
        text = clean(lemon.describe_image(image, q, max_tokens=DETAIL[detail][1]))
        if len(text) > 10:
            return text
    sys.exit("the vision model returned an empty description three times; try again")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("image")
    ap.add_argument("--for", dest="target", choices=list(TARGETS), default="2d",
                    help="what the description is for (default 2d)")
    ap.add_argument("--detail", choices=list(DETAIL), default="normal")
    ap.add_argument("--focus", default="", help='what to concentrate on, e.g. "only the sword"')
    a = ap.parse_args()
    if not os.path.isfile(a.image):
        ap.error(f"{a.image}: no such file")
    print(annotate(a.image, a.target, a.detail, a.focus[:300]))


if __name__ == "__main__":
    main()
