"""Looks for make3d / art3d concept images: `--style NAME` or `--style "any description"`.

The concept image decides the model's look: TRELLIS copies its shapes and colours. So a style
only changes how the concept is drawn. The lighting and background stay fixed (LIGHTING):
TRELLIS needs a plain background, and light or shadow drawn into the concept ends up baked
into the textures, where it fights the game engine's own lighting.

Each style has `look` (what the picture looks like) and `body`: whether the body keeps the
mannequin template's proportions ("same", realistic adult) or may follow the style ("style",
e.g. anime's longer legs, a cartoon's bigger head). The pose is always kept, since the rigger
needs it.
"""

LIGHTING = ("Flat even studio lighting, no cast shadows, no strong reflections or specular highlights. "
            "Plain flat white background, no text, no watermark.")

STYLES = {
    "game": dict(
        label="Game asset (default)", body="same",
        look="3D game asset concept, matte colours, clean readable shapes.",
        note="The original look: clean, smooth, slightly toy-like"),
    "realistic": dict(
        label="Realistic", body="same",
        look=("Photorealistic, like a photograph of a real person in a real costume, not a 3D render, "
              "not CGI, not a cartoon: natural human anatomy and proportions, a realistic face with "
              "natural skin tone variation and pores, real fabric weave and folds, worn leather, "
              "scratched metal, individual strands of hair."),
        note="Photo-real people, clothes and materials"),
    "anime": dict(
        label="Anime", body="style",
        look=("Japanese anime art style, like a cel-shaded 3D anime game character: large expressive "
              "anime eyes, small nose and mouth, smooth clean skin, crisp flat areas of colour with "
              "simple two-tone shading, clean dark outlines, stylised hair in sharp solid-colour "
              "clumps, slender anime proportions with long legs."),
        note="Cel-shaded anime game look"),
    "cartoon": dict(
        label="Cartoon", body="style",
        look=("Stylised 3D animated-film cartoon character: slightly exaggerated proportions with a "
              "bigger head and hands, big expressive eyes, rounded appealing shapes, soft clean "
              "colours, simple smooth materials."),
        note="Animated-film look, bigger head and eyes"),
    "painted": dict(
        label="Hand-painted", body="style",
        look=("Hand-painted stylised fantasy game art: chunky exaggerated shapes, big hands, boots and "
              "shoulders, painterly textures with visible brush strokes and painted-in highlights "
              "and edge wear, rich saturated colours."),
        note="Chunky shapes, painterly textures"),
}
DEFAULT = "game"
# "none": no look of its own, for when a style LoRA decides the look (the portal sends it then)
NONE = "none"

# Looks for pictures (makeimage, storyboard), which take a style as plain text: the portal's
# style menu offers these, and "Custom..." for anything else.
PICTURE = {
    "photo": ("Photo", "realistic photograph, natural light, 35mm"),
    "cinematic": ("Cinematic", "cinematic film still, dramatic lighting, shallow depth of field"),
    "painted": ("Hand-painted", "hand-painted fantasy art, visible brush strokes, rich colours"),
    "watercolour": ("Watercolour", "soft watercolour painting on textured paper"),
    "anime": ("Anime", "anime illustration, clean line art, cel shading"),
    "cartoon": ("Cartoon", "3D animated-film cartoon style, soft shapes, bright colours"),
    "pixel": ("Pixel art", "pixel art, limited palette, crisp pixels"),
    "comic": ("Comic book", "comic book art, bold ink outlines, halftone shading"),
}


def resolve(style):
    """(look sentence, keep the template's proportions?) for a style name or free text."""
    s = (style or DEFAULT).strip()
    if s.lower() == NONE:
        return "", True
    if s.lower() in STYLES:
        st = STYLES[s.lower()]
        return st["look"], st["body"] == "same"
    s = s.rstrip(".")
    return f"Art style: {s}.", False


def label(style):
    s = (style or DEFAULT).strip()
    if s.lower() == NONE:
        return "LoRA only"
    return STYLES[s.lower()]["label"] if s.lower() in STYLES else f'"{s}"'
