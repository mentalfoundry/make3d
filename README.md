# Offline game asset pipeline

Text description or your own art → concept image (Flux) → 3D model (TRELLIS.2) →
game-ready, rigged files (Blender). Plus short videos with sound (LTX-2.3), music and
sound effects. Everything runs locally against a
[Lemonade](https://github.com/lemonade-sdk/lemonade) server.

## Development hardware

Developed and tested on one machine only:

| | |
|---|---|
| Laptop | ASUS ProArt PX13 GoPro Edition (HN7306EAC) |
| CPU / GPU | AMD Ryzen AI MAX+ 395 with Radeon 8060S (Strix Halo), Vulkan |
| Memory | 128 GB unified: BIOS gives 96 GB to the GPU, ~30 GB to the system |
| OS | Fedora 45 (kernel 7.3) |
| Software | Lemonade 2026.47.1, Blender 5.2.4 LTS (portable) |

Lemonade and the pipeline ran on the same laptop. Smaller machines haven't been tried,
so minimum requirements are unknown.

## Requirements

**Pipeline machine** (runs `make3d`):
- Linux x86-64 with a desktop graphics stack: Blender renders on the GPU (views for the
  rigger and previews), so a headless server without a GPU won't work. macOS and Windows
  aren't supported.
- `git`, `curl`, `tar`, `xz`, `sha256sum`, Python 3.8+ (`setup.sh` checks they're installed).
- ~2 GB disk (Blender ~1 GB, Python packages ~0.6 GB) plus your results (~50 MB per model).

**Lemonade server** (can be the same machine):
- A GPU with Vulkan support and enough memory for Flux and TRELLIS together.
- ~16 GB of free system RAM for TRELLIS (see the memory note in [docs/lemonade.md](docs/lemonade.md)).
- ~25 GB disk for the models (~47 GB with the optional Qwen model for `art3d`).

**Video and sound** (optional): ~26 GB more disk and ~25 GB free GPU memory for
`makevideo` (runs on the pipeline machine, not through Lemonade); ~17 GB on the Lemonade
server for `makesound`'s music and sound-effect models.

**Licences:** the models have their own licences, separate from this repo's code. Check
them before shipping generated assets in a commercial game, especially
[LTX-2.3](https://huggingface.co/Lightricks/LTX-2.3), [Gemma](https://ai.google.dev/gemma/terms)
and each Lemonade model's page.

## Setup

1. **Lemonade:** install it, download the models and set an API key:
   [docs/lemonade.md](docs/lemonade.md). Skip if you already have a server.
2. **This repo:**
   ```sh
   git clone https://github.com/mentalfoundry/make3d.git ~/3d
   cd ~/3d && ./setup.sh
   ```
   `setup.sh` downloads portable Blender 5.2.4 to `~/apps` (checksum verified; or set
   `BLENDER=/path/to/blender` to use your own 5.2), checks Blender starts, builds `venv/`
   from Blender's Python, installs `requirements.txt`, downloads the MediaPipe pose models
   into `models/` and links `make3d` and `art3d` into `~/.local/bin`. Safe to re-run.
3. **Connect to Lemonade** if it's on another machine or uses a key:
   ```sh
   export LEMONADE_URL=http://<server>:13305/api/v1     # remote server only; add to ~/.bashrc
   printf '%s' '<key>' > ~/.config/lemonade/api-key      # if the server has a key
   ```
   Re-run `./setup.sh`: its last step lists each model as `ok` or `MISSING`.
4. **PATH:** if setup says `~/.local/bin` isn't on your PATH, add
   `export PATH="$HOME/.local/bin:$PATH"` to `~/.bashrc` and open a new terminal.
5. **First test** (~7 minutes; the first run also loads the models):
   ```sh
   make3d "a wooden treasure chest with iron bands" --prop
   ```
   It should end with `== done` and a `preview.png` in `~/3d/out/a-wooden-treasure-chest-with-iron-bands/`.

Not in git: `out/` (your results), `venv/`, `models/`, `tests/`.

## Quick start

```sh
make3d "a knight in silver plate armour with a blue tabard"
make3d "a stocky goblin in ragged leather" --template a-pose-stocky
make3d "a sorceress in a long purple robe" --template a-pose-female
make3d "a wooden treasure chest with iron bands" --prop
```

Results go to `out/<name>/` in the repo folder (`~/3d/out/<name>/`):

| File | What it is |
|---|---|
| `concept.png` | The Flux concept image TRELLIS worked from |
| `raw.glb` | TRELLIS output (≈290k triangles, not game-ready) |
| `<name>.glb` / `.fbx` | Final model: 30k triangles, 2048 textures, rigged (characters) |
| `<name>.blend` | Same, for editing in Blender |
| `unrigged/` | Game-ready but without a skeleton, plus the texture PNGs |
| `preview.png` | Front, ¾, side and back renders |
| `<name>-joints.png` | Where the rigger found the joints (for checking) |

### Asset presets: `--preset`

Pick what kind of asset it is and the triangle budget, texture size, TRELLIS detail and
height follow. Anything you set yourself (`--tris`, `--tex`, `--resolution`, `--height`,
`--template`) overrides the preset.

```sh
make3d "an old fisherman with a pipe" --preset npc
make3d "a stone watchtower with a wooden roof" --preset structure-complex
make3d "a hero knight" --preset hero --tex 2048      # preset, but smaller textures
```

| Preset | For | Triangles | Texture | TRELLIS | Height | Rig |
|---|---|---|---|---|---|---|
| `hero` | Player character, close-ups | 60,000 | 2048 | 1024 | 1.8 m | yes |
| `side` | Companions, named characters | 30,000 | 2048 | 1024 | 1.8 m | yes |
| `npc` | Townsfolk, guards, crowds | 12,000 | 1024 | 1024 | 1.8 m | yes |
| `monster` | Humanoid monsters (orcs, trolls) | 40,000 | 2048 | 1024 | 2.2 m, stocky template | yes |
| `creature` | Non-humanoid beasts, dragons | 30,000 | 2048 | 1024 | 1.5 m | no |
| `prop-simple` | Cups, books, rocks, crates | 1,500 | 512 | 512 | 0.5 m | no |
| `prop-complex` | Hero weapons, detailed furniture | 10,000 | 2048 | 1024 | 1.0 m | no |
| `structure-simple` | Huts, walls, wells, stalls | 6,000 | 2048 | 1024 | 4 m | no |
| `structure-complex` | Towers, temples, gates | 40,000 | 2048 | 1024 | 10 m | no |

No preset means 30,000 triangles and 2048 textures. The numbers are for PC and console;
for mobile, halve the triangles and go one texture size down. Set `--height` to the real size:
the height defaults are only a starting point.

- **Creatures have no rig** because the auto-rigger only knows human skeletons.
  Rig them in Blender or with a tool that handles quadrupeds.
- **Texture detail is capped by TRELLIS, so no preset goes above 2048.** TRELLIS gives
  2048 textures at resolution 1024 and 1024 textures at 512. The bake copies colour from those,
  so `--tex 4096` gives a 2.5× bigger file with no new detail. Use 4096 only if you'll paint
  over or upscale the textures afterwards.
- **`--resolution 1536` wasn't worth it in testing.** It took about 14 minutes instead of
  5–8, and produced the same 2048 textures and about the same triangle count (~272k).
- **Structures are one mesh with one texture.** That's fine for a hut or a single building.
  Real game levels build large structures from modular, tiling pieces, so for a castle
  make the pieces (wall, tower, gate) separately.

### Hands: `--hands`

By default (`--hands separate`) the concept shows the fingers slightly apart, because the
rigger finds each finger from the gaps between them, and every finger then gets a bone.
That suits games and animation. For stills, renders and prints, `--hands natural` draws
relaxed hands with the fingers together. They look more natural, but a hand whose fingers
touch may get no finger bones (it still bends at the wrist). The setting is under Advanced
on the portal's 3D model page.

### Faces: `facepaint`

TRELLIS bakes faces soft: eyes often come out as lid outlines with skin inside, and brows
and lips smear. After rigging, characters get the concept picture's face painted onto their
texture: MediaPipe finds the face landmarks on the concept and on a head-on render of the
model, each triangle of the concept's face is moved onto the model's, and the result is
painted in from the front (only skin facing the camera, not hair hanging over it, feathered
at the jawline and hairline, shifted to the model's skin tone). `--no-facepaint` skips it.

```sh
facepaint sydney             # paint (or repaint) an existing model's face from its concept
facepaint sydney --restore   # back to TRELLIS's face (the original is kept as <name>-basecolor-orig.png)
facepaint sydney --image face.png   # from another picture of the same face
```

It saves the `.blend` and re-exports the `.glb` and `.fbx`; run `makevrm` again for the voice
avatar. Works best when the concept shows the face clearly: a fringe or a mask over the
eyes leaves them as they were.

### Template humans: `--body human`

TRELLIS guesses a whole character from one picture, so people come out soft and a little
cartoony however many polygons they get: the face is a few cells of its grid, and hair,
clothes and eyes are one fused shell. `--body human` builds people the way character
artists start them, from a template body, here MakeHuman's (the MPFB add-on, installed by
`setup.sh` with MakeHuman's CC0 assets):

```sh
make3d "a woman in her 30s with short red hair, jeans and a green jacket" --body human
make3d --image my-concept.png --name ana --body human
make3d --rebuild --name ana --body human     # after editing out/ana/human-spec.json
make3d --image my-concept.png --name ana --body human --side profile.jpg    # and a side photo for the profile
make3d --image my-concept.png --name ana --body human --front face.jpg      # and a real photo of the face
make3d --image my-concept.png --name ana --body human --outfit generated   # the picture's own clothes
make3d --image my-concept.png --name ana --body human --outfit generated --hair generated   # and hair (experimental)
```

1. **Reading the concept.** The vision model reads sex, age, build, height, ancestry, hair
   and outfit; skin, iris and hair colours are measured from the picture. Flux redraws the
   face as a sharp, front-on close-up (`face.png`): a full-body concept gives the face about
   100 pixels. All of it lands in `human-spec.json`, which you can edit.
2. **The body.** MakeHuman's sliders set the body; about 50 face sliders (head shape, eyes,
   nose, mouth, chin, cheeks, brows) are solved so the model's face landmarks match the
   portrait's (typically to about 1-1.5 mm). A front view can't tell how far the nose, lips,
   chin and brow stand out, so without more those stay the template's. With a photo of the head
   from the side (`--side`, `model.side` in a pack), `face_profile.py` traces its outline, takes
   out the head's tilt and its turn to the camera (from the landmarks down the face, the near eye,
   brow and mouth corner, and the ear) and moves the middle of the face until the model, turned
   the same way, has that outline, brow to chin, the cheeks following less and less. Grown hair is swept back to where it
   begins in the photo.
   For a real person, give a front photo too (`--front`, `model.front` in a pack): looking at the
   camera, brows and eyes clear, mouth closed, 100 pixels or more between the eyes. Flux's
   redrawn portrait changes brows, eyes and age; the photo is only levelled, enlarged and brought
   to the spec's skin tone (`front.png`). The face is fitted to it and painted from it, the jaw
   is brought to its outline, the lids, eyeballs and irises are shaped like its own, the brows go where it has them (one that's under
   the hair is mirrored from the other), and the blink is scaled to the new eyes.
3. **The face.** The front of the face gets its own 2048px texture painted from the portrait
   (warped landmark by landmark, its colour eased into the body's skin at the edges); the rest
   of the skin takes the portrait's tone.
4. **Everything separate.** Eyes, teeth, tongue and eyelashes are their own meshes; so
   is hair. Loose hair of chin length or more (straight, wavy or curly, no fringe) is grown:
   a few hundred ribbons of strands from the parting, over the shoulders to the front and back,
   with the portrait's parting, roots, lengths and highlights. Other cuts come from MakeHuman's
   library, recoloured (`"hair_grown": false` in the spec uses it for all). Where blonde hair
   hides the outer end of a brow in the portrait, the painted brow is carried on to a tapered end. Glasses are
   an accessory: the portrait is drawn without them and 3D frames in the concept's shape and
   colour are built around the face, rigid on the head bone.
5. **Clothes.** `--outfit library` (default): the nearest of MakeHuman's dozen outfits and six
   pairs of shoes. `--outfit generated`: the concept's own clothes. TRELLIS builds and rigs the
   whole character as usual (`out/<name>/trellis/`, about 15 minutes); each of its bones is
   moved onto the template's, carrying the mesh along; its outer shell minus skin, head, hair
   and armpit webbing is kept, pushed just outside the body and smoothed; the body under it
   is removed. It keeps TRELLIS's skin weights. A long skirt or gown (cloth between the legs
   at knee height) gets 8 chains of bones round the hips, which the VRM carries as spring
   bones with the legs as colliders: the cloth swings and the legs push it aside.
   The legs and feet stay on under a skirt (it is open from below): drawn in a little where
   the cloth is close, weighted like the cloth so they can't come through it, and in plain
   shorts of its colour from mid-thigh up. Under a gown that hides the feet they are shortened to fit.
   `--hair generated` (experimental) takes the hair from TRELLIS too, matched to the head by
   the eyes; short, stiff styles work, long hair often comes out patchy.
6. **Humanoid creatures.** The vision model also reads the species (elf, orc, goblin, dwarf,
   troll), ears, tusks and beard. Each species pushes MakeHuman's sliders further before the
   face fit (a dwarf's short limbs and broad shoulders, an orc's jaw, brow and neck; pointed
   ears from the ear sliders), and the face portrait keeps fantasy skin colours. Tusks are an
   accessory that drops with the jaw. Beards are grown from the template's own lower face in
   three layers of hair strands (a long one gets a curtain under the chin) and follow the
   jaw and lips; the face is then painted above the mouth only. Stubble stays painted.
   Long hair, on anyone, is laid over the clothes, moves with them, and has 3 chains of
   spring bones for a little swing.
7. **A face that moves.** The 52 ARKit face shapes and the Oculus visemes, carried onto the
   eyes, teeth, tongue and lashes; a Mixamo-named skeleton in a T-pose.

About 2 minutes from a picture (TRELLIS characters take 10-20). `makevrm` turns them into
voice avatars with real mouth shapes and eyes that follow a gaze; in character packs set
`model.body: human`, and looks keep the same body and face in other library clothes.
Limits for now: humanoids only (no tails, wings or animal legs); short hair, fringes, braids and ponytails are the nearest of ten library cuts; generated outfits keep
TRELLIS's creases.

### Styles: `--style`

The model looks like its concept image: TRELLIS copies the concept's shapes and colours.
By default the concept is drawn as a clean, matte "3D game asset", so everything comes
out in that one smooth look. Pick another look:

```sh
make3d "a swordswoman in a red coat" --style anime
make3d "an old fisherman with a pipe" --style realistic
make3d "a goblin tinkerer" --style cartoon --template a-pose-stocky
make3d "a dwarf warrior" --style painted
make3d "a plague doctor" --style "gritty dark fantasy, oil painting"   # describe any look
make3d "a knight" --lora inkwash          # a style LoRA trained with charlora
art3d my-anime-art.png --style art        # keep your own art's style
```

| Style | Look |
|---|---|
| `game` (default) | Clean, matte, slightly toy-like game asset |
| `realistic` | Photo-real people, skin, fabric and materials |
| `anime` | Cel-shaded anime game character, flat colours, outlines |
| `cartoon` | Animated-film look: bigger head and eyes, rounded shapes |
| `painted` | Hand-painted fantasy: chunky shapes, painterly textures |

- Only the look changes. The lighting stays flat with a white background, because light
  and shadow in the concept would be baked into the textures. The pose stays the template's,
  because the rigger needs it. `anime`, `cartoon`, `painted` and typed styles may change the
  body's proportions; `game` and `realistic` keep the template's.
- TRELLIS smooths small details and the textures are 2048 px for the whole body, so a
  realistic face is softer than in the concept image, and anime outlines can come out thin or
  patchy. Compare the concept with `preview.png`, and use `--options 4` to pick a good
  concept first.
- `--lora` takes **style** LoRAs only and draws with `sd-cli` (slower than Lemonade). Make one
  with `charlora` or the portal's Library › LoRAs (New LoRA › Style, 20–40 pictures in one look showing
  different subjects, about 3 hours); it installs itself. A downloaded LoRA works only if it was
  made for FLUX.2 Klein 4B: copy it to `models/flux2/loras/<name>.safetensors` with a `<name>.json`
  of `{"kind": "style", "trigger": "<its trigger word>"}`.
- The prompt used is saved as `concept-prompt.txt` next to `concept.png`.
- In the portal: the **Style** menu on the 3D model page. It lists the presets, then your
  style LoRAs, then *Custom…* for a typed look.

## From your own art: `art3d`

```sh
art3d my-hero.png                 # A-pose (default)
art3d my-hero.png --pose t --name hero
art3d me.png --face                # match the face closely (see below)
art3d my-hero.png --stop          # just make and score the pose candidates
art3d my-hero.png --hint "no weapon; the cloak is dark green"
```

Your art can be in any pose, angle or style, with a background. `art3d`:

1. asks the vision chat model (Qwen) to describe the character and pick the closest
   body build (male, female or stocky; saved as `description.txt`),
2. has Flux redraw your character onto that pose template (3 candidates, `--options N`),
3. scores each candidate with pose detection against the template and checks the hands,
4. sends the best one through the normal `make3d` chain.

`pose-options.png` shows your art next to every candidate. To use a different one:
`make3d --image ~/3d/out/<name>/pose-option-2.png --name <name>`.
Use `--hint` to correct the description; `--template` to force a template.
`make3d` options such as `--resolution`, `--height` and `--no-rig` are passed through.
Things held in the hands are dropped (they'd fuse with the fingers). The body follows the
template's height, so a dwarf comes out man-sized: use `--height 1.3`.
Expect about 3 extra minutes for the candidates.

A character takes about 7 minutes (~40 s image, ~5 min TRELLIS, ~1 min Blender).

## Video with sound: `makevideo`

```sh
makevideo "a campfire crackling at night, sparks rising, an owl hoots" --draft   # ~1.5 min preview
makevideo "waves crashing on rocks at sunset, seagulls" --seconds 8
makevideo "the knight draws his sword, metal scraping, wind" --image out/knight/concept.png
makevideo "a flower opens" --image bud.png --end-image flower.png
makevideo "the <knight> raises his sword, steel ringing" --refs ~/chars   # see below
```

LTX-2.3 (distilled 1.1) makes the picture **and a matching sound track** from one prompt,
so describe the sounds too. It runs through stable-diffusion.cpp's `sd-cli` (the engine
Lemonade uses for Flux) because Lemonade has no video endpoint yet.
Download the models once with `./setup.sh --video` (~26 GB in `models/ltx2/`).

- Default 768x512, 5 s at 24 fps, 8 steps. With `--image` the video takes the image's shape.
  `--draft` = 512x320, 2 s. Options: `--seconds`, `--size WxH`, `--fps`, `--seed`, `--no-audio`.
- Speed on the development laptop: 5 s at 480x800 in ~6 min; a 2 s draft in ~1.3 min.
  It uses ~25 GB of GPU memory and ~4 GB of system RAM. If the GPU is short, it unloads
  TRELLIS and Flux from Lemonade first (they reload on demand); other models are left alone.
- Output in `out/video/<name>/`: `.webm` (VP8 + Opus: browsers, Unity, VLC), `.ogv` (Theora:
  Godot's video player) and `.mp4` (H.264: Unreal, phones, editors). Fedora's ffmpeg has no
  H.264 encoder by default; `sudo dnf swap noopenh264 openh264` enables the `.mp4`.
- Clips are short and the model invents what isn't in the picture (the knight test grew a
  sword mid-clip). Make several with `--seed` and keep the best.
- Uses `SD_CLI` if set, else Lemonade's `/var/cache/lemonade/bin/sd-cpp/vulkan/sd-cli`
  (install Lemonade's `sd-cpp:vulkan` backend), else `sd-cli` on PATH.

## Long videos from a storyboard: `storyboard`

```sh
storyboard new knight-dragon "a knight fights a dragon on a cliff at sunset" --seconds 30
storyboard frames knight-dragon --only 3,4      # redraw shots whose first frame you don't like
storyboard render knight-dragon --draft          # quick low-res pass, one take per shot
storyboard render knight-dragon --music "epic orchestral battle music, drums, brass"
storyboard pick knight-dragon 4 2                # use take 2 of shot 4, then re-join:
storyboard join knight-dragon                     # re-cut the rendered takes (seconds, never renders)
storyboard join knight-dragon --draft --around 4  # preview just the cut into shot 4
```

By default a storyboard is a **shot list cut together**, the way people who get good results
from video models work. The older mode, one continuous take, is `--continuous` (below).

1. **new:** the chat model plans 1–8 s shots, each sized to its story beat, with an editor's
   rhythm: 1–2 s inserts and quick reactions, 2.5–4 s for ordinary actions, 5–8 s holds on
   moments that have to land and on the ending, and never three same-length shots in a row.
   Lines quoted in your idea must be spoken in the plan; if one is missing, the planner is
   asked again. It mixes
   wides, mediums, close-ups, inserts, over-the-shoulders and reactions, and gives each shot
   one action, one camera move and at most one speaker. The rules it follows:
   - Shot 0 is a wide establishing shot.
   - It cuts around what video models do badly: a hand-off becomes a lead-in, an insert
     of the hands and a reaction.
   - At most two people per shot.
   - Screen direction stays consistent.
   - A dialogue shot is at least 1 s plus 0.4 s per word.

   `--seconds` is a target: a short story comes out shorter rather than padded. The cast
   gets a short visual tag ("the man in the navy suit and round glasses") and a voice, and
   the scene gets one **ambience** description.

   **Continuity of the set.** The plan includes **location facts**: the things that must not
   change between shots, such as the road layout and number of lanes, the trees and the parked
   cars. It also includes 1–3 **camera views** (the main direction plus a reverse angle when a
   shot looks the other way), and each shot is tagged with the view it faces. Flux draws an
   empty **plate** of the set for each view (`location-<view>.png`). The reverse view is drawn
   from the first, so it's the same place.

   Each shot is then drawn **into** its plate: the people are placed in that exact
   background, not a newly invented one. Closer shots get a centre crop of the plate,
   blurred for close-ups, reactions and inserts, so they see less of the street and that
   part is out of focus. Frame and video prompts ask for shallow depth of field on every
   shot except wides. Storyboards planned before this get their facts and views added the
   first time their frames are drawn.

   Flux draws each shot's **first frame**, using reference sheets only for the people in
   that shot. The vision model checks it against the description, the head count, fused or
   doubled people, and **the set**: it compares the background with the plate and flags
   extra lanes, trees or cars. Wides, mediums and over-the-shoulders need set ≥ 6/10. Weak
   frames are redrawn. You get
   `storyboard.png` and **`<name>-animatic.webm`**: the frames held for each shot's length
   with captions, so you can check the pacing before spending GPU time.
2. **render:** each shot is rendered **on its own from its first frame** (no chaining, so
   nothing drifts from shot to shot). The prompt follows LTX's guidance:
   - main action first, then any spoken line in quotes with the speaker's voice, the camera
     move, the sounds and the style;
   - under 200 words;
   - names replaced by the visual tags.

   `--takes` (default 1 for `--draft`, 2 for full) renders several takes. The vision model
   scores each for identity, motion and artefacts and uses the best. `storyboard pick` or
   the portal's *Use this* button overrides it. Shots are trimmed to length and joined with
   **hard cuts**. The ambience runs under the whole scene (`--ambience-db`, default 18 dB
   below; `--no-ambience` to leave it out), with an optional `--music` bed. Unchanged takes,
   the ambience and the music are reused, so changing one shot re-renders only that shot.
   **Shortening** a shot never re-renders it: the take is long enough, so it's trimmed at
   the new cut. It keeps the start of the action, so re-render (`--only N`) if the action no
   longer finishes. Lengthening a shot renders new takes.

**Cutting.** The join is an edit, not a plain concatenation, and `storyboard join` redoes it
in about 15 s without rendering:
- Each take is rendered with 0.5 s of **lead-in** that the cut drops: a take opens on its
  still first frame and needs about half a second to get moving. Cutting from a moving shot
  into a frozen one made every cut feel jarring. The cut-in stops before the take's first
  clear sound, so no line is clipped. (Takes rendered before this have about 0.2–0.4 s to spare.)
- With an automatic cut-in, a shot **ends early** when its picture stops moving (the subject
  has left the frame, a door has shut) or jumps (a flash or a morph), within limits.
- Per shot, set on the portal's timeline: `head` (where the shot starts in its take),
  `dissolve` (seconds of cross-dissolve from the previous shot) and `overlap` (sound overlap
  with the previous shot: + starts this shot's sound early, a **J-cut**; − lets the previous
  shot's sound run on, an **L-cut**). Dissolves use spare frames either side, so the film's
  timing doesn't change.
- **Colour matching** (on by default, `"grade": false` turns it off) pulls each shot's white
  balance and brightness part of the way to the scene average, so cuts don't jump in colour.
- The sound settings of the last render (ambience, music) are kept in `"mix"` and reused.
- `shots-<draft|full>/edit.json` records the cut points used, with each take's motion and sound.

**Camera moves (LoRA).** On its own LTX mostly ignores "pan right" and keeps the camera
locked. A camera-control LoRA for LTX-2.3 makes pans, tilts and zooms happen; shots mode uses
it automatically when the file is there and a shot's camera says pan/tilt left/right/up/down,
push in/zoom in or pull back/zoom out. Download it yourself (licence: **non-commercial,
experimental and educational use only**, see the
[model page](https://huggingface.co/elismasilva/LTX-2.3-LoRa-Camera-Controls)):

```sh
mkdir -p models/ltx2/loras
curl -L -o models/ltx2/loras/camera-controls.safetensors \
  https://huggingface.co/elismasilva/LTX-2.3-LoRa-Camera-Controls/resolve/main/ltx-2.3-lora-camera-controls.safetensors
```

Tested on "The GPU Handover": without it, "the camera pans to the right" gave a locked-off
shot; with it the camera pans, at no extra render time. But it pans across the scene rather
than following a person, who then stays put and leaves the frame, even at the default
strength 0.6 (`"camera_lora_weight"` in storyboard.json). Push-ins work without it too; with
it they stay centred. `--no-camera-lora` (or *No camera LoRA* in the portal) renders without
it. `makevideo --lora NAME[:WEIGHT]` applies any LTX-2.3 LoRA from `models/ltx2/loras`.

**Character LoRAs (optional).** A small add-on trained on one cast member so Flux draws the
same person in every first frame. Make one from the portal's **LoRA** tab (*From a storyboard*)
or with `charlora` (see [LoRAs](#loras-charlora)):

```sh
charlora all gpu-handover devman1        # training pictures (~25 min) + train (~3 h) + install
storyboard frames gpu-handover --only 1,8,12,14   # redraw that person's shots
```

- Installing sets `lora`, `trigger` and `lora_weight` on the cast entry. Shots with that person
  are then drawn by sd-cli on Lemonade's own Flux files with the LoRA (`tools/fluxcli.py`);
  everything else stays on Lemonade.
- **One LoRA person per shot.** A LoRA changes the whole picture, so when two people in a
  shot both have one, neither is applied: with both, techman2's silver hair turned up on
  devman1. Their reference sheets keep them apart in those shots.
- **Result on "The GPU Handover":** the four redrawn shots matched each other a little more
  tightly (identical glasses, hair and face), but they were already close, because the
  character sheets and plates do most of the work. It looks a little glossier than without.
  Worth it for a recurring character, a cast that isn't holding together, or many films with
  the same person; not needed for every storyboard.

Output in `out/story/<name>/`: `key-NN.png` (first frames), `storyboard.png`,
`<name>-animatic.webm`, `shots-draft/` and `shots-full/` (every take), and
`<name>-draft.webm`/`-full.webm` (+ `.ogv`, `.mp4`).

Measured on the development laptop with "The GPU Handover" (15 shots, 50 s, two characters):
- First frames took 1–1.5 min each, up to ~6 min when the check redraws one.
- A draft render took 1.4–2.3 min per shot per take: **~33 min for one take of every shot**.
- Full quality is roughly 2.5× that per take.
- Re-joining after a pick, or after re-rendering one shot, reuses everything else (seconds
  to ~2 min).

What we learned building it, and what still goes wrong:
- **Name only the people in the shot.** If a shot's text names someone who isn't in it
  ("speaks to devman1" on a single), Flux draws them in and LTX cuts away to a new scene to
  show them. The pipeline now rewrites such names as "someone off-screen".
- **Location plates.** The location reference is an empty set, not a shot with people in
  it: with a shot as reference, single-person frames came out with the same person twice. As
  a loose reference ("use it for the place, not its framing"), Flux re-invented the street in
  every shot, with extra trees, cars and lanes, so shots are now drawn into the plate itself.
- **Punch in.** Each shot on the storyboard page has *Punch in* (1.1–1.4×, or a slow push
  to 1.15× or 1.3×) and *Keep* (centre, left, right, top or bottom). It zooms into the
  rendered shot when the shots are joined, cropping out a problem at the edge or tightening
  the framing, with no re-render. It costs sharpness: about 1.25× is the most that looks
  clean at full quality, and less in a draft.
- **People inside cars** wouldn't draw: Flux stood them on the pavement. The planner now shows
  arrivals with tinted windows and door closes as inserts.
- **Framing:** Flux still draws many "medium" shots full-length despite the framing text.
- **Takes:** the vision model scores generously, but it caught a morphing take and frozen
  takes. A shot where every take scored low is marked **WEAK**. Usually its first frame
  contradicts its action ("stands still" vs "stops walking"); edit one of them.
- **Dialogue:** LTX speaks the line in quotes with the right timing (Whisper heard it back);
  unusual names get mispronounced, so spell them phonetically.

### One continuous take: `--continuous`

1. **new:** the chat model (Qwen) writes a shot list with a keyframe every `--every` seconds
   (default 5) plus one fixed description of the characters, setting and style. Keyframes
   are planned as moments caught **mid-movement**, each clearly different from the last.
   Flux draws keyframe 0 from text, then every later keyframe using keyframe 0 as a
   reference for appearance only. Each new keyframe is **checked by the vision model**
   against the previous one: if it barely moved, or two characters fused or one is drawn
   twice, it's redrawn with a new seed (up to `--tries`, default 3; the best is kept and
   weak ones are marked WEAK on `storyboard.png`). Edit `storyboard.json` and redraw
   with `frames` to fix anything else.
2. **render:** by default **continuous**: segment 0 runs from keyframe 0 to keyframe 1;
   every later segment *continues* the previous one, starting from its last 17 frames held
   fixed, and is guided toward its next keyframe (`--end-strength`, default 0.4). The
   overlap is cross-faded, so there's no pop at the joins. At 0.4 the video ends each
   segment *near* its keyframe rather than exactly on it, which keeps it moving. Higher
   values land closer but make segments rush to the keyframe and then hold still: at 0.8
   every segment of a 15 s test froze for 1.5–2.5 s at its end, and at 1.0 they snap.
   `--classic` pins every segment to its start and end keyframes instead (the old mode).
   `--music` adds an ACE-Step music bed under the scene sound (`--music-db`, default 14 dB below).
   Unchanged segments are reused; in continuous mode changing a segment also re-renders
   every segment after it (each continues the one before). `--only 2` re-renders
   segment 2 with a new seed.

Continuous mode needs a newer stable-diffusion.cpp than Lemonade bundles (its DGL
scripting mode): `./setup.sh --video` installs a pinned, checksum-verified build to
`~/apps/sd-cpp-master-1122-3b12781/` (or set `SD_CLI_DGL`). Without it, render falls
back to classic. Its video decode is tiled (an untiled decode overran the GPU driver's
time limit and came out as noise) and its audio decoder runs on the CPU (~30 s).

Output in `out/story/<name>/`: `key-NN.png`, `storyboard.png`, `<name>-full.webm/.ogv`
(or `-draft`). Time on the development laptop: keyframes ~1 min each (~2 min with
`--refs`, more if redrawn); segments ~3 min each as drafts (480x320) and ~6-7 min at full
quality (768x512), so 30 s ≈ 18 min draft, ≈ 40 min full.

**Your own characters (`--refs`):** name them in angle brackets and point at a folder with
an image per name. A/T-pose sheets from `make3d`/`art3d` (`out/<name>/concept.png`) work well.

```sh
ls ~/chars        # knight.png  dragon.png
storyboard new duel "a <knight> fights a <dragon> in a ruined castle at dusk" --refs ~/chars
```

**In the portal you don't need a folder:** type `<` in the storyboard's "What happens" box, or
in a video prompt, and pick a 3D model from your library. Its A-pose concept sheet becomes the
reference (or a front render, for models without one). Uploaded images still work for characters
that aren't in the library, and win over a library model with the same name. In a single video,
`<name>` makes Flux draw the start frame with that character (`makevideo --refs`), and LTX-2.3
animates from there. Flux tends to draw the end of the action ("raises his sword" gets a
raised sword), so describe how the shot starts. A start image you upload replaces that drawn frame.

The vision model describes each image and those descriptions replace the invented ones in
the plan and in every video prompt. Flux gets the character images as references for every
keyframe (copy the look, not the standing pose or white background), plus keyframe 0 for
the location. Images are copied into the storyboard's `refs/` folder. Keyframes take ~2 min
each with references. Characters can occasionally swap features (in testing, the knight once
got a dragon's head); redraw that keyframe with `frames --only N`.

What works and what doesn't:
- **Segments only move as much as the keyframes differ.** The planner and the keyframe
  check exist to prevent near-identical keyframes; if one still slips through, rewrite its
  `image` text in `storyboard.json` as a clearly different moment and redraw it.
- With `--refs`, later keyframes tend to keep keyframe 0's layout (the check catches the
  worst cases).
- Fast action brings some smeared or garbled frames mid-movement (limbs, wings), and
  props come and go (a sword can vanish for a second).
- A keyframe that changes the camera a lot is the hardest to reach smoothly. If a segment
  still jumps or stalls, lower `--end-strength`, or rewrite that keyframe closer to the one before.
- Each segment's sound is generated separately; joins are cross-faded and a music bed
  (`--music`) hides them further.

## Pictures: `makeimage`

Plain text to image with Flux: scenes, props, backgrounds, posters (the portal's **Images** page).
About 30 seconds an image; the seed is random unless you set one, and every image's prompt and
seed are kept in `images.json`.

```sh
makeimage "a cosy tavern interior at night, warm candle light" --count 4
makeimage "a lighthouse on a cliff in a storm" --style watercolour --shape landscape
makeimage "make it daytime, keep everything else" --image out/images/tavern/tavern-01.png
makeimage "the <knight> resting by a campfire" --refs ~/chars       # knight.png in ~/chars
makeimage "devman1 giving a talk on stage" --lora devman1           # a character LoRA
makeimage "a harbour at dusk" --lora inkwash --model chroma         # a style LoRA for Chroma
```

Three models (`--model`, or *Model* in the portal):

| Model | Good at | Notes |
|---|---|---|
| `flux` (default) | all-round; the only one for edits, reference images and character LoRAs | Flux.2 Klein 4B in Lemonade, ~30 s an image |
| `zimage` | photoreal people and scenes, uncensored | Z-Image Turbo NSFW fine-tune via sd-cli, text only, ~1 min an image |
| `chroma` | art styles (illustration, anime, painterly), uncensored | Chroma1-HD Flash via sd-cli, text only, ~2 min an image |

`zimage` and `chroma` need `./setup.sh --image-models` (~22 GB in `models/image/`; Z-Image reuses
the Qwen3-4B text encoder Lemonade already keeps for Flux). They never take reference images or
character LoRAs, so they can't be pointed at a real person's likeness; they do take style and
object LoRAs trained for them (see [LoRAs](#loras-charlora)).

Reference images (`--image`, repeatable, and `<name>` pictures from `--refs`) turn the request
into a Flux edit: it can copy a character, object or style from them or change one; call them
image 1, image 2... in the prompt. Shapes: square 1024×1024, portrait, landscape, wide, tall (or
`--size WxH`). Output goes to `out/images/<name>/<name>-NN.png`; the same `--name` adds to the set.
In the portal each picture has *Edit this* (it becomes image 1 of a new request) and *Make 3D
from this*.

## Pictures to prompts: `annotate`

The vision chat model describes an image as a prompt for one of the other tools (the portal's
**Images › Describe a picture**). A few seconds; in the portal it runs straight away, not in the job queue.

```sh
annotate photo.png                        # --for 2d: a Text to 2D prompt that redraws the picture
annotate knight.png --for 3d              # one object or character, as a 3D asset
annotate actor.jpg --for character        # appearance only, for storyboard casts and <refs>
annotate street.png --for video           # the scene, plus motion and "Sound: ..." to animate it
annotate poster.png --for style           # only the look, for a Style field
annotate scene.png --detail short --focus "only the woman on the left"   # short|normal|detailed
```

In the portal you can drop, paste (Ctrl+V) or pick a library image (every library image also has
an *annotate* link), edit the result, copy it, send it to Images, 3D model, Video or Storyboard with the
field filled in, or *Test it*: Images draws the description at the original's shape and shows
the two side by side. It uses whichever chat model Settings has chosen (standard or uncensored).

## LoRAs: `charlora`

A LoRA is a small add-on that teaches an image model one **character**, **object** or
**style**, so it draws it the same way every time. Train one from your own pictures or from a
storyboard character, in the portal's **LoRA** tab or on the command line, with ai-toolkit. A
LoRA works only with the model it was trained for (its *base*):

| Base (`--base`) | Trained on | Drawn with | Kinds |
|---|---|---|---|
| `flux` (default) | FLUX.2 Klein base 4B | Flux.2 Klein 4B (sd-cli) | character, object, style |
| `zimage` | Z-Image Turbo + Ostris's training adapter | Z-Image Turbo NSFW (sd-cli) | object, style |
| `chroma` | Chroma1-HD | Chroma1-HD Flash (sd-cli) | object, style |

**Characters are Flux only, and Z-Image/Chroma sets may not show real people.** Z-Image and
Chroma here are uncensored, and a likeness LoRA on an uncensored model is how non-consensual
explicit pictures of real people get made. The rule lives in one place, the POLICY section of
`tools/loras.py` (`allowed_bases`, `check_base`, `check_use`), and is checked when a project is
made, again at training and install (`lora.json` is a plain file), and before every drawing
(`makeimage`, `imagemodels.generate`, the portal). A kind label alone proves nothing, so for
Z-Image and Chroma `charlora train` also asks the vision model about every picture ("a real,
photographic-looking person with the face visible?"; drawn, painted and stylised people don't
count) and refuses the set if more than one does. An installed LoRA's base is the folder it's in
(`models/flux2/loras/`, `models/image/loras/zimage/`, `.../chroma/`), not what its `.json` says,
and a file in a Z-Image or Chroma folder without a `.json` is refused.

```sh
# from your own pictures
charlora new mara --kind character --subject "a woman"      # or --kind object / style
charlora new inkwash --kind style --base chroma             # for Chroma (or zimage): object/style only
charlora add mara ~/Pictures/mara/*.jpg
charlora caption mara                  # the vision model writes the captions (~6 s each)
charlora train mara                    # ~3 h, then installs itself
makeimage "mara reading a map in a forest" --lora mara

# from a storyboard cast member (Flux draws ~24 training pictures from their sheet)
charlora all gpu-handover devman1
```

**The training set** lives in `out/loras/<name>/data/`: each picture with a `.txt` caption.
- *Character:* 15–40 pictures of the same person or creature, varied framing (close-ups to full
  body), angle, expression, setting and light. One person per picture. If every picture has the
  same background, the LoRA learns the background too. Only real people who have agreed to it.
- *Object:* 15–30 pictures of the one thing from different sides, distances and places.
- *Style:* 20–40 pictures in the style showing many different subjects, so it learns the look,
  not the content. No text, signatures or borders.

**Captions** are what makes a LoRA learn the right thing. Each caption describes what changes
between pictures and leaves out what the LoRA should learn, which the trigger word (a made-up
word like `mrx7`) then absorbs:
- characters: `mrx7, a woman. Medium shot, three-quarter view to the left, arms crossed, slight
  smile, rainy street at night, neon light.` (no face, hair, build; no clothes unless
  `--clothes-vary`, set when the outfit changes between pictures)
- objects: the viewpoint, placement, background and light, never its design
- styles: only the content, ending `..., in mrx7 style.`, never the medium or technique

The vision model fills in separate fields (framing, angle, pose, setting...) and the caption is
built from them, leaving out the ones the LoRA should absorb: asked in free text not to describe
clothes, it wrote "in a blue suit" every time. It also flags weak pictures (two people, a hidden
face, text or a watermark, a collage). `--notes` (or *Caption settings* in the portal) passes
guidance to every caption, e.g. "she always wears a red scarf: don't mention it".

In the portal, pictures can be dropped, pasted or picked from the library; they're resized to
2048 px at most with phone rotation applied, and captioned one by one as they arrive (a few
seconds each, straight away, not in the job queue). Every caption can be edited (click away to
save), rewritten, or the picture removed. Flagged pictures have a red border.

**Training** (`charlora train`, *Start training*): rank 16, 1250 steps by default (750 is quicker,
2000 more thorough), about 9 s a step: **~3 h 15 min** including test pictures. It unloads
Lemonade's models first (Open WebUI is slow to answer meanwhile, and portal jobs queue behind it);
training uses ~22 GB of GPU memory and most of the RAM. Under the portal service (which has a
20 GB memory cap) the trainer runs in a systemd scope of its own.
It leaves the desktop part of the GPU: 8 of the 40 compute units are kept free (`HSA_CU_MASK`,
about 3% slower) and memory is capped at 80%. With the whole GPU the compositor could starve for
long enough that amdgpu reset its rings and the screen rendered badly until a reboot. Tune with
`--reserve-cus N` and `--gpu-mem 0.8`.

**Install** happens at the end of training: `models/flux2/loras/<name>.safetensors` plus
`<name>.json` (kind, trigger word, strength). Test pictures from every 250 steps are copied to
`out/loras/<name>/samples/` and shown in the portal; if a late one looks overcooked,
`charlora install NAME --checkpoint 1000` (or *Use an earlier save*) installs an earlier save.
- **Strength:** the LoRA is trained on the base model and applied to the distilled one that
  draws, so 1.0 is weak (at 750 steps it left off the glasses). 1.4 looks airbrushed, with
  orange skin and haloed hair. Default 1.1 (`--weight`).
- **Using it:** `makeimage --lora NAME` or the *LoRA* menu in 2D. For a character or object,
  write its name in the prompt where it goes (the trigger word replaces it); a style is added as
  "in <trigger> style". A Z-Image or Chroma LoRA needs that model: `makeimage ... --lora inkwash
  --model chroma`; in 2D the LoRA menu lists only the LoRAs for the chosen model.

**Removing one** (the *Remove* card on its page, or *Delete* on its tile): *Uninstall* takes it out
of use (its file to the Trash, and off any storyboard cast entry) but keeps the training set and
trained files, so *Install* brings it back; *Delete* moves everything to the Trash: training
pictures and captions, the trained files in `~/apps/lora-train/output/` (checkpoints and
optimizer state, a few hundred MB) and the installed LoRA. LoRA files with no training set are
listed under *Installed without a training set* with their own *Uninstall*.

Training sets made before projects existed (`~/apps/lora-train/data/<name>`) are copied into
`out/loras/` the first time `charlora` or the portal runs.

One-time setup of the training environment (Python 3.12 + AMD's gfx1151 ROCm PyTorch, ~20 GB
with the models; nothing system-wide):

```sh
mkdir -p ~/apps/uv && curl -sL https://github.com/astral-sh/uv/releases/latest/download/uv-x86_64-unknown-linux-gnu.tar.gz \
  | tar xz -C ~/apps/uv --strip-components=1
mkdir -p ~/apps/lora-train && cd ~/apps/lora-train
~/apps/uv/uv venv --python 3.12 venv
git clone https://github.com/ostris/ai-toolkit.git     # tested at c3e949f
printf 'torch==2.11.0+rocm7.13.0\ntorchvision==0.26.0+rocm7.13.0\ntorchaudio==2.11.0+rocm7.13.0\ntorchcodec; sys_platform=="never"\nbitsandbytes; sys_platform=="never"\n' > overrides.txt
~/apps/uv/uv pip install --python venv/bin/python -r ai-toolkit/requirements.txt --override overrides.txt \
  --extra-index-url https://repo.amd.com/rocm/whl/gfx1151/ --index-strategy unsafe-best-match
HF_HOME=$PWD/hf venv/bin/python -c "from huggingface_hub import hf_hub_download as d, snapshot_download as s; \
  d('black-forest-labs/FLUX.2-klein-base-4B','flux-2-klein-base-4b.safetensors'); s('Qwen/Qwen3-4B'); s('ai-toolkit/flux2_vae')"
```

For Z-Image and Chroma LoRAs (only style and object kinds), also, once:

```sh
cd ~/apps/lora-train && HF_HOME=$PWD/hf venv/bin/python -c "from huggingface_hub import hf_hub_download as d, snapshot_download as s
d('ostris/zimage_turbo_training_adapter','zimage_turbo_training_adapter_v2.safetensors')
s('Tongyi-MAI/Z-Image-Turbo', allow_patterns=['model_index.json','transformer/config.json','text_encoder/*','tokenizer/*','vae/*','scheduler/*'])
s('ostris/Flex.1-alpha', allow_patterns=['model_index.json','text_encoder_2/*','tokenizer_2/*','vae/*','scheduler/*'])
d('lodestones/Chroma1-HD','Chroma1-HD.safetensors')"
```

The first Z-Image training also fetches Comfy-Org's single-file bf16 transformer (12.3 GB) by
itself; it loads that rather than Tongyi's fp32 shards, which is why only their config is listed.

Measured (20–60 step test runs, 8 compute units reserved):

| Base | Seconds a step | 1250 steps | System RAM peak |
|---|---|---|---|
| Flux.2 Klein base 4B | 9.1 | ~3 h 15 min | 22.9 GB |
| Z-Image Turbo + adapter | 10.4 | ~3 h 45 min | 24.2 GB |
| Chroma1-HD | 19.9 | ~7 h | 24.1 GB (loading) |

Z-Image and Chroma don't cache latents first: ai-toolkit moves the diffusion model and text
encoder into system RAM while it does, and Chroma (17.8 + 9.5 GB) ran out there. Each step
encodes its picture with the VAE instead. These peaks come close to the ~30 GB of system RAM this
machine has: don't run anything big alongside training. A Z-Image run that overlapped a large download was killed by the kernel's
out-of-memory killer. Training now runs in its own systemd scope capped at total RAM minus 4 GB
(`--keep-ram`), so if it runs out, training is what stops, not Lemonade.

The overrides keep AMD's PyTorch (ai-toolkit's own pins would pull a CUDA build) and leave
out bitsandbytes (CUDA only; the config uses plain AdamW) and torchcodec (video datasets only).

## 2D characters: `make2d`

Concept art, platformer sprite sets at classic sizes, and visual-novel portraits you build from
interchangeable eyes, noses and mouths. Everything goes in `out/2d/<name>/`; in the portal it's
the **2D characters** page.

```sh
make2d new hero "a young adventurer with spiky red hair and a green hooded tunic" --style anime
make2d new hero --image my-concept.png      # or start from your own concept art
make2d pick hero 3                          # use concept option 3 (the portal: "Use this")
make2d sprites hero                         # running, sliding, jumping, minor/major damage
make2d sprites hero --add "casting a fireball from both hands" --frames 4
make2d sprites hero --sets run --only 2     # draw one frame again
make2d pack hero --sizes 16,32,64 --look smooth   # re-make the sizes, no drawing
make2d portrait hero                        # face outlines + eyes/nose/mouth per expression
```

**Concept art.** `--style` is `anime`, `pixel`, `cartoon`, `chibi`, `comic`, `painterly` or your own
words; `--options` draws several (default 4) to pick from. With `--image` the vision model writes
the description that the sprites and portrait are drawn from.

**Sprites.** First a *sprite base*: the character from the side, facing right, standing. Each pose
frame is then drawn by Flux from the base and the concept, checked by the vision model (same
character, right pose, whole body, plain background; the weak ones are drawn again, `--tries`), and
cut out. Run, jump and slide frames also get a stick-figure pose guide as a reference image (text
alone gave the same walking stride in every run frame). Every frame is scaled so the character has
the same body area as the base, so a crouch or slide stays small instead of being blown up to full
height, and set on a shared baseline. About 1–2 minutes a frame; the standard sets are 28 frames.

- Sets: `idle` (12 frames, not drawn: the base sprite breathing, with a breeze rippling the back of
  the hair and clothes and the hem; whole-pixel moves at pixel sizes so nothing shimmers; it stands still below 48 px, where even a
  1-pixel breath looks like stretching), `run` (8
  frames: contact, down, passing, flight for each leg), `slide` (5: a feet-first baseball slide and
  getting back up), `jump` (7: crouch, take-off, rise, tuck, fall, landing, standing up), `hit` (3: minor damage, a small
  flinch backwards), `damage` (5: major damage, knocked back off the feet, a hard landing and
  getting back up), plus `attack`. `--add "a prompt"` has the chat
  model break any action into key poses (or `--frames N`) and draws them as a new set.
- 8-direction walking for top-down games: `--sets walk8` (or the "8-direction walk" box in the
  portal). The camera looks down at about 30°. Five directions (down, down-right, right, up-right,
  up) are drawn, each from its own standing pose and then 6 walking frames (contact, down, passing
  for each leg), with 3D stick-figure guides seen from that camera. Left, up-left and down-left are
  mirrored from them (so a detail on one side of the outfit swaps sides), and `stand8` is the
  standing pose in all 8 directions. Each direction is scaled so its standing pose is the usual
  height. About 35 drawings. The atlas marks each walk set's `direction` (s, se, e, ne, n, nw, w, sw).
- Sizes: square cells of 16, 24, 32, 48, 64, 96 and 128 px. The **pixel** look (default) gives every
  frame at one size a shared palette (12 colours at 16–24 px up to 32 at 128) with hard edges, and a
  1-pixel outline at 48 px and smaller (`--outline on|off`); **smooth** just scales down.
- Per set and size: `sprites/<set>/<size>/01.png…`, `sheet.png` (a strip) and `anim.gif`; all
  sets in `sprites/sheet-<size>.png` with `atlas-<size>.json` (rows, frame counts, fps, baseline).
  `sprites/<set>/hd/` has the 512 px cut-outs.
- Flux draws good single poses but not the in-between ones, so the run reads more as a stride than a
  sprint. Redraw any frame that doesn't fit with its ↻ button.

**Portraits.** A front-facing bust is drawn from the head and shoulders of the concept, then a few
face-shape variants of it (`--outlines`, default 3), every expression (happy, laughing, sad, crying,
angry, shocked, surprised, embarrassed, smug, worried, determined; `--add "winking"` for more) and
three noses, each as an edit of the same bust. The edits are lined up with the bust, the eyes (with
brows) and mouth are found where the expressions differ from it, and each is cut out as a
feathered patch, colour-matched to the bust's skin. About 13 minutes.

In the portal pick an outline, eyes, nose and mouth and the picture updates; drag (or the arrow
keys) to move the part you last picked. If a part sits wrong, tick *Edit face boxes* and drag the
boxes (corner to resize): on outline 1 that cuts the parts again. *Save* puts the picture in
`portrait/export/<name>.png` and remembers the choices (click a saved one to load it); *Save every
expression* does each expression's eyes and mouth on the chosen outline. *Download all* or the zip
links give the sprites, the portrait or everything.

## Voice avatars for Open WebUI: `makevrm`

```sh
makevrm knight                  # out/knight/knight.vrm, in a few seconds
makevrm knight --mouth 1.4      # open the jaw wider
makevrm knight --no-mouth       # no lip sync
```

Turns a rigged character from `make3d` or `art3d` into a VRM 1.0 avatar, the format
Open WebUI shows instead of the voice orb in voice calls (Standard and Realtime). Upload it in
Open WebUI under **Workspace › Models › edit a model › Voice avatar**. In the portal, open
the model in the library and press **Make voice avatar**. The `.vrm` should also load in other
VRM 1.0 apps, but only Open WebUI's checks have been run on it.

- **Template humans** (`make3d --body human`) go through `human_vrm.py`: they already have
  a T-pose and the ARKit face shapes, so `aa`/`ih`/`ou`/`ee`/`oh` are the visemes (teeth and
  tongue move with the lips), the moods are ARKit mixes, and `lookUp/Down/Left/Right` turn the
  eyes, so the avatar's gaze can follow the camera. Textures go in as JPEG (about 7 MiB).
  The points below are about TRELLIS characters.
- **Hands clear of the clothes** (template humans; also `bin/fitclips <name>`). A clip only says
  how the bones turn, so on wide hips or a full skirt a resting hand can end up inside. After
  the clips are written, each is played on the avatar and an arm that goes in is swung out
  from the shoulder, smoothly and just far enough. In a character pack the clips are fitted to
  the avatar and all its outfits. What was added is noted in the clip and taken out before it
  is fitted again, so nothing builds up.
- **Quality check** (template humans; also `bin/checkavatar <name>`). After the clips are
  written, the avatar is played through every one of them with three-vrm, swinging hair and
  skirts included, and its mesh is measured at three moments of each: skin showing through
  clothes, cut edges of the body, holes, stretched or loose cloth, and hands or long hair sunk
  into the clothes. It takes about 10 seconds. The log lists what it found, `<name>-check.png`
  shows the worst moments with the spots circled, and `<name>-check.json` has them all. It's
  advice: the avatar is made either way. `--no-check` skips it; `checkavatar --strict` exits 1
  if it finds anything. A character pack is checked again with its own clips in the Preview
  pictures step (`pack/check.png`).
- **T-pose rest.** VRM players expect a T-pose and put the arms down themselves, so the
  arms are raised into a T-pose, and that becomes the rest pose. The model's own `.glb`/`.fbx` stay in A-pose.
- **Mouth.** TRELLIS meshes have no separate lips or mouth inside, so the mouth is a jaw
  drop: the chin and lower lip swing down around a hinge placed from the face landmarks
  the rigger found. It's bound to the VRM `aa` expression, which Open WebUI drives from
  the speech volume. Helmets and masks move with the jaw too. `--no-mouth` leaves it out,
  and Open WebUI then moves the body to the speech instead.
- **Eyes that blink.** The eyes are cut open along the face landmarker's outlines and get
  eyeballs behind them: a white, a pupil, and an iris in the colour of the concept picture's
  eyes (dark brown when that can't be read, e.g. under a fringe). They sit back far enough
  that the lids and cheeks cover their edges, follow the head, and `blink`, `blinkLeft`,
  `blinkRight` and the squinting moods close the lids over them. They don't look around:
  gaze still turns the head only.
- **A mouth that opens.** The face is painted on, with no opening, so dropping the jaw used
  to stretch the lips down the chin. The front of the face is now split into smaller polygons
  (`--face-cuts 2`, a few thousand extra vertices) and cut along the line between the painted
  lips, corner to corner, with a dark mouth and upper teeth behind. Closed, the cut doesn't
  show; for `aa`, `oh`, `ee` and the others the lower lip and chin swing down (11° at full
  `aa`) and the mouth opens, widest in the middle. `--face-cuts 0` gives the old stretch.
- **Face expressions.** The face is one painted surface, so expressions are smooth
  deformations placed with MediaPipe's face landmarker on a close-up render (eyelids, brows,
  lip corners; falls back to the rigger's body landmarks): `blink`, `blinkLeft`, `blinkRight`,
  moods `happy`, `angry`, `sad`, `relaxed`, `surprised` (Utsuwa's mood face and the LLM's
  emotion flashes), and mouth shapes `aa`, `ih`, `ou`, `ee`, `oh` (lip sync). Glasses or a
  mask that are part of the head mesh bend with the brows. `--no-expressions` keeps only the
  jaw. Check them with `tools/vrma_preview.py <name> --expressions -o faces.png`.
- **Feet on the floor.** The avatar stands at y = 0 with its hips over the origin, as VRM
  apps expect (animation hip movement is scaled by the rest hip height).
- `<name>-vrm.png` shows the T-pose and the face with the mouth closed and open
  (as far as Open WebUI opens it). Check the arms and the jaw there.
- **Body animations.** Open WebUI has one built-in idle, which it plays in every state, so
  without clips of its own the avatar looks the same listening as idle. `makevrm` also
  writes VRMA 1.0 clips to `<name>/voice-animations/` (`tools/vrma.py`):
  - `idle`, `listening` (leans in, head tilted, small nods) and `speaking` (talking hands,
    head and torso movement). Upload each to its state under Voice avatar.
  - Gestures: `wave`, `nod`, `head_shake`, `shrug`, `think`, `bow`, `clap`. Add each with
    its name and the description in `openwebui.json` (which also says which clip goes to
    which state); the chat model reads the description
    and plays the gesture through a `play_animation` tool when it fits.

  A character pack (`makepack`) puts its text-to-motion clips in the same folder: those win
  where the names match and `makevrm` never overwrites them, and the hand-keyed clips fill in
  any state or gesture the pack doesn't have. `openwebui.json` then lists the combined set.
  A clip in `charpack.yaml` with a hand-keyed clip's id and no prompt uses that one (the nod does:
  Kimodo's is more of a bow).

  The clips are retargeted by bone name, so they work on any VRM. `--arms 65` holds the arms
  further from the body (bulky armour or wide sleeves); `--no-animations` skips them. The
  portal lists them on the model's page, with a Copy button for each description.
- Open WebUI limits avatars to 25 MiB. A default 30k-triangle model with 2048 textures
  comes out at 7–10 MiB.
- The VRM licence fields say personal, non-commercial use by the author; edit them in a
  VRM editor if you'll share the avatar.

## Animations from text: `makevrma`

```sh
makevrma "a person waves with the right hand" --id wave --seconds 3
makevrma "a person stands relaxed, shifting weight" --id idle_sway --seconds 8 --loop
makevrma "a person nods twice" --id nod --preview knight     # + contact sheet on knight.vrm
makevrma --batch clips.json --out-dir out/mira/voice-animations
```

Text → VRM animation (`.vrma`, VRMA 1.0) for any VRM avatar: Utsuwa emotes and idles, Open
WebUI voice-avatar states and gestures, and other three-vrm apps. The motion comes from NVIDIA
**Kimodo** (SOMA RP v1.1, NVIDIA Open Model License, commercial use allowed) running through
[kimodo.cpp](https://github.com/localai-org/kimodo.cpp) on Vulkan; `makevrma` maps its
30-joint skeleton onto the VRM humanoid bones and writes the file itself.

- **Prompts:** plain physical wording works best, "a person ...". At most 10 s per clip
  (30 fps). About 10-20 s per clip here, plus ~5 s to load the models once per run.
- **Loops:** `--loop` (idles) generates a little extra and blends it into the start, so the
  last frame flows into the first.
- **In place:** walking and drifting are removed (the hips keep their height) and the clip
  starts facing forward. `--keep-root` keeps the travel.
- **Hands:** Kimodo doesn't move fingers, so the clips hold a relaxed curl (`--no-fingers`
  leaves them flat).
- **Ids** start with a letter, then a-z, 0-9, `_` (fits both Open WebUI gesture names and
  Utsuwa action ids). Each clip also gets `<id>.json` with its prompt, seed and settings;
  another `--seed` gives a different take.
- **Preview:** `--preview <model or .vrm>` (or `tools/vrma_preview.py VRM clips... -o out.png`)
  plays the clips on an avatar with three-vrm in headless Firefox and saves a contact sheet.
- `tools/vrma.py` (used by `makevrm`) still makes the hand-keyed voice-call clips; `makevrma`
  is for anything you can describe.

**Setup** (once; needs a compiler, which runs in a toolbox so the system stays clean):

```sh
toolbox create -y kimodo
toolbox run -c kimodo sudo dnf install -y gcc-c++ cmake ninja-build vulkan-headers \
    vulkan-loader-devel glslc spirv-headers-devel python3-huggingface-hub
git clone --recursive https://github.com/localai-org/kimodo.cpp ~/apps/kimodo.cpp
cd ~/apps/kimodo.cpp
toolbox run -c kimodo sh -c 'cmake --preset release && cmake --build --preset release'
toolbox run -c kimodo scripts/download_gguf_weights.sh --output "$PWD" --model soma-rp-v1.1
```

That's ~8.7 GB of weights (1.1 GB motion model, 7.6 GB Q8 Llama-3 text encoder). The built
`kmd-generate` runs on the host; set `KIMODO_DIR` if it lives elsewhere.

## Character packs: `makepack`

```sh
makepack --init mira          # out/mira/charpack.yaml from templates/charpack.yaml; edit it
makepack mira                 # build out/mira/pack/
makepack mira --only animations,previews    # redo parts
```

One YAML file describes a companion; `makepack` builds everything a VRM app can use with it:
the avatar (`make3d`/`art3d` → `makevrm` with expressions), extra outfits ("looks": Flux
redraws the concept picture in the new clothes, `make3d` rebuilds it), animations
(`makevrma`: idles, thinking, listening, speaking, emotes with the names and descriptions the
chat model picks them by; written to `out/<name>/voice-animations/` alongside `makevrm`'s
hand-keyed clips, which fill in any Open WebUI state or gesture the pack leaves out), backgrounds (`makeimage`), a voice sample (your clip, or MOSS-TTS from a
description), the persona text, previews, and a `README.md` with upload steps for **Utsuwa**
and **Open WebUI** voice calls (`utsuwa.json`, `openwebui.json` hold the same settings as data).
Everything except the clips goes to `out/<name>/pack/`; the zip download has both.

Listening (Open WebUI) and thinking (Utsuwa) are separate clips: a hand on the chin while you
talk looks odd. Kimodo takes the word "listening" literally (a hand cupped to the ear), so the
template describes the posture instead: arms relaxed, nodding now and then.

Parts: `model, vrm, looks, animations, backgrounds, voice, persona, previews`. An existing
model is kept unless `--rebuild-model`; looks likewise with `--rebuild-looks`; `--clips wave,nod`
with `--only animations` remakes just those clips. A full pack with one look takes about
30 minutes from a description (two 3D models), or 14 from an existing character. The progress
bar and time estimate follow what each part will actually do (`makepack.plan`), so a part with
nothing to do, like a model that's already built, doesn't count.

**In the portal: Characters.** The same packs from any browser: a short form starts a pack
(from a description or a rigged character in the library), and each pack's page has a live 3D
view (three-vrm, drag to turn, Face for a close-up) that plays every clip and expression, all
outfits, **Another take** per clip (a new seed, ~20 s), build buttons for everything or single
parts, a settings editor for every field in `charpack.yaml` (saving rewrites the file without
its comments; your own voice clip and art are file pickers: any common audio format, stored as
`voice-reference.wav` next to the settings, and the picture as `art.<ext>`), the voice sample, and a zip download of the pack.

## Music and sound effects: `makesound`

```sh
makesound "a heavy wooden door creaking open in a stone castle" --seconds 4
makesound "sword clash, two steel blades" --seconds 2 --takes 3
makesound --music "calm tavern folk, lute and flute, loopable" --seconds 60
makesound --music "upbeat pop, female vocals" --lyrics song.txt --seconds 90
```

Through Lemonade's `/audio/generations`: sound effects with `MOSS-SoundEffect`, music with
`ACE-Step-Music` (instrumental, or sung with `--lyrics`: a file or text with `[verse]`,
`[chorus]` tags). Download them once: `lemonade pull MOSS-SoundEffect` / `lemonade pull ACE-Step-Music`.
Output in `out/sound/<name>/`: `.wav` and `.ogg` (Vorbis; small and loops cleanly in game engines).
A sound effect takes ~3 minutes on the development laptop, whatever its length.

## More make3d options

- `--options 4` makes 4 concept images and stops. Pick one, then
  `make3d --image ~/3d/out/<name>/concept-option-2.png --name <name>`
- `--image my-art.png` starts from your own concept art (front view, plain background;
  for characters: A- or T-pose, empty hands with fingers spread and gaps between them,
  or the hands get a single bone each).
- `--raw ~/3d/out/<name>/raw.glb --name <name>` redoes only the Blender steps (~1 min).
- `--preset npc` etc. (see [Asset presets](#asset-presets---preset)), or set `--tris 15000` / `--tex 1024` directly; `--height 2.4` for big creatures.
- `--resolution` 512 (props default), 1024 (characters default) or 1536. 1536 takes ~2× longer for little gain (see presets). A RAM watchdog stops TRELLIS above 14 GB so it can't crash Lemonade; if that happens, retry at 512.
- `--seed N` for a different take.
- `--no-rig` skips the skeleton.

**Matching the face (`--face`, or "Match the face closely" in the portal).** By default the
redraw keeps the outfit and colours but often gives a generic face, because the face is a small
part of a full-body picture. With `--face`:
- Flux also gets a 512 px close-up of the face (cropped using the pose detector's face points)
  and a detailed face description from the vision model.
- Each candidate's face is rated for likeness against the original (0–10) and ranked on that as
  well as on the pose.

In a test with the ranger art, likeness went from 7, 7 and 4 to 7, 8 and 7, and the hair colour
came out right where it hadn't before. It adds about a minute. `face-ref.png` and
`pose-option-N-face.png` are saved so you can compare. The 3D model still loses fine facial
detail, because TRELLIS sees the face at only a few dozen pixels. Use it on real people only with
their permission.

## Pose templates (`~/3d/templates/`)

`a-pose-male`, `a-pose-female`, `a-pose-stocky`, `t-pose-male`, `t-pose-female`.
The concept copies the template's pose **and body build**, so pick the closest one.
All were generated with Flux (`tools/make_templates.py`), so they're free to use.

**A-pose or T-pose?** Use the A-pose (the default) unless your engine or animation pack needs a T-pose.
- In an A-pose the shoulders are close to how they rest, so they deform better when animated.
- The A-pose figure is tall and narrow (640×1024), so TRELLIS gets more pixels on the body,
  face and hands. The arms-out T-pose needs a square 1024×1024 image, so the figure is smaller in it.
- The T-pose leaves the armpits fully open, which helps with very bulky arms or capes.
- Unity, Unreal and Mixamo retarget animations from either pose.
`templates/test-only/` (not in git) holds a watermarked stock image used for early testing: don't use it for real assets.

## The rig

52 bones with Mixamo-style names (`Hips`, `Spine`, `LeftArm`, `LeftHandIndex1`, …),
which Unity (Humanoid), Unreal (IK Retargeter) and Godot (SkeletonProfileHumanoid)
recognise, so you can retarget standard animation libraries onto it.
Body joints come from pose detection (MediaPipe) on a front render; fingers from the
mesh shape. If fingers can't be found (mittens, claws, fused fingers), the hand gets a
single bone. Check `<name>-joints.png` and pose it in Blender before relying on it.

## Web portal: `portal`

Everything below also runs from a browser, from any machine on your network: forms for
each tool, a job queue with live logs, a library with 3D, video and audio previews, and a
storyboard editor (edit keyframe and segment text, redraw single keyframes, render).

In the library you can rename or delete anything. Renaming changes the folder and the files named
after it (`knight.glb` becomes `hero.glb`), but not the textures, because the `.blend` files point
at them by name. Delete moves the item to the desktop Trash (`~/.local/share/Trash`) on the
portal machine, so it can be restored from the file manager. Anything a job is still working on
can't be renamed or deleted until the job finishes.

```sh
./setup.sh --portal                  # installs the make3d-portal user service (127.0.0.1:7870)
portal --set-password                # choose the login password (8+ characters)
systemctl --user start make3d-portal
```

Then open `http://localhost:7870/` on this machine.

- **Layout.** The menu has one item per thing you make (3D model, Images, 2D characters,
  Video, Sound), then Library, Jobs and Settings. A switch at the top of a page picks how
  you make it (3D model: from a description or from an image; Images: draw or describe a
  picture; Video: one clip, plan a storyboard, render a storyboard; Library: files or LoRAs).
  Forms show only the settings that change what you get; the rest are under **Advanced**,
  which stays closed but lists what you changed in it.
- **3D model.** *From a description* always draws its own concept, with characters in an
  A-pose. *From an image* asks what the image is:
  - a character in any pose: redrawn onto a pose template, as with `art3d`
  - a character already in an A- or T-pose: used as-is
  - an object or structure: used as-is

  The **Concept** menu on *From a description* decides when you choose: by default it draws
  2 concepts and stops (about a minute), so a bad concept doesn't cost a 15-minute build.
  Pick one with **Make 3D from this** on the job page and the build starts with the settings
  you chose (asset type, height, triangles, textures). It can also draw 4, or draw 1 and build
  straight away. *From an image* has the same choice as **Pose redraw**: use the best of 3
  automatically (default), or draw 3 or 6 and pick yourself.
- **Next steps.** A built model's library page has buttons to put it in a picture, a video
  or a storyboard (as a `<reference>`), make or remake its voice avatar, and *Make another
  version*: the form it was made with, filled in again under a new name, so the original stays.
- **Video from a prompt or a storyboard.** The Video page makes one clip from a prompt, or
  switch to *Render a storyboard* to render one of your storyboards into a multi-shot scene.
  That tab shows its keyframes and warns about missing or WEAK ones, with the same render options
  as the storyboard page (shots mode: draft, takes, re-render shots, music bed, ambience;
  continuous mode: draft, keyframe strength, re-render segments, music bed).
- **Timeline (shots mode).** Under the render form on a storyboard page. Each shot is a
  block sized by its length, drawn over its take's motion (orange) and sound (blue). Weak
  shots have a red border, and hatching shows an end the cut trimmed automatically.
  - Drag a block's left edge to change where the shot starts in its take, or its right edge
    to change its length. Striped red means it's longer than the take, so it needs a re-render.
  - Click a block for its cut-in, length, cut previews and *Re-render this shot*.
  - Click the mark between two blocks to set a dissolve or a J/L sound overlap.
  - *Preview this cut* joins 1.5 s either side straight away.
  - *Save and re-cut* queues a re-join, which takes seconds. Picking another take also re-joins.
- **Live updates.** The portal pushes job and storyboard changes to open pages over one
  server-sent-events connection (`/api/events`), so pages don't poll. The Jobs list, the job
  counter, the Library and storyboard pages update by themselves. Only a job's log is fetched
  every few seconds while you watch it.
- **Storyboard page.** It shows new keyframes, check results and rendered videos as soon as a
  job finishes, without a reload, leaving any text you're editing alone. A banner shows jobs
  working on that storyboard. Each keyframe has its own redraw panel:
  - Redrawing uses the text as currently typed, saving it first.
  - An optional one-off direction can be added.
  - *New drawing* draws the keyframe again from scratch.
  - *Adjust this image* edits the current keyframe as the direction says (e.g. "make the sky
    blood red"), keeping its composition.

  *Undo redraw* swaps back to the previous version; pressing it again swaps forward. On the
  command line: `storyboard frames NAME --only 2 --note "..." [--adjust]`.

  In shots mode each shot card also has its size, camera move, length, who's in it, the
  first-frame description, the action, an optional spoken line (speaker and words) and its
  sound. The scene's ambience is at the top. Once rendered, a card shows every take with its
  score. The one in use is outlined, and *Use this* on another take switches to it and
  re-joins the video (only the join runs, so it's quick). The animatic appears with the videos.
- **Jobs** run one at a time because they share the GPU. They keep running if you close the
  browser, and their logs are kept in `out/portal/jobs/`. A job that was running when the
  portal restarted shows as *interrupted*.
- **Lemonade address and key** are set on the Settings page, which tests the connection and
  lists any models that are missing. Every job gets that address and key, so the portal can
  use a Lemonade server on another machine. Leave the address empty to use this machine;
  with no key saved, it uses `~/.config/lemonade/api-key`. Video always renders on the
  portal's own GPU (`makevideo` and `storyboard render` don't go through Lemonade).
- **Settings** are stored in `~/.config/make3d/portal.json` (readable by you only): the
  password hash, the Lemonade address and any key you saved.
- **3D previews** use Google's `<model-viewer>`, which the viewer's browser loads from
  cdn.jsdelivr.net. Without internet access the page offers the `.glb` file as a download instead.

**Reaching it from other machines.** The portal only listens on this machine. Put an HTTPS
reverse proxy in front of it, so the password and cookies aren't sent in clear. With Caddy:

```
https://your-host {
	redir /make3d /make3d/
	handle_path /make3d/* {
		reverse_proxy 127.0.0.1:7870 {
			header_up X-Forwarded-Prefix /make3d
		}
	}
}
```

The portal works under a path like `/make3d/` (set `X-Forwarded-Prefix` as above) or at the
root of its own site. On a trusted network you can serve it directly instead: set
`PORTAL_HOST=0.0.0.0 ./setup.sh --portal` and open the port in your firewall
(`sudo firewall-cmd --add-port=7870/tcp --permanent && sudo firewall-cmd --reload` on Fedora). It's
plain HTTP then.

If the service should keep running while you're logged out, run
`sudo loginctl enable-linger $USER` once.

## Tools (`~/3d/tools/`)

| Script | Runs in | Does |
|---|---|---|
| `make3d.py` | system Python | The whole chain (the `make3d` command) |
| `art3d.py` | system Python | Your art → posed concept → `make3d` (the `art3d` command) |
| `makevideo.py` | system Python | Prompt/image → video with sound via `sd-cli` (the `makevideo` command) |
| `storyboard.py` | system Python | Idea → shot list → keyframes → stitched long video (the `storyboard` command) |
| `charlora.py` | system Python (trains in `~/apps/lora-train`) | LoRAs (character, object, style): training sets from your pictures or a storyboard cast member, vision-model captions, ai-toolkit training on FLUX.2 Klein base 4B, install |
| `loras.py` | system Python | LoRA projects (`out/loras/`) and installed LoRAs, shared by charlora, makeimage and the portal |
| `make2d.py` | project venv (re-runs itself there) | 2D characters: concept art, platformer sprite sets at classic sizes, visual-novel portrait parts |
| `makeimage.py` | system Python | Text (and reference images or a character LoRA) → pictures with Flux (the `makeimage` command) |
| `annotate.py` | system Python | Image → prompt for 2D, 3D, character, video or style, with the vision model (the `annotate` command) |
| `imagemodels.py` | system Python | Z-Image Turbo NSFW and Chroma1-HD Flash through sd-cli for `makeimage --model` |
| `fluxcli.py` | system Python | Flux.2 Klein through sd-cli with LoRAs (Lemonade's image endpoint can't take one) |
| `shots.py` | system Python | Shots mode for `storyboard`: shot-list planner, first frames with a location plate, animatic, per-shot takes ranked by the vision model, the join (automatic cut points, dissolves, J/L sound overlaps, colour matching, ambience) |
| `makesound.py` | system Python | Music and sound effects via Lemonade (the `makesound` command) |
| `portal.py` | system Python | Web portal for all of the above (the `portal` command; page in `portal/`) |
| `lemon.py` | system Python | Calls Lemonade: Flux generate/edit, TRELLIS |
| `styles.py` | system Python | The `--style` looks for make3d and art3d concept prompts |
| `img2glb.py` | system Python | Just image → raw .glb |
| `gameready.py` | Blender | Scale, voxel rebuild, decimate, xatlas UVs, texture transfer, export |
| `rig.py` | Blender | Skeleton, finger detection, skin weights, export |
| `makevrm.py` | system Python | Rigged model → Open WebUI voice avatar (the `makevrm` command) |
| `vrm_export.py` | Blender | T-pose rest, feet on the floor, face expressions, VRM 1.0 humanoid, check render |
| `human_spec.py` | venv | `--body human`: concept → `human-spec.json` (vision model, measured colours, face portrait) |
| `face_profile.py` | venv, Blender | `--side`: side photo → outline, head tilt, the profile's shape, the hair's edge |
| `human_build.py` | Blender + MPFB | `--body human`: spec → template human (body, face fit and paint, hair, clothes, face shapes, T-pose) |
| `human_hair.py` | Blender | Grown hair for `human_build.py`: strands, waves, colours and parting from the portrait |
| `human_vrm.py` | Blender | Template human → VRM (ARKit/viseme expressions, lookAt) |
| `vrmpack.py` | any Python | Shared VRM pieces: bone map, meta, GLB packing |
| `facepaint.py` | Blender | Paints the concept's face onto a TRELLIS model's texture (the `facepaint` command) |
| `face_warp.py` | venv | Landmark-by-landmark warp of one face onto another picture of a face |
| `face_landmarks.py` | venv | MediaPipe face landmarker on a close-up render (eyelids, brows, lips) |
| `makevrma.py` | system Python | Text → `.vrma` via Kimodo (the `makevrma` command) |
| `vrma_preview.py` | system Python + Firefox | Plays `.vrma` / expressions on a VRM with three-vrm, contact sheet |
| `makepack.py` | system Python | Character pack from `charpack.yaml` (the `makepack` command) |
| `detect_joints.py` | `~/3d/venv` | MediaPipe body/hand joints on an image |
| `xatlas_unwrap.py` | `~/3d/venv` | Overlap-free UV unwrap |
| `preview.py` | Blender | 4-view turnaround render |
| `pose_test.py` | Blender | Renders a rig with the skeleton drawn + a test pose |
| `open_in_blender.py` | Blender GUI | Open a model ready to inspect |
| `make_templates.py` | system Python | Generate new pose template candidates |

Blender 5.2.4 LTS (portable) is at `~/apps/blender` (override with `BLENDER=/path/to/blender`).
The venv uses Blender's Python 3.13 because MediaPipe doesn't support newer Pythons yet.
The scripts find the venv, models and templates relative to the repo, so it can live anywhere;
the docs assume `~/3d`.

## Troubleshooting

| Message | Fix |
|---|---|
| `can't reach Lemonade at …` | Lemonade isn't running (`lemonade status`), or `LEMONADE_URL` is wrong. A remote server needs `host=0.0.0.0` and the port open ([docs/lemonade.md](docs/lemonade.md)). |
| `HTTP 401 … API key` | The key in `~/.config/lemonade/api-key` doesn't match the server's. Write it with `printf`, not `echo` (no trailing newline). |
| `HTTP 404` … `model_not_found` | The model name isn't known to the server. Check `IMAGE_MODEL`/`MODEL_3D` aren't set to something else, and that the server's Lemonade is 2026.47.1 or newer. |
| `TRELLIS used more than 14 GB of RAM` | The watchdog stopped it to protect Lemonade. Retry with `--resolution 512` or a simpler image. |
| `make3d: command not found` | `~/.local/bin` isn't on your PATH (Setup step 4), or run `~/3d/bin/make3d`. |
| `Blender is missing system libraries` (setup) | Install the listed libraries with your package manager; usually `libX11`, `libXi`, `libXxf86vm`, `libXfixes`, `libXrender`, `libxkbcommon`, `libSM`, `mesa-libGL` / `libgl1` and `vulkan-loader` / `libvulkan1`. |
| `rig.py failed` … `no body found` | Pose detection couldn't see a person in the front view. Check `concept.png` is a full-body front view; try `--seed` for another concept, or `--no-rig`. |
| `could not separate 5 fingers; hand gets a single bone` | Fingers weren't spread in the concept. Try another `--seed` or `--options 4` and pick one with open hands. |
| art3d: `vision model unavailable` | The chat model isn't downloaded, or another chat model is loaded in its place. It carries on without a description; add details with `--hint`. |
| `rig.py failed` / `preview.py failed` with a GPU or OpenGL error | Blender couldn't render. It needs a working GPU driver and a desktop session; check `vulkaninfo --summary`. |
