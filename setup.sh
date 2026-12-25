#!/usr/bin/env bash
# One-time setup on a new Linux x86-64 machine. Safe to re-run.
#   ./setup.sh            3D pipeline (make3d, art3d)
#   ./setup.sh --video    also download the LTX-2.3 video models (~26 GB) for makevideo
#   ./setup.sh --image-models   also download Z-Image Turbo NSFW and Chroma1-HD Flash (~22 GB) for makeimage
#   ./setup.sh --portal   also install the web portal as a systemd user service
#   (flags combine: ./setup.sh --video --portal)
# Installs: portable Blender (unless BLENDER points at one), a Python venv built from
# Blender's Python, the MediaPipe models, and the make3d/art3d commands in ~/.local/bin.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
BLENDER_VER=5.2.4
BLENDER_SERIES=5.2
APPS="${APPS:-$HOME/apps}"
VIDEO=0; PORTAL=0; IMAGES=0
for a in "$@"; do
    case "$a" in
        --video) VIDEO=1 ;;
        --image-models) IMAGES=1 ;;
        --portal) PORTAL=1 ;;
        *) echo "unknown option $a (use --video, --image-models and/or --portal)"; exit 1 ;;
    esac
done

say() { printf '\n== %s\n' "$*"; }

[ "$(uname -sm)" = "Linux x86_64" ] || { echo "Only Linux x86-64 is supported (this is $(uname -sm))"; exit 1; }
for c in curl tar xz sha256sum python3; do
    command -v "$c" >/dev/null || { echo "Missing '$c': install it with your package manager"; exit 1; }
done

# 1. Blender
if [ -n "${BLENDER:-}" ]; then
    say "Blender: using \$BLENDER=$BLENDER"
    BLENDER_DIR="$(dirname "$(readlink -f "$BLENDER")")"
else
    BLENDER_DIR="$APPS/blender-$BLENDER_VER-linux-x64"
    if [ ! -x "$BLENDER_DIR/blender" ]; then
        say "Blender $BLENDER_VER: downloading (~400 MB) to $APPS"
        mkdir -p "$APPS/dl"
        base="https://download.blender.org/release/Blender$BLENDER_SERIES"
        tarball="blender-$BLENDER_VER-linux-x64.tar.xz"
        curl -fL --progress-bar -o "$APPS/dl/$tarball" "$base/$tarball"
        curl -fsSL -o "$APPS/dl/blender-$BLENDER_VER.sha256" "$base/blender-$BLENDER_VER.sha256"
        (cd "$APPS/dl" && grep " $tarball\$" "blender-$BLENDER_VER.sha256" | sha256sum -c -)
        tar -xJf "$APPS/dl/$tarball" -C "$APPS"
    else
        say "Blender $BLENDER_VER: already in $BLENDER_DIR"
    fi
    ln -sfn "$BLENDER_DIR" "$APPS/blender"
fi

# Blender needs the usual desktop graphics libraries (X11, OpenGL, Vulkan, xkbcommon)
missing="$(ldd "$BLENDER_DIR/blender" 2>/dev/null | awk '/not found/ {print $1}' | tr '\n' ' ')"
if [ -n "$missing" ]; then
    echo "  Blender is missing system libraries: $missing"
    echo "  Install your distro's packages for them (see README, 'Troubleshooting'), then re-run."
    exit 1
fi
"$BLENDER_DIR/blender" -b --factory-startup --python-expr "import bpy" >/dev/null 2>&1 \
    || { echo "  Blender failed to start in background mode; run $BLENDER_DIR/blender -b to see why"; exit 1; }

# 2. venv from Blender's Python (MediaPipe needs Python <= 3.13)
BPY="$(ls "$BLENDER_DIR"/*/python/bin/python3.* 2>/dev/null | grep -v config | head -1)"
[ -x "$BPY" ] || { echo "Blender's Python not found under $BLENDER_DIR"; exit 1; }
if [ ! -x "$ROOT/venv/bin/python" ]; then
    say "venv: creating from $BPY"
    "$BPY" -m venv "$ROOT/venv"
fi
say "venv: installing packages"
"$ROOT/venv/bin/python" -m pip install -q --upgrade pip
"$ROOT/venv/bin/python" -m pip install -q -r "$ROOT/requirements.txt"

# 3. MediaPipe models
mkdir -p "$ROOT/models"
mp="https://storage.googleapis.com/mediapipe-models"
for m in "pose_landmarker/pose_landmarker_heavy/float16/latest/pose_landmarker_heavy.task" \
         "hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task" \
         "face_landmarker/face_landmarker/float16/1/face_landmarker.task"; do
    f="$ROOT/models/$(basename "$m")"
    [ -s "$f" ] || { say "model: $(basename "$m")"; curl -fL --progress-bar -o "$f" "$mp/$m"; }
done

# 3a. Template humans (make3d --body human): the MPFB add-on (MakeHuman for Blender, GPL) and
# MakeHuman's CC0 assets: skins, eyes, hair, clothes, and the ARKit face units and visemes
MPFB_VER=2.0.18
MPFB_SHA=c075b3e9b94b8e5556a5f03f4653602d02ea306de08126e8f55ed6dee28a2dad
MPFB_USER="$HOME/.config/blender/$BLENDER_SERIES/extensions/.user/user_default/mpfb/data"
mkdir -p "$APPS/dl/mpfb"
if [ ! -d "$HOME/.config/blender/$BLENDER_SERIES/extensions/user_default/mpfb" ]; then
    say "MPFB $MPFB_VER: downloading and installing into Blender"
    zip="$APPS/dl/mpfb/mpfb-$MPFB_VER.zip"
    curl -fsSL -o "$zip" "https://extensions.blender.org/download/sha256:$MPFB_SHA/add-on-mpfb-v$MPFB_VER.zip"
    echo "$MPFB_SHA  $zip" | sha256sum -c - >/dev/null
    "$BLENDER_DIR/blender" -b --factory-startup --command extension install-file -r user_default -e "$zip" >/dev/null
fi
mkdir -p "$MPFB_USER"
for pack in "asset_packs/makehuman_system_assets/makehuman_system_assets_cc0.zip:skins" \
            "functional/faceunits01.zip:targets/faceunits" "functional/visemes02.zip:targets/visemes"; do
    url="https://files.makehumancommunity.org/${pack%%:*}"; marker="$MPFB_USER/${pack##*:}"
    if [ ! -d "$marker" ]; then
        say "MakeHuman assets: $(basename "$url")"
        curl -fL --progress-bar -o "$APPS/dl/mpfb/$(basename "$url")" "$url"
        (cd "$MPFB_USER" && unzip -qo "$APPS/dl/mpfb/$(basename "$url")")
    fi
done

# 3b. Video models (optional)
if [ "$IMAGES" = 1 ]; then
    # makeimage --model zimage / chroma (Z-Image's text encoder is Lemonade's Qwen3-4B for Flux)
    I="$ROOT/models/image"; mkdir -p "$I"
    H=https://huggingface.co
    for pair in "flux1-ae.safetensors $H/Comfy-Org/z_image_turbo/resolve/main/split_files/vae/ae.safetensors" \
                "z_image_turbo_nsfw_v2-Q8_0.gguf $H/lesliemore/z-image-turbo-nsfw-v2-GGUF/resolve/main/z_image_nsfw_v2-Q8_0.gguf" \
                "Chroma1-HD-Flash-Q8_0.gguf $H/silveroxides/Chroma1-Flash-GGUF/resolve/main/Chroma1-HD-Flash-Q8_0.gguf" \
                "t5-v1_1-xxl-encoder-Q8_0.gguf $H/city96/t5-v1_1-xxl-encoder-gguf/resolve/main/t5-v1_1-xxl-encoder-Q8_0.gguf"; do
        set -- $pair
        [ -s "$I/$1" ] && continue
        say "image model: $1"
        curl -fL -C - --retry 5 --progress-bar -o "$I/$1.part" "$2" && mv "$I/$1.part" "$I/$1"
    done
fi

if [ "$VIDEO" = 1 ]; then
    V="$ROOT/models/ltx2"; mkdir -p "$V"
    L=https://huggingface.co/unsloth/LTX-2.3-GGUF/resolve/main
    G=https://huggingface.co/unsloth/gemma-3-12b-it-qat-GGUF/resolve/main
    for pair in "ltx-2.3-22b-distilled-1.1-Q4_K_M.gguf $L/distilled-1.1" \
                "ltx-2.3-22b-distilled_embeddings_connectors.safetensors $L/text_encoders" \
                "ltx-2.3-22b-distilled_video_vae.safetensors $L/vae" \
                "ltx-2.3-22b-distilled_audio_vae.safetensors $L/vae" \
                "gemma-3-12b-it-qat-UD-Q4_K_XL.gguf $G"; do
        set -- $pair
        [ -s "$V/$1" ] && continue
        say "video model: $1"
        curl -fL -C - --retry 5 --progress-bar -o "$V/$1.part" "$2/$1" && mv "$V/$1.part" "$V/$1"
    done

    # stable-diffusion.cpp with DGL scripting (storyboard's continuous mode). Lemonade's
    # bundled sd-cli is older. Pinned build + checksum; tested on Strix Halo (RADV).
    SD_TAG=master-1122-3b12781
    SD_ZIP=sd-master-3b12781-bin-Linux-Ubuntu-26.04-x86_64-vulkan.zip
    SD_SHA=3dc9fe15167891535991f799d7db40017771e47f047b3dff4fe92238d7ff8b34
    SD_DIR="$APPS/sd-cpp-$SD_TAG"
    if [ ! -x "$SD_DIR/sd-cli" ]; then
        say "stable-diffusion.cpp $SD_TAG (DGL) -> $SD_DIR"
        mkdir -p "$SD_DIR"
        curl -fL --retry 5 --progress-bar -o "$SD_DIR/$SD_ZIP" \
            "https://github.com/leejet/stable-diffusion.cpp/releases/download/$SD_TAG/$SD_ZIP"
        echo "$SD_SHA  $SD_DIR/$SD_ZIP" | sha256sum -c -
        python3 -I -m zipfile -e "$SD_DIR/$SD_ZIP" "$SD_DIR"
        rm -f -- "${SD_DIR:?}/${SD_ZIP:?}"
        chmod +x "$SD_DIR/sd-cli" "$SD_DIR/sd-server"
    fi
fi

# 4. Commands
mkdir -p "$HOME/.local/bin"
ln -sfn "$ROOT/bin/make3d" "$HOME/.local/bin/make3d"
ln -sfn "$ROOT/bin/art3d" "$HOME/.local/bin/art3d"
ln -sfn "$ROOT/bin/makevideo" "$HOME/.local/bin/makevideo"
ln -sfn "$ROOT/bin/makesound" "$HOME/.local/bin/makesound"
ln -sfn "$ROOT/bin/makevrm" "$HOME/.local/bin/makevrm"
ln -sfn "$ROOT/bin/makevrma" "$HOME/.local/bin/makevrma"
ln -sfn "$ROOT/bin/checkavatar" "$HOME/.local/bin/checkavatar"
ln -sfn "$ROOT/bin/fitclips" "$HOME/.local/bin/fitclips"
ln -sfn "$ROOT/bin/makepack" "$HOME/.local/bin/makepack"
ln -sfn "$ROOT/bin/facepaint" "$HOME/.local/bin/facepaint"
ln -sfn "$ROOT/bin/storyboard" "$HOME/.local/bin/storyboard"
ln -sfn "$ROOT/bin/portal" "$HOME/.local/bin/portal"
ln -sfn "$ROOT/bin/charlora" "$HOME/.local/bin/charlora"
ln -sfn "$ROOT/bin/make2d" "$HOME/.local/bin/make2d"
ln -sfn "$ROOT/bin/makeimage" "$HOME/.local/bin/makeimage"
ln -sfn "$ROOT/bin/annotate" "$HOME/.local/bin/annotate"
say "commands: make3d, art3d, makevideo, storyboard, makesound, portal, charlora, make2d, makeimage, annotate -> ~/.local/bin"
case ":$PATH:" in *":$HOME/.local/bin:"*) ;; *) echo "  add ~/.local/bin to your PATH";; esac

# 4b. Web portal service (optional)
if [ "$PORTAL" = 1 ]; then
    U="$HOME/.config/systemd/user"; mkdir -p "$U"
    PORT="${PORTAL_PORT:-7870}"; HOST="${PORTAL_HOST:-127.0.0.1}"
    PCFG="${MAKE3D_PORTAL_CONFIG:-$HOME/.config/make3d/portal.json}"
    # Cap jobs below total RAM: 20G when Linux has ~30 GB (96 GB BIOS GPU carve-out),
    # total minus 32 GB with the unified 512 MB carve-out (GPU memory comes from RAM)
    TOTAL_GB=$(awk '/MemTotal/ {print int($2/1048576)}' /proc/meminfo)
    PORTAL_MEM=$(( TOTAL_GB > 64 ? TOTAL_GB - 32 : 20 ))
    cat > "$U/make3d-portal.service" <<UNIT
[Unit]
Description=make3d web portal
After=network-online.target

[Service]
ExecStart=$ROOT/bin/portal --host $HOST --port $PORT
Restart=on-failure
RestartSec=5
# Leave room for the desktop if a job runs away (video needs ~4 GB, Blender more on big meshes)
MemoryMax=${PORTAL_MEM}G
MemorySwapMax=0

[Install]
WantedBy=default.target
UNIT
    systemctl --user daemon-reload
    systemctl --user enable make3d-portal.service >/dev/null 2>&1
    say "portal: service make3d-portal on $HOST:$PORT"
    if grep -qs '"password"' "$PCFG"; then
        systemctl --user restart make3d-portal.service && echo "  running"
    else
        echo "  choose a password, then start it:"
        echo "    portal --set-password && systemctl --user start make3d-portal"
    fi
    loginctl show-user "$USER" -p Linger 2>/dev/null | grep -q yes \
        || echo "  to keep it running while you're logged out: sudo loginctl enable-linger $USER"
fi

# 5. Lemonade check
URL="${LEMONADE_URL:-http://127.0.0.1:13305/api/v1}"
say "Lemonade: checking $URL"
KEY="${LEMONADE_API_KEY:-$(cat "$HOME/.config/lemonade/api-key" 2>/dev/null || true)}"
[ -n "$KEY" ] || echo "  no API key: put it in ~/.config/lemonade/api-key (no trailing newline) or LEMONADE_API_KEY"
if models="$(curl -fsS -m 10 -H "Authorization: Bearer $KEY" "$URL/models" 2>/dev/null)"; then
    for m in Flux-2-Klein-4B TRELLIS-3D Qwen3.6-35B-A3B-MTP-GGUF; do
        if grep -q "\"$m\"" <<<"$models"; then echo "  ok      $m"; else echo "  MISSING $m  (lemonade pull $m)"; fi
    done
else
    echo "  can't reach Lemonade. Run it here, or point LEMONADE_URL at another machine (see docs/lemonade.md)"
fi
say "done. Try: make3d \"a knight in silver plate armour\""
