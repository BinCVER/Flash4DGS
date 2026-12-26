#!/usr/bin/env bash
# Download + extract + convert one N3DV scene into this repo's layout:
#   data/N3V/<scene>/{cam??.mp4, poses_bounds.npy, images/cam??_%04d.png,
#                     transforms_{train,test}.json}
# Usage: prep_n3v_scene.sh <scene>   (e.g. sear_steak)
set -euo pipefail
cd "$(dirname "$0")/../.."
scene="$1"
base="data/N3V"
url="https://github.com/facebookresearch/Neural_3D_Video/releases/download/v1.0/${scene}.zip"

if [ ! -d "$base/$scene" ]; then
    [ -f "$base/$scene.zip" ] || wget -q -O "$base/$scene.zip" "$url"
    unzip -q "$base/$scene.zip" -d "$base"
fi
cd "$base/$scene"

mkdir -p images
for v in cam*.mp4; do
    c="${v%.mp4}"
    # 300 frames at 30fps; skip cams already fully extracted
    if [ "$(ls images/${c}_*.png 2>/dev/null | wc -l)" -lt 300 ]; then
        ffmpeg -nostdin -loglevel error -y -i "$v" -vframes 300 \
            -start_number 0 "images/${c}_%04d.png"
    fi
done

# Verify every frame decodes; re-extract any truncated ones individually.
python - << 'EOF'
import glob, os, re, subprocess
from PIL import Image
bad = []
for p in sorted(glob.glob("images/cam*.png")):
    try:
        with Image.open(p) as im:
            im.load()
    except Exception:
        bad.append(p)
for p in bad:
    cam, idx = re.match(r"images/(cam\d+)_(\d+)\.png", p).groups()
    subprocess.run([
        "ffmpeg", "-nostdin", "-loglevel", "error", "-y",
        "-i", f"{cam}.mp4", "-vf", f"select=eq(n\\,{int(idx)})",
        "-vframes", "1", p], check=True)
    with Image.open(p) as im:
        im.load()
print(f"verified {len(glob.glob('images/cam*.png'))} frames, "
      f"re-extracted {len(bad)}")
EOF

cd ../../..
python scripts/data/n3v_to_transforms.py "$base/$scene"
echo "PREPARED $scene"
