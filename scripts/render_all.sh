#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

mkdir -p renders

echo "[1/5] Configuring and building Release targets..."
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j10

echo "[2/5] Running automated verification tests..."
./build/verify_tests

echo "[3/5] Rendering Normal Map sanity checks & comparison scenes (1280x720)..."
./build/raytracer --scene sanity_normal_off  --width 1280 --height 720 --spp 16  --output renders/sanity_normal_off.png
./build/raytracer --scene sanity_normal_flat --width 1280 --height 720 --spp 16  --output renders/sanity_normal_flat.png
./build/raytracer --scene sanity_normal_bump --width 1280 --height 720 --spp 16  --output renders/sanity_normal_bump.png

./build/raytracer --scene comp_normal_detail --width 1280 --height 720 --spp 64  --output renders/comp_normal_detail.png
./build/raytracer --scene comp_stochastic    --width 1280 --height 720 --spp 4   --output renders/comp_stochastic_4spp.png
./build/raytracer --scene comp_stochastic    --width 1280 --height 720 --spp 256 --output renders/comp_stochastic_256spp.png
./build/raytracer --scene comp_glossy        --width 1280 --height 720 --spp 128 --output renders/comp_glossy.png
./build/raytracer --scene comp_env           --width 1280 --height 720 --spp 96  --output renders/comp_env.png
./build/raytracer --scene comp_caustic       --width 1280 --height 720 --spp 96  --photons 600000 --output renders/comp_caustic.png
./build/raytracer --scene comp_media         --width 1280 --height 720 --spp 96  --output renders/comp_media.png
./build/raytracer --scene comp_perlin        --width 1280 --height 720 --spp 96  --output renders/comp_perlin.png

echo "[4/5] Creating side-by-side comparison sheets & crops..."
python3 - <<'PY'
from PIL import Image, ImageDraw
import os

def side_by_side(left_path, right_path, out_path, crop_box=None):
    im_l = Image.open(left_path).convert("RGB")
    im_r = Image.open(right_path).convert("RGB")
    if crop_box is not None:
        im_l = im_l.crop(crop_box).resize((640, 720), Image.Resampling.NEAREST)
        im_r = im_r.crop(crop_box).resize((640, 720), Image.Resampling.NEAREST)
    else:
        im_l = im_l.resize((640, 360), Image.Resampling.LANCZOS)
        im_r = im_r.resize((640, 360), Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", (im_l.width + im_r.width, im_l.height))
    canvas.paste(im_l, (0, 0))
    canvas.paste(im_r, (im_l.width, 0))
    canvas.save(out_path)

side_by_side(
    "renders/sanity_normal_off.png",
    "renders/sanity_normal_flat.png",
    "renders/comp_sanity_off_vs_flat.png"
)
side_by_side(
    "renders/comp_stochastic_4spp.png",
    "renders/comp_stochastic_256spp.png",
    "renders/comp_stochastic_4_vs_256.png"
)
side_by_side(
    "renders/comp_stochastic_4spp.png",
    "renders/comp_stochastic_256spp.png",
    "renders/comp_stochastic_crop_4_vs_256.png",
    crop_box=(440, 180, 840, 580)
)
print("Saved side-by-side comparison composites in renders/.")
PY

echo "[5/5] Rendering HERO scene 1920x1080 @ 256 SPP -> renders/hero_1920x1080.png + ./result.ppm..."
./build/raytracer --scene hero --width 1920 --height 1080 --spp 256 --photons 1000000 \
    --output renders/hero_1920x1080.png --ppm ./result.ppm

echo "All renders complete."
ls -lh renders/ result.ppm
