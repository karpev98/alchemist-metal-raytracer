#!/usr/bin/env python3
"""
Procedural & fetched asset generator for the C++ raytracer.

Generates / verifies all scene assets inside assets/:
  - assets/env/studio.hdr                  (CC0 2K Radiance .hdr with procedural RGBE fallback)
  - assets/textures/flat_normal.png        (512x512 exact (128, 128, 255))
  - assets/textures/single_bump_normal.png (512x512 exact OpenGL tangent-space raised dome)
  - assets/textures/slate_tiles_{albedo,normal}.png      (1024x1024 tileable carved slate)
  - assets/textures/runic_seal_{albedo,normal}.png       (1024x1024 alchemical compass medallion)
  - assets/textures/ornate_relief_{albedo,normal}.png    (1024x1024 embossed rosette relief)
  - assets/meshes/stanford_bunny.obj       (CC0 classic test model)
  - assets/meshes/alchemist_goblet.obj/.mtl
  - assets/meshes/alchemist_flask.obj/.mtl
  - assets/meshes/fluted_pedestal.obj/.mtl
  - assets/meshes/runic_medallion.obj/.mtl
  - assets/meshes/smoke_plume.obj          (watertight closed 2-manifold for MeshMedium)
"""

import argparse
import math
import os
import struct
import subprocess
import sys
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image


ROOT = Path(__file__).resolve().parent.parent
ASSETS_DIR = ROOT / "assets"
ENV_DIR = ASSETS_DIR / "env"
TEX_DIR = ASSETS_DIR / "textures"
MESH_DIR = ASSETS_DIR / "meshes"


def ensure_dirs():
    for d in (ENV_DIR, TEX_DIR, MESH_DIR):
        d.mkdir(parents=True, exist_ok=True)


def ro(arr: np.ndarray) -> np.ndarray:
    """Mark array read-only to prevent NumPy 1.26 temp-elision mutation on Python 3.14."""
    arr.setflags(write=False)
    return arr


# ---------------------------------------------------------------------------
# 1. Radiance .hdr Environment Map + RGBE Fallback
# ---------------------------------------------------------------------------

def float_rgb_to_rgbe(rgb: np.ndarray) -> np.ndarray:
    """Convert (H, W, 3) float32 linear RGB to Ward's RGBE uint8 (H, W, 4)."""
    max_c = np.max(rgb, axis=-1)
    rgbe = np.zeros((rgb.shape[0], rgb.shape[1], 4), dtype=np.uint8)
    nonzero = max_c > 1e-32
    mant, exp = np.frexp(max_c[nonzero])
    scale = (mant * 256.0) / max_c[nonzero]
    for c in range(3):
        rgbe[nonzero, c] = np.clip(np.floor(rgb[nonzero, c] * scale), 0, 255).astype(np.uint8)
    rgbe[nonzero, 3] = np.clip(exp + 128, 0, 255).astype(np.uint8)
    return rgbe


def generate_fallback_hdr(path: Path, width: int = 1024, height: int = 512):
    """Generate a high-dynamic-range warm studio Radiance .hdr file."""
    print(f"[env] Generating procedural fallback studio HDR ({width}x{height})...")
    u = (np.arange(width, dtype=np.float32) + 0.5) / width
    v = (np.arange(height, dtype=np.float32) + 0.5) / height
    uu, vv = np.meshgrid(u, v)

    phi = (uu - 0.5) * 2.0 * np.pi
    theta = vv * np.pi
    sin_t = ro(np.sin(theta))
    dx = ro(sin_t * np.cos(phi))
    dy = ro(np.cos(theta))
    dz = ro(sin_t * np.sin(phi))

    # Studio gradient: warm dark floor bounce, soft slate walls, cool upper dome
    sky_t = ro(np.clip(dy * 0.5 + 0.5, 0.0, 1.0))
    base_col = (
        (1.0 - sky_t)[..., None] * np.array([0.08, 0.06, 0.05], dtype=np.float32)
        + sky_t[..., None] * np.array([0.22, 0.28, 0.38], dtype=np.float32)
    )

    def softbox(dir_x, dir_y, dir_z, cos_half, color, power):
        l = math.sqrt(dir_x * dir_x + dir_y * dir_y + dir_z * dir_z)
        nx, ny, nz = dir_x / l, dir_y / l, dir_z / l
        dot = np.clip(dx * nx + dy * ny + dz * nz, 0.0, 1.0)
        mask = np.clip((dot - cos_half) / max(1e-4, 1.0 - cos_half), 0.0, 1.0)
        glow = (mask ** 2) * power + (np.maximum(dot, 0.0) ** 10) * (power * 0.12)
        return glow[..., None] * np.array(color, dtype=np.float32)

    img = base_col
    # Warm key softbox
    img = img + softbox(0.75, 0.55, 0.35, 0.92, [1.0, 0.82, 0.58], 12.0)
    # Cool rim / window fill
    img = img + softbox(-0.80, 0.42, -0.42, 0.89, [0.58, 0.78, 1.0], 7.5)
    # Overhead warm strip
    img = img + softbox(0.05, 0.98, -0.18, 0.90, [1.0, 0.95, 0.86], 5.0)
    # Subtle warm candle accent
    img = img + softbox(-0.35, 0.18, 0.92, 0.96, [1.0, 0.55, 0.22], 6.0)

    rgbe = float_rgb_to_rgbe(img)
    header = (
        "#?RADIANCE\n"
        "# Procedural Alchemist Studio Environment\n"
        "FORMAT=32-bit_rle_rgbe\n\n"
        f"-Y {height} +X {width}\n"
    ).encode("ascii")
    with open(path, "wb") as f:
        f.write(header)
        f.write(rgbe.tobytes())


def download_file(url: str, dest: Path, timeout: int = 30) -> bool:
    tmp = dest.with_suffix(dest.suffix + ".tmp")
    try:
        subprocess.run(
            ["curl", "-fsSL", "--connect-timeout", "10", "--max-time", str(timeout), url, "-o", str(tmp)],
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        if tmp.exists() and tmp.stat().st_size > 0:
            tmp.replace(dest)
            return True
    except Exception:
        pass
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = resp.read()
        if data:
            dest.write_bytes(data)
            return True
    except Exception:
        pass
    if tmp.exists():
        tmp.unlink()
    return False


def prepare_env_hdr(force: bool = False):
    dest = ENV_DIR / "studio.hdr"
    if not force and dest.exists() and dest.stat().st_size > 500_000:
        head = dest.read_bytes()[:32]
        if head.startswith(b"#?RADIANCE") or head.startswith(b"#?RGBE"):
            print(f"[env] Existing {dest.name} valid ({dest.stat().st_size:,} bytes)")
            return

    urls = [
        "https://dl.polyhaven.org/file/ph-assets/HDRIs/hdr/2k/brown_photostudio_02_2k.hdr",
        "https://dl.polyhaven.org/file/ph-assets/HDRIs/hdr/2k/studio_small_09_2k.hdr",
        "https://dl.polyhaven.org/file/ph-assets/HDRIs/hdr/2k/royal_esplanade_2k.hdr",
    ]
    for url in urls:
        print(f"[env] Downloading {url} ...")
        if download_file(url, dest, timeout=60):
            size = dest.stat().st_size
            head = dest.read_bytes()[:32]
            if size > 500_000 and (head.startswith(b"#?RADIANCE") or head.startswith(b"#?RGBE")):
                print(f"[env] Verified {dest.name} ({size:,} bytes, header={head.splitlines()[0]!r})")
                return
            print(f"[env] Downloaded file failed verification (size={size}), trying next...")

    generate_fallback_hdr(dest)
    print(f"[env] Generated fallback {dest.name} ({dest.stat().st_size:,} bytes)")


# ---------------------------------------------------------------------------
# 2. Normal Map Helpers & Sanity Check Textures
# ---------------------------------------------------------------------------

def encode_normal_map_uint8(nx: np.ndarray, ny: np.ndarray, nz: np.ndarray) -> np.ndarray:
    """Encode unit tangent-space normals (OpenGL +X right, +Y up, +Z out) to RGB uint8."""
    nx64 = ro(np.array(nx, dtype=np.float64, copy=True))
    ny64 = ro(np.array(ny, dtype=np.float64, copy=True))
    nz64 = ro(np.array(nz, dtype=np.float64, copy=True))
    nx2 = nx64 * nx64
    ny2 = ny64 * ny64
    nz2 = nz64 * nz64
    sq_sum = nx2 + ny2 + nz2
    length = ro(np.maximum(np.sqrt(sq_sum), 1e-12))
    ux = nx64 / length
    uy = ny64 / length
    uz = nz64 / length
    rgb = ro(np.stack([ux, uy, uz], axis=-1))
    # Use named intermediates to avoid NumPy 1.26 temp-elision issues on Python 3.14
    half = rgb * 0.5
    shifted = half + 0.5
    scaled = shifted * 255.0
    clipped = np.clip(scaled, 0.0, 255.0)
    rounded = np.floor(clipped + 0.5)
    encoded = rounded.astype(np.uint8)
    return encoded


def heightfield_to_normal_png(height: np.ndarray, strength: float, path: Path, wrap: bool = False):
    """
    Convert heightfield H[py, px] (py=0 top, px=0 left) to OpenGL tangent-space normal PNG.
    Wait: Texture.h flips v via fy = (1 - v) * (h - 1), so +v is UP (-py).
    Therefore for a raised bump:
      - right side (px > cx) has dH/dpx < 0 -> nx = -dH/dpx * strength > 0 (+R)
      - top side   (py < cy) has dH/dpy > 0 -> ny = +dH/dpy * strength > 0 (+G)
    """
    h_ro = ro(np.array(height, dtype=np.float64, copy=True))
    if wrap:
        gx = (np.roll(h_ro, -1, axis=1) - np.roll(h_ro, 1, axis=1)) * 0.5
        gy = (np.roll(h_ro, -1, axis=0) - np.roll(h_ro, 1, axis=0)) * 0.5
    else:
        gy, gx = np.gradient(h_ro)

    nx = -gx * strength
    ny = +gy * strength
    nz = np.ones_like(height, dtype=np.float64)
    rgb = encode_normal_map_uint8(nx, ny, nz)
    Image.fromarray(rgb).save(path)


def generate_sanity_normal_maps():
    # Check 1: flat_normal.png (512x512 exact (128, 128, 255))
    flat = np.zeros((512, 512, 3), dtype=np.uint8)
    flat[:, :, 0] = 128
    flat[:, :, 1] = 128
    flat[:, :, 2] = 255
    flat_path = TEX_DIR / "flat_normal.png"
    Image.fromarray(flat).save(flat_path)

    # Check 2: single_bump_normal.png (512x512 raised spherical cap radius 0.32 at (0.5, 0.5))
    W, H = 512, 512
    R = 0.32
    px = np.arange(W, dtype=np.float64)
    py = np.arange(H, dtype=np.float64)
    pxx, pyy = np.meshgrid(px, py)
    u = ro((pxx + 0.5) / W)
    v = ro(1.0 - (pyy + 0.5) / H)
    du = ro((u - 0.5) / R)
    dv = ro((v - 0.5) / R)
    r2 = ro(du * du + dv * dv)

    nx = np.zeros((H, W), dtype=np.float64)
    ny = np.zeros((H, W), dtype=np.float64)
    nz = np.ones((H, W), dtype=np.float64)

    mask = ro(r2 < 1.0)
    r = ro(np.sqrt(np.maximum(r2[mask], 0.0)))
    # Smooth C1 raised dome angle theta(r) = 0.85 * sin(pi * r), zero at center and rim
    theta = ro(0.85 * np.sin(np.pi * r))
    sin_t = ro(np.sin(theta))
    cos_t = ro(np.cos(theta))
    # sin_t / r limit at r -> 0 is 0.85 * pi
    radial_scale = ro(np.where(r > 1e-8, sin_t / np.maximum(r, 1e-8), 0.85 * np.pi))
    nx[mask] = du[mask] * radial_scale
    ny[mask] = dv[mask] * radial_scale
    nz[mask] = cos_t

    bump_rgb = encode_normal_map_uint8(nx, ny, nz)
    bump_path = TEX_DIR / "single_bump_normal.png"
    Image.fromarray(bump_rgb).save(bump_path)

    # Assert exact tangent-space orientation
    assert tuple(bump_rgb[0, 0]) == (128, 128, 255), "Corner must be flat (128,128,255)"
    # Right of center (u > 0.5, v = 0.5): R > 128
    assert bump_rgb[H // 2, int(W * 0.65), 0] > 180, f"Right side R={bump_rgb[H // 2, int(W * 0.65), 0]}"
    # Left of center (u < 0.5, v = 0.5): R < 128
    assert bump_rgb[H // 2, int(W * 0.35), 0] < 80, f"Left side R={bump_rgb[H // 2, int(W * 0.35), 0]}"
    # Top of center (py < H/2, v > 0.5): G > 128
    assert bump_rgb[int(H * 0.35), W // 2, 1] > 180, f"Top side G={bump_rgb[int(H * 0.35), W // 2, 1]}"
    # Bottom of center (py > H/2, v < 0.5): G < 128
    assert bump_rgb[int(H * 0.65), W // 2, 1] < 80, f"Bottom side G={bump_rgb[int(H * 0.65), W // 2, 1]}"
    print(f"[tex] Generated {flat_path.name} & {bump_path.name} (sanity checks passed)")


# ---------------------------------------------------------------------------
# 3. Rich 1024x1024 Procedural Scene Textures
# ---------------------------------------------------------------------------

def periodic_value_noise(size: int, freq: int, seed: int) -> np.ndarray:
    """Fast tileable bilinear value noise at grid resolution `freq` upsampled to `size x size`."""
    rng = np.random.default_rng(seed)
    grid = rng.random((freq, freq), dtype=np.float32)
    coords = np.linspace(0.0, freq, size, endpoint=False, dtype=np.float32)
    x0 = np.floor(coords).astype(np.int32) % freq
    x1 = (x0 + 1) % freq
    fx = coords - np.floor(coords)
    fx = fx * fx * (3.0 - 2.0 * fx)

    gx0 = x0[None, :]
    gx1 = x1[None, :]
    gy0 = x0[:, None]
    gy1 = x1[:, None]
    tx = ro(fx[None, :])
    ty = ro(fx[:, None])

    c00 = ro(grid[gy0, gx0])
    c10 = ro(grid[gy0, gx1])
    c01 = ro(grid[gy1, gx0])
    c11 = ro(grid[gy1, gx1])
    c0 = ro(c00 * (1.0 - tx) + c10 * tx)
    c1 = ro(c01 * (1.0 - tx) + c11 * tx)
    return c0 * (1.0 - ty) + c1 * ty


def periodic_fbm(size: int, base_freq: int = 8, octaves: int = 5, seed: int = 100) -> np.ndarray:
    acc = np.zeros((size, size), dtype=np.float32)
    amp = 0.5
    norm = 0.0
    freq = base_freq
    for i in range(octaves):
        acc += amp * periodic_value_noise(size, min(freq, size // 2), seed + i * 31)
        norm += amp
        amp *= 0.5
        freq *= 2
    return acc / norm


def generate_slate_tiles():
    N = 1024
    # UV grid in [0, 1)
    xs = (np.arange(N, dtype=np.float32) + 0.5) / N
    ys = (np.arange(N, dtype=np.float32) + 0.5) / N
    u, v = np.meshgrid(xs, ys)
    u = ro(u)
    v = ro(v)

    rows, cols = 4, 4
    row_idx = np.floor(v * rows).astype(np.int32)
    # Stagger alternate rows by half a tile
    u_shifted = ro((u * cols + 0.5 * (row_idx % 2)) % cols)
    col_idx = np.floor(u_shifted).astype(np.int32) % cols

    fu = ro(u_shifted - np.floor(u_shifted))
    fv = ro((v * rows) - np.floor(v * rows))

    # Distance to nearest edge in tile units (aspect-corrected roughly 1:1)
    edge_u = ro(np.minimum(fu, 1.0 - fu))
    edge_v = ro(np.minimum(fv, 1.0 - fv))
    edge_dist = ro(np.minimum(edge_u, edge_v))

    # Grout & chamfer profile
    mortar_half = 0.020
    bevel_width = 0.050
    bevel_t = ro(np.clip((edge_dist - mortar_half) / bevel_width, 0.0, 1.0))
    # Smooth S-curve bevel
    bevel = ro(bevel_t * bevel_t * (3.0 - 2.0 * bevel_t))
    is_tile = ro((edge_dist > mortar_half).astype(np.float32))

    # Per-tile deterministic slight height & tilt variation
    rng = np.random.default_rng(42)
    tile_h = rng.uniform(0.84, 1.0, size=(rows, cols)).astype(np.float32)
    tile_tilt_u = rng.uniform(-0.07, 0.07, size=(rows, cols)).astype(np.float32)
    tile_tilt_v = rng.uniform(-0.07, 0.07, size=(rows, cols)).astype(np.float32)
    tile_tint = rng.uniform(-0.04, 0.04, size=(rows, cols, 3)).astype(np.float32)

    base_h = ro(
        tile_h[row_idx, col_idx]
        + tile_tilt_u[row_idx, col_idx] * (fu - 0.5)
        + tile_tilt_v[row_idx, col_idx] * (fv - 0.5)
    )

    # Chisel stratification & fine mineral slate grain (tileable)
    fbm_low = ro(periodic_fbm(N, base_freq=8, octaves=4, seed=7))
    fbm_fine = ro(periodic_fbm(N, base_freq=32, octaves=4, seed=99))
    # Subtle slate cleavage ridges
    cleavage = ro(np.sin(u * 6.0 * np.pi + v * 2.0 * np.pi + fbm_low * 9.0) * 0.5 + 0.5)
    micro_relief = ro((fbm_low * 0.45 + fbm_fine * 0.40 + cleavage * 0.15) * 0.18)

    mortar_noise = ro(fbm_fine * 0.04)
    height = ro(np.where(
        is_tile > 0.5,
        0.15 + bevel * (base_h * 0.72 + micro_relief),
        0.04 + mortar_noise,
    ).astype(np.float32))

    heightfield_to_normal_png(height, strength=34.0, path=TEX_DIR / "slate_tiles_normal.png", wrap=True)

    # Albedo (sRGB): deep rich dark slate blue-grey with subtle warm mineral veins & dark mortar
    slate_dark = np.array([0.13, 0.15, 0.18], dtype=np.float32)
    slate_mid = np.array([0.23, 0.26, 0.30], dtype=np.float32)
    slate_vein = np.array([0.33, 0.33, 0.32], dtype=np.float32)
    mortar_col = np.array([0.08, 0.08, 0.09], dtype=np.float32)

    stone_mix = ro(np.clip(fbm_low * 0.8 + fbm_fine * 0.4 - 0.1, 0.0, 1.0)[..., None])
    vein_mask = ro(np.clip((cleavage - 0.72) / 0.28, 0.0, 1.0) ** 2.0)
    tile_rgb = ro(slate_dark * (1.0 - stone_mix) + slate_mid * stone_mix)
    tile_rgb = ro(tile_rgb * (1.0 - 0.35 * vein_mask[..., None]) + slate_vein * (0.35 * vein_mask[..., None]))
    tile_rgb = ro(tile_rgb + tile_tint[row_idx, col_idx])
    # Darken slightly in bevel recesses (ambient occlusion in joints)
    ao = ro(0.65 + 0.35 * bevel[..., None])
    tile_rgb = ro(tile_rgb * ao)

    albedo = np.where(is_tile[..., None] > 0.5, tile_rgb, mortar_col * (0.85 + 0.3 * fbm_fine[..., None]))
    albedo_u8 = np.clip(np.round(albedo * 255.0), 0, 255).astype(np.uint8)
    Image.fromarray(albedo_u8).save(TEX_DIR / "slate_tiles_albedo.png")
    print("[tex] Generated slate_tiles_albedo.png & slate_tiles_normal.png (1024x1024)")


def sd_segment(px, py, ax, ay, bx, by):
    """Vectorized 2D distance from points (px, py) to segment (ax, ay)-(bx, by)."""
    abx = bx - ax
    aby = by - ay
    apx = ro(px - ax)
    apy = ro(py - ay)
    denom = abx * abx + aby * aby + 1e-12
    t = ro(np.clip((apx * abx + apy * aby) / denom, 0.0, 1.0))
    dx = ro(apx - t * abx)
    dy = ro(apy - t * aby)
    return np.sqrt(dx * dx + dy * dy)


def smooth_groove(dist, width, depth=1.0):
    t = ro(np.clip(1.0 - dist / width, 0.0, 1.0))
    return depth * (t * t * (3.0 - 2.0 * t))


def generate_runic_seal():
    N = 1024
    # Center-normalized coords in [-1, 1], +X right, +Y UP (matching OpenGL v)
    xs = (np.arange(N, dtype=np.float32) + 0.5) / N * 2.0 - 1.0
    ys = 1.0 - (np.arange(N, dtype=np.float32) + 0.5) / N * 2.0
    x, y = np.meshgrid(xs, ys)
    x = ro(x)
    y = ro(y)
    r = ro(np.sqrt(x * x + y * y))
    ang = ro(np.arctan2(y, x))

    # Base medallion relief height
    H = np.full((N, N), 0.72, dtype=np.float32)

    # Raised beveled concentric rings
    def add_ring(r_mid, half_w, height_delta):
        d = np.abs(r - r_mid)
        t = ro(np.clip(1.0 - d / half_w, 0.0, 1.0))
        return height_delta * (t * t * (3.0 - 2.0 * t))

    H += add_ring(0.90, 0.055, +0.26)   # outer rim
    H += add_ring(0.81, 0.018, -0.22)   # outer channel
    H += add_ring(0.60, 0.028, +0.20)   # inner rune border
    H += add_ring(0.54, 0.014, -0.18)   # inner channel
    H += add_ring(0.16, 0.025, +0.16)   # boss ring

    # Central raised dome boss
    boss_t = np.clip(1.0 - (r / 0.13) ** 2, 0.0, 1.0)
    H += 0.22 * np.sqrt(boss_t)

    # 72 radial dial ticks between r=0.82 and r=0.87
    tick_mask = (r > 0.82) & (r < 0.87)
    tick_phase = np.abs(((ang + np.pi) / (2.0 * np.pi) * 72.0) % 1.0 - 0.5)
    tick_groove = np.where(tick_mask, np.clip(1.0 - tick_phase / 0.18, 0.0, 1.0), 0.0)
    H -= 0.14 * tick_groove

    # 12 crisp angular Elder-Futhark-style alchemical runes in annulus r in [0.63, 0.78]
    rune_grooves = np.zeros((N, N), dtype=np.float32)
    rune_patterns = [
        [(0, -1, 0, 1), (0, 1, 0.6, 0.3), (0, 0, 0.6, -0.4)],            # Fehu/Raido style
        [(0, -1, 0, 1), (-0.5, 0.4, 0, 1), (0.5, 0.4, 0, 1)],            # Algiz
        [(-0.5, -1, -0.5, 1), (0.5, -1, 0.5, 1), (-0.5, 0.3, 0.5, -0.3)], # Hagalaz
        [(0, -1, 0, 1), (-0.5, 0.5, 0.5, 1), (-0.5, -0.2, 0.5, 0.3)],    # Tiwaz-ish
        [(-0.5, -1, 0.5, 1), (0.5, -1, -0.5, 1)],                        # Gebo
        [(0, -1, 0, 1), (0, 0.9, 0.55, 0.4), (0.55, 0.4, 0, -0.1)],      # Thurisaz
        [(-0.5, -1, -0.5, 1), (-0.5, 1, 0.4, 0.2), (0.4, 0.2, -0.5, -0.4), (0.0, -0.1, 0.55, -1)], # Raido
        [(-0.5, -1, 0.5, 0.2), (0.5, 0.2, -0.5, 1)],                     # Sowilo
        [(0, -1, 0, 1), (-0.55, 0.4, 0.55, -0.4)],                       # Nauthiz
        [(-0.5, -1, 0, 1), (0, 1, 0.5, -1), (-0.35, -0.2, 0.35, -0.2)],  # Triangle A
        [(-0.5, 1, 0, -1), (0, -1, 0.5, 1), (-0.35, 0.2, 0.35, 0.2)],    # Triangle V
        [(0, -1, 0, 1), (-0.45, 0.5, 0.45, 0.5), (-0.45, -0.5, 0.45, -0.5)], # Cross-bar
    ]
    for i, segs in enumerate(rune_patterns):
        theta_c = (2.0 * np.pi * i) / len(rune_patterns)
        # Local coordinates centered at r_mid=0.705, rotated so rune stands radially
        cos_t = math.cos(theta_c - math.pi / 2)
        sin_t = math.sin(theta_c - math.pi / 2)
        lx = ro(x * cos_t + y * sin_t)
        ly = ro(-x * sin_t + y * cos_t - 0.705)
        # Only compute near rune
        for (ax, ay, bx, by) in segs:
            d = sd_segment(lx, ly, ax * 0.055, ay * 0.068, bx * 0.055, by * 0.068)
            rune_grooves = np.maximum(rune_grooves, smooth_groove(d, 0.012, 1.0))

    H -= 0.24 * rune_grooves

    # Hexagram / Star of Alchemy inside r < 0.52
    star_relief = np.zeros((N, N), dtype=np.float32)
    for rot_off in (0.0, math.pi / 3.0):
        pts = [(0.50 * math.cos(rot_off + k * 2.0 * math.pi / 3.0),
                0.50 * math.sin(rot_off + k * 2.0 * math.pi / 3.0)) for k in range(3)]
        for k in range(3):
            ax, ay = pts[k]
            bx, by = pts[(k + 1) % 3]
            d = sd_segment(x, y, ax, ay, bx, by)
            star_relief = np.maximum(star_relief, smooth_groove(d, 0.018, 1.0))

    # 8-pointed compass rays
    for k in range(8):
        a = k * math.pi / 4.0
        r_len = 0.52 if (k % 2 == 0) else 0.38
        d = sd_segment(x, y, 0.14 * math.cos(a), 0.14 * math.sin(a), r_len * math.cos(a), r_len * math.sin(a))
        star_relief = np.maximum(star_relief, smooth_groove(d, 0.016, 1.0))

    H += 0.18 * star_relief

    # Subtle brushed radial metal grain
    noise = ro(periodic_fbm(N, base_freq=16, octaves=4, seed=21))
    radial_brush = np.sin(r * 260.0 + noise * 4.0) * 0.008
    H += radial_brush + (noise - 0.5) * 0.02
    H = ro(H)

    heightfield_to_normal_png(H, strength=32.0, path=TEX_DIR / "runic_seal_normal.png", wrap=False)

    # Albedo (sRGB): antique warm gold-bronze vs dark patinated recessed channels
    bronze_bright = np.array([0.82, 0.64, 0.31], dtype=np.float32)
    bronze_mid = np.array([0.62, 0.46, 0.21], dtype=np.float32)
    patina_dark = np.array([0.16, 0.13, 0.09], dtype=np.float32)

    groove_factor = ro(np.clip((0.72 - H) / 0.25, 0.0, 1.0))
    raised_factor = ro(np.clip((H - 0.72) / 0.28, 0.0, 1.0))
    metal = ro(bronze_mid * (1.0 - raised_factor[..., None]) + bronze_bright * raised_factor[..., None])
    metal = ro(metal * (0.90 + 0.18 * noise[..., None]))
    albedo = metal * (1.0 - groove_factor[..., None]) + patina_dark * groove_factor[..., None]

    albedo_u8 = np.clip(np.round(albedo * 255.0), 0, 255).astype(np.uint8)
    Image.fromarray(albedo_u8).save(TEX_DIR / "runic_seal_albedo.png")
    print("[tex] Generated runic_seal_albedo.png & runic_seal_normal.png (1024x1024)")


def generate_ornate_relief():
    N = 1024
    xs = (np.arange(N, dtype=np.float32) + 0.5) / N * 2.0 - 1.0
    ys = 1.0 - (np.arange(N, dtype=np.float32) + 0.5) / N * 2.0
    x, y = np.meshgrid(xs, ys)
    x = ro(x)
    y = ro(y)
    r = ro(np.sqrt(x * x + y * y))
    ang = ro(np.arctan2(y, x))

    H = np.full((N, N), 0.35, dtype=np.float32)

    # Molded square border frame
    box_dist = ro(np.maximum(np.abs(x), np.abs(y)))
    frame_outer = np.clip(1.0 - np.abs(box_dist - 0.88) / 0.055, 0.0, 1.0)
    frame_inner = np.clip(1.0 - np.abs(box_dist - 0.78) / 0.030, 0.0, 1.0)
    H += 0.32 * (frame_outer ** 1.5) + 0.20 * (frame_inner ** 1.5)

    # Corner diamond studs
    for sx in (-0.82, 0.82):
        for sy in (-0.82, 0.82):
            cd = np.abs(x - sx) + np.abs(y - sy)
            H += 0.28 * np.clip(1.0 - cd / 0.11, 0.0, 1.0)

    # Outer beaded ring (24 embossed spheres around r=0.68)
    bead_ang = ((ang + np.pi) / (2.0 * np.pi) * 24.0) % 1.0 - 0.5
    bead_dx = r - 0.68
    bead_dy = (bead_ang * (2.0 * np.pi * 0.68 / 24.0))
    bead_r2 = (bead_dx ** 2 + bead_dy ** 2) / (0.042 ** 2)
    H += 0.30 * np.sqrt(np.clip(1.0 - bead_r2, 0.0, 1.0))

    # Guilloche wave ring at r=0.58
    wave_r = 0.57 + 0.035 * np.sin(16.0 * ang)
    H += 0.24 * np.clip(1.0 - np.abs(r - wave_r) / 0.025, 0.0, 1.0)

    # 12-petal layered lotus rosette (outer + inner rotated petals)
    petal_outer = np.clip(np.cos(6.0 * ang), -1.0, 1.0)
    petal_env1 = np.clip(1.0 - np.abs(r - 0.36) / 0.16, 0.0, 1.0)
    H += 0.35 * petal_env1 * (0.5 + 0.5 * petal_outer)

    petal_inner = np.clip(np.cos(6.0 * ang + np.pi / 6.0), -1.0, 1.0)
    petal_env2 = np.clip(1.0 - np.abs(r - 0.23) / 0.12, 0.0, 1.0)
    H += 0.32 * petal_env2 * (0.5 + 0.5 * petal_inner)

    # Central faceted dome
    dome = np.clip(1.0 - (r / 0.13) ** 2, 0.0, 1.0)
    H += 0.38 * np.sqrt(dome)

    # Hammered micro-surface texture
    noise = ro(periodic_fbm(N, base_freq=24, octaves=4, seed=55))
    H += (noise - 0.5) * 0.04
    H = ro(H)

    heightfield_to_normal_png(H, strength=38.0, path=TEX_DIR / "ornate_relief_normal.png", wrap=False)

    # Albedo (sRGB): sculpted antique brass / travertine contrast
    recess_col = np.array([0.24, 0.19, 0.15], dtype=np.float32)
    mid_col = np.array([0.56, 0.45, 0.34], dtype=np.float32)
    high_col = np.array([0.82, 0.70, 0.52], dtype=np.float32)

    t = ro(np.clip((H - 0.30) / 0.65, 0.0, 1.0)[..., None])
    albedo = ro(np.where(
        t < 0.5,
        recess_col * (1.0 - 2.0 * t) + mid_col * (2.0 * t),
        mid_col * (2.0 - 2.0 * t) + high_col * (2.0 * t - 1.0),
    ))
    albedo = albedo * (0.90 + 0.18 * noise[..., None])
    albedo_u8 = np.clip(np.round(albedo * 255.0), 0, 255).astype(np.uint8)
    Image.fromarray(albedo_u8).save(TEX_DIR / "ornate_relief_albedo.png")
    print("[tex] Generated ornate_relief_albedo.png & ornate_relief_normal.png (1024x1024)")


# ---------------------------------------------------------------------------
# 4. Mesh Verification & OBJ/MTL Writer
# ---------------------------------------------------------------------------

def verify_and_compute_normals(verts: np.ndarray, tris: np.ndarray, name: str):
    """
    Verify closed 2-manifold topology, zero degenerate faces, outward orientation (signed volume > 0),
    and compute smooth area-weighted vertex normals.
    """
    verts = np.asarray(verts, dtype=np.float64)
    tris = np.asarray(tris, dtype=np.int32)

    v0 = verts[tris[:, 0]]
    v1 = verts[tris[:, 1]]
    v2 = verts[tris[:, 2]]
    cross = np.cross(v1 - v0, v2 - v0)
    areas = 0.5 * np.linalg.norm(cross, axis=1)
    min_area = float(np.min(areas))
    if min_area <= 1e-12:
        raise ValueError(f"{name}: degenerate triangle detected (min_area={min_area})")

    # Signed volume = (1/6) * sum(v0 . (v1 x v2))
    signed_vol = float(np.sum(np.einsum("ij,ij->i", v0, np.cross(v1, v2))) / 6.0)
    if signed_vol <= 0.0:
        raise ValueError(f"{name}: inward-facing winding (signed_vol={signed_vol:.6f} <= 0)")

    # Edge manifold check: every directed edge (a, b) appears once, and (b, a) appears once
    directed_edges = {}
    for fi, (a, b, c) in enumerate(tris):
        for e in ((int(a), int(b)), (int(b), int(c)), (int(c), int(a))):
            if e in directed_edges:
                raise ValueError(f"{name}: duplicate directed edge {e} (non-manifold or flipped face {fi})")
            directed_edges[e] = fi

    boundary_edges = sum(1 for (a, b) in directed_edges if (b, a) not in directed_edges)
    if boundary_edges != 0:
        raise ValueError(f"{name}: {boundary_edges} boundary edges found (not watertight)")

    V = len(verts)
    E = len(directed_edges) // 2
    F = len(tris)
    euler = V - E + F

    # Smooth area-weighted vertex normals (cross magnitude = 2 * area)
    v_norms = np.zeros_like(verts)
    np.add.at(v_norms, tris[:, 0], cross)
    np.add.at(v_norms, tris[:, 1], cross)
    np.add.at(v_norms, tris[:, 2], cross)
    norms_len = np.linalg.norm(v_norms, axis=1, keepdims=True)
    v_norms = v_norms / np.maximum(norms_len, 1e-12)

    print(
        f"[mesh] {name}: V={V}, E={E}, F={F}, chi={euler}, "
        f"signed_vol={signed_vol:.5f}, boundary_edges=0 (WATERTIGHT MANIFOLD OK)"
    )
    return v_norms.astype(np.float32)


def write_obj_and_mtl(
    obj_path: Path,
    verts: np.ndarray,
    tris: np.ndarray,
    uvs: np.ndarray,
    uv_tris: np.ndarray,
    v_norms: np.ndarray,
    mtl_name: str = None,
    mat_name: str = None,
    mtl_text: str = None,
):
    lines = [f"# Procedural watertight mesh: {obj_path.name}\n"]
    if mtl_name and mat_name and mtl_text:
        mtl_path = obj_path.with_suffix(".mtl")
        mtl_path.write_text(mtl_text, encoding="utf-8")
        lines.append(f"mtllib {mtl_path.name}\n")
        lines.append(f"usemtl {mat_name}\n")

    for x, y, z in verts:
        lines.append(f"v {x:.6f} {y:.6f} {z:.6f}\n")
    for u, v in uvs:
        lines.append(f"vt {u:.6f} {v:.6f}\n")
    for nx, ny, nz in v_norms:
        lines.append(f"vn {nx:.6f} {ny:.6f} {nz:.6f}\n")

    for (a, b, c), (ua, ub, uc) in zip(tris, uv_tris):
        lines.append(
            f"f {a+1}/{ua+1}/{a+1} {b+1}/{ub+1}/{b+1} {c+1}/{uc+1}/{c+1}\n"
        )

    obj_path.write_text("".join(lines), encoding="utf-8")


# ---------------------------------------------------------------------------
# 5. Lathe & Parametric Watertight Mesh Builders
# ---------------------------------------------------------------------------

def build_lathe_mesh(profile_rz, n_phi: int, y_bottom_cap: float, y_top_cap: float, radius_mod_fn=None):
    """
    Build a closed watertight genus-0 lathe mesh from an open profile [(r_1, y_1), ..., (r_k, y_k)]
    where ALL r_i > 0, capped at bottom (0, y_bottom_cap) and top (0, y_top_cap).

    Winding convention check:
      Suppose profile goes UP from bottom pole (0, y_bottom_cap) -> outer base -> outer rim ->
      or inner bowl down to top/inner pole (0, y_top_cap).
      If profile traverses outer surface UPWARD (increasing arc parameter i) and inner surface DOWNWARD:
      For phi increasing counter-clockwise around +Y (looking from +Y: x = r cos phi, z = -r sin phi):
      Wait: if x = r cos phi, z = r sin phi (CW from +Y):
        Going from ring i (bottom) -> ring i+1 (top), and phi j -> j+1:
        Tangent along phi: d/dphi = (-r sin phi, 0, r cos phi)
        Tangent along profile i->i+1: (0, +1, 0)
        Cross(d_phi, d_profile) = (-r sin, 0, r cos) x (0, 1, 0) = (-r cos, 0, -r sin) (INWARD!)
        Cross(d_profile, d_phi) = (0, 1, 0) x (-r sin, 0, r cos) = (+r cos, 0, +r sin) (OUTWARD!)
      Therefore with x = r cos phi, z = r sin phi, triangle (v[i, j], v[i+1, j], v[i+1, j+1])
      has normal = (v[i+1,j] - v[i,j]) x (v[i+1,j+1] - v[i,j]) = d_profile x d_phi = OUTWARD!
    """
    k = len(profile_rz)
    verts = []
    # 0: bottom pole, 1: top/inner pole
    verts.append([0.0, float(y_bottom_cap), 0.0])
    verts.append([0.0, float(y_top_cap), 0.0])

    ring_start = 2
    phis = np.linspace(0.0, 2.0 * np.pi, n_phi, endpoint=False)
    for i, (r, y) in enumerate(profile_rz):
        for j, phi in enumerate(phis):
            r_eff = radius_mod_fn(r, y, phi, i) if radius_mod_fn else r
            verts.append([r_eff * math.cos(phi), float(y), r_eff * math.sin(phi)])

    # Arc-length parameterization for V in [0, 1]
    pts_2d = [(0.0, y_bottom_cap)] + list(profile_rz) + [(0.0, y_top_cap)]
    arc = [0.0]
    for i in range(1, len(pts_2d)):
        dr = pts_2d[i][0] - pts_2d[i - 1][0]
        dy = pts_2d[i][1] - pts_2d[i - 1][1]
        arc.append(arc[-1] + math.hypot(dr, dy))
    total_arc = arc[-1]
    v_coords = [a / total_arc for a in arc]

    # UVs: (k + 2) rows x (n_phi + 1) cols to allow clean u=0..1 seam
    uvs = []
    for i in range(k + 2):
        vc = v_coords[i]
        for j in range(n_phi + 1):
            uc = j / float(n_phi)
            uvs.append([uc, vc])

    def uv_idx(row, col):
        return row * (n_phi + 1) + col

    tris = []
    uv_tris = []

    # Bottom cap fan (pole 0 -> ring 0): outward normal points -Y for outer bottom
    # (1, 0, 0) x (cos d, 0, sin d) = (0, -sin d, 0) = -Y, edge (j -> jn) matches quad's (jn -> j).
    for j in range(n_phi):
        jn = (j + 1) % n_phi
        a = 0
        b = ring_start + j
        c = ring_start + jn
        tris.append([a, b, c])
        uv_tris.append([uv_idx(0, j), uv_idx(1, j), uv_idx(1, j + 1)])

    # Quads between ring i and ring i+1
    for i in range(k - 1):
        r0 = ring_start + i * n_phi
        r1 = ring_start + (i + 1) * n_phi
        for j in range(n_phi):
            jn = (j + 1) % n_phi
            v00 = r0 + j
            v01 = r0 + jn
            v10 = r1 + j
            v11 = r1 + jn
            u00 = uv_idx(i + 1, j)
            u01 = uv_idx(i + 1, j + 1)
            u10 = uv_idx(i + 2, j)
            u11 = uv_idx(i + 2, j + 1)
            tris.append([v00, v10, v11])
            uv_tris.append([u00, u10, u11])
            tris.append([v00, v11, v01])
            uv_tris.append([u00, u11, u01])

    # Top/inner cap fan (ring k-1 -> pole 1):
    # (-i) x (+k) = +j (+Y), and edge (jn -> j) opposes quad's (j -> jn).
    rlast = ring_start + (k - 1) * n_phi
    for j in range(n_phi):
        jn = (j + 1) % n_phi
        a = rlast + j
        b = 1
        c = rlast + jn
        tris.append([a, b, c])
        uv_tris.append([uv_idx(k, j), uv_idx(k + 1, j), uv_idx(k, j + 1)])

    return (
        np.array(verts, dtype=np.float32),
        np.array(tris, dtype=np.int32),
        np.array(uvs, dtype=np.float32),
        np.array(uv_tris, dtype=np.int32),
    )


def resample_profile(ctrl_pts, n_samples_per_seg=3):
    """Densify a polyline profile smoothly with Catmull-Rom-like or linear subdivisions."""
    out = []
    for i in range(len(ctrl_pts) - 1):
        r0, y0 = ctrl_pts[i]
        r1, y1 = ctrl_pts[i + 1]
        for s in range(n_samples_per_seg):
            t = s / float(n_samples_per_seg)
            out.append((r0 + (r1 - r0) * t, y0 + (y1 - y0) * t))
    out.append(ctrl_pts[-1])
    return out


def generate_goblet():
    # Outer foot -> stem -> collar rings -> tulip bowl -> rolled lip -> inner bowl floor
    ctrl = [
        (0.24, 0.000),
        (0.26, 0.015),
        (0.25, 0.035),
        (0.18, 0.055),
        (0.09, 0.085),
        (0.052, 0.130),
        # Lower stem knop
        (0.085, 0.175),
        (0.050, 0.215),
        # Central stem knop (pronounced ring)
        (0.105, 0.265),
        (0.050, 0.315),
        # Upper stem collar
        (0.082, 0.365),
        (0.056, 0.405),
        # Chalice bowl outer curve
        (0.115, 0.450),
        (0.215, 0.525),
        (0.290, 0.630),
        (0.325, 0.750),
        (0.332, 0.880),
        (0.340, 0.975),
        # Rounded drinking lip
        (0.336, 0.996),
        (0.318, 1.000),
        (0.304, 0.988),
        # Inner bowl descending smoothly
        (0.296, 0.870),
        (0.282, 0.740),
        (0.242, 0.625),
        (0.165, 0.530),
        (0.075, 0.470),
        (0.025, 0.455),
    ]
    profile = resample_profile(ctrl, n_samples_per_seg=2)
    verts, tris, uvs, uv_tris = build_lathe_mesh(
        profile, n_phi=96, y_bottom_cap=0.0, y_top_cap=0.452
    )
    v_norms = verify_and_compute_normals(verts, tris, "alchemist_goblet")
    mtl_text = (
        "# Alchemist Goblet Material\n"
        "newmtl AlchemistBrass\n"
        "Ka 0.18 0.13 0.05\n"
        "Kd 0.86 0.66 0.28\n"
        "Ks 0.96 0.86 0.56\n"
        "Ns 110.0\n"
        "Ni 1.5\n"
        "d 1.0\n"
    )
    write_obj_and_mtl(
        MESH_DIR / "alchemist_goblet.obj",
        verts, tris, uvs, uv_tris, v_norms,
        mtl_name="alchemist_goblet.mtl", mat_name="AlchemistBrass", mtl_text=mtl_text,
    )


def generate_flask():
    # Hollow double-walled long-necked spherical potion decanter
    ctrl = [
        (0.18, 0.000),
        (0.21, 0.015),
        (0.19, 0.038),
        (0.26, 0.095),
        (0.345, 0.195),
        (0.375, 0.310),
        (0.350, 0.425),
        (0.265, 0.525),
        (0.145, 0.605),
        (0.098, 0.680),
        (0.090, 0.790),
        (0.094, 0.910),
        (0.132, 0.975),
        # Flared lip outer -> inner
        (0.138, 0.996),
        (0.118, 1.000),
        (0.095, 0.975),
        (0.062, 0.905),
        (0.058, 0.790),
        (0.064, 0.680),
        (0.110, 0.595),
        (0.225, 0.505),
        (0.305, 0.415),
        (0.330, 0.310),
        (0.302, 0.205),
        (0.220, 0.115),
        (0.125, 0.062),
        (0.035, 0.048),
    ]
    profile = resample_profile(ctrl, n_samples_per_seg=2)
    verts, tris, uvs, uv_tris = build_lathe_mesh(
        profile, n_phi=68, y_bottom_cap=0.0, y_top_cap=0.046
    )
    v_norms = verify_and_compute_normals(verts, tris, "alchemist_flask")
    mtl_text = (
        "# Alchemist Flask Material\n"
        "newmtl EmeraldGlass\n"
        "Ka 0.02 0.05 0.03\n"
        "Kd 0.12 0.68 0.38\n"
        "Ks 1.0 1.0 1.0\n"
        "Ns 250.0\n"
        "Ni 1.52\n"
        "d 0.15\n"
    )
    write_obj_and_mtl(
        MESH_DIR / "alchemist_flask.obj",
        verts, tris, uvs, uv_tris, v_norms,
        mtl_name="alchemist_flask.mtl", mat_name="EmeraldGlass", mtl_text=mtl_text,
    )


def generate_fluted_pedestal():
    # Classical pedestal with stepped plinth, torus molding, 16-fluted shaft, and capital
    ctrl = [
        (0.46, 0.000),
        (0.46, 0.075),
        (0.43, 0.085),
        (0.39, 0.105),
        (0.41, 0.135),
        (0.37, 0.165),
        (0.32, 0.190),
        # Fluted column shaft (y in [0.21, 0.80])
        (0.315, 0.220),
        (0.308, 0.310),
        (0.300, 0.410),
        (0.294, 0.510),
        (0.289, 0.610),
        (0.285, 0.710),
        (0.283, 0.795),
        # Capital necking & echinus
        (0.295, 0.820),
        (0.355, 0.855),
        (0.415, 0.895),
        (0.445, 0.925),
        (0.445, 0.995),
        (0.435, 1.000),
    ]
    profile = resample_profile(ctrl, n_samples_per_seg=1)

    def flute_mod(r, y, phi, _idx):
        # Smooth flute envelope strictly inside y in [0.21, 0.80]
        if 0.21 < y < 0.80:
            env = math.sin(math.pi * (y - 0.21) / (0.80 - 0.21)) ** 0.35
            flute = max(0.0, math.cos(16.0 * phi)) ** 1.6
            return r - 0.026 * env * flute
        return r

    verts, tris, uvs, uv_tris = build_lathe_mesh(
        profile, n_phi=96, y_bottom_cap=0.0, y_top_cap=1.000, radius_mod_fn=flute_mod
    )
    v_norms = verify_and_compute_normals(verts, tris, "fluted_pedestal")
    mtl_text = (
        "# Classical Fluted Pedestal Material\n"
        "newmtl CarvedWalnut\n"
        "Ka 0.10 0.07 0.04\n"
        "Kd 0.42 0.26 0.14\n"
        "Ks 0.35 0.28 0.22\n"
        "Ns 48.0\n"
        "d 1.0\n"
    )
    write_obj_and_mtl(
        MESH_DIR / "fluted_pedestal.obj",
        verts, tris, uvs, uv_tris, v_norms,
        mtl_name="fluted_pedestal.mtl", mat_name="CarvedWalnut", mtl_text=mtl_text,
    )


def generate_runic_medallion():
    """
    Beveled cylindrical coin/seal disk (y in [0, 0.12], R_outer=0.50, R_top_face=0.46)
    with clean planar [0,1] UVs on the top face:
      u = 0.5 + x / (2 * R_top)
      v = 0.5 - z / (2 * R_top)
    so +T = +X, +B = -Z, +N = T x B = +Y (right-handed!).
    """
    R_outer = 0.50
    R_top = 0.46
    H = 0.12
    n_phi = 96

    # Profile from outer bottom -> beveled rim -> outer top bevel
    profile = [
        (0.45, 0.000),
        (0.485, 0.010),
        (R_outer, 0.025),
        (R_outer, H - 0.025),
        (0.485, H - 0.010),
        (R_top, H),
    ]
    verts, tris, _, _ = build_lathe_mesh(profile, n_phi=n_phi, y_bottom_cap=0.0, y_top_cap=H)

    # Custom planar UVs for top cap (pole 1 & last ring) and edge-tinted UVs for sides/bottom
    uvs = []
    # 0: top center
    uvs.append([0.5, 0.5])
    # 1: solid bronze border sample for side/bottom faces
    uvs.append([0.05, 0.5])
    # 2..(n_phi+1): planar top ring UVs matching ring k-1 vertices
    top_ring_start = 2 + (len(profile) - 1) * n_phi
    top_uv_start = 2
    for j in range(n_phi):
        vx, _, vz = verts[top_ring_start + j]
        u = 0.5 + vx / (2.0 * R_top)
        v = 0.5 - vz / (2.0 * R_top)
        uvs.append([u, v])

    uv_tris = []
    # Top cap triangles are the last n_phi triangles in `tris`
    top_tri_start = len(tris) - n_phi
    for ti, (a, b, c) in enumerate(tris):
        if ti >= top_tri_start:
            # a is top_ring_start + j, b is pole 1, c is top_ring_start + jn
            ja = a - top_ring_start
            jc = c - top_ring_start
            uv_tris.append([top_uv_start + ja, 0, top_uv_start + jc])
        else:
            uv_tris.append([1, 1, 1])

    v_norms = verify_and_compute_normals(verts, tris, "runic_medallion")
    mtl_text = (
        "# Runic Medallion Material\n"
        "newmtl RunicBronze\n"
        "Ka 0.14 0.10 0.05\n"
        "Kd 0.72 0.55 0.28\n"
        "Ks 0.85 0.72 0.45\n"
        "Ns 80.0\n"
        "map_Kd ../textures/runic_seal_albedo.png\n"
        "map_Bump ../textures/runic_seal_normal.png\n"
        "d 1.0\n"
    )
    write_obj_and_mtl(
        MESH_DIR / "runic_medallion.obj",
        verts, tris, np.array(uvs, dtype=np.float32), np.array(uv_tris, dtype=np.int32), v_norms,
        mtl_name="runic_medallion.mtl", mat_name="RunicBronze", mtl_text=mtl_text,
    )


def generate_smoke_plume():
    """
    Watertight closed 2-manifold billowing helical smoke plume (~4,100 triangles)
    for MeshMedium ray-interval parity.
    """
    n_s = 48
    n_phi = 44
    s_vals = np.linspace(0.04, 0.96, n_s)
    phis = np.linspace(0.0, 2.0 * np.pi, n_phi, endpoint=False)

    def centerline(s):
        cx = 0.13 * s * math.cos(2.8 * math.pi * s)
        cz = 0.13 * s * math.sin(2.8 * math.pi * s)
        cy = s
        return np.array([cx, cy, cz], dtype=np.float64)

    def envelope_r(s):
        # Smoothly goes to 0 at s=0 and s=1; undulating billowing puffs
        bell = math.sin(math.pi * s) ** 0.75
        puffs = 1.0 + 0.24 * math.sin(5.0 * math.pi * s)
        return 0.19 * bell * puffs

    verts = []
    # Pole 0: bottom tip at s=0.0, Pole 1: top tip at s=1.0
    p_bot = centerline(0.0)
    p_top = centerline(1.0)
    verts.append(p_bot)
    verts.append(p_top)

    ring_start = 2
    for s in s_vals:
        c = centerline(s)
        # Tangent along centerline for local frame
        dc = centerline(min(1.0, s + 0.005)) - centerline(max(0.0, s - 0.005))
        t_vec = dc / np.linalg.norm(dc)
        ref = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        u_vec = np.cross(t_vec, ref)
        if np.linalg.norm(u_vec) < 1e-4:
            u_vec = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        u_vec /= np.linalg.norm(u_vec)
        # Note: make (u_vec, t_vec, w_vec) match our lathe winding (x=cos, z=sin, y=up -> u x w = -t or +t)
        # With u = +X, t = +Y, w = u x t = (1,0,0) x (0,1,0) = +Z!
        # Let's double-check: in lathe, x=cos, z=sin, y=up; d_profile(+Y) x d_phi(+Z at phi=0) = +X (OUTWARD)!
        w_vec = np.cross(u_vec, t_vec)
        w_vec /= np.linalg.norm(w_vec)

        base_r = envelope_r(s)
        for phi in phis:
            lobe = 1.0 + 0.15 * math.sin(3.0 * phi + 5.0 * s) + 0.09 * math.cos(5.0 * phi - 7.0 * s)
            r = base_r * lobe
            pt = c + r * (math.cos(phi) * u_vec + math.sin(phi) * w_vec)
            verts.append(pt)

    uvs = []
    for i in range(n_s + 2):
        vc = i / float(n_s + 1)
        for j in range(n_phi + 1):
            uvs.append([j / float(n_phi), vc])

    def uv_idx(row, col):
        return row * (n_phi + 1) + col

    tris = []
    uv_tris = []

    for j in range(n_phi):
        jn = (j + 1) % n_phi
        tris.append([0, ring_start + j, ring_start + jn])
        uv_tris.append([uv_idx(0, j), uv_idx(1, j), uv_idx(1, j + 1)])

    for i in range(n_s - 1):
        r0 = ring_start + i * n_phi
        r1 = ring_start + (i + 1) * n_phi
        for j in range(n_phi):
            jn = (j + 1) % n_phi
            v00, v01 = r0 + j, r0 + jn
            v10, v11 = r1 + j, r1 + jn
            tris.append([v00, v10, v11])
            uv_tris.append([uv_idx(i + 1, j), uv_idx(i + 2, j), uv_idx(i + 2, j + 1)])
            tris.append([v00, v11, v01])
            uv_tris.append([uv_idx(i + 1, j), uv_idx(i + 2, j + 1), uv_idx(i + 1, j + 1)])

    rlast = ring_start + (n_s - 1) * n_phi
    for j in range(n_phi):
        jn = (j + 1) % n_phi
        tris.append([rlast + j, 1, rlast + jn])
        uv_tris.append([uv_idx(n_s, j), uv_idx(n_s + 1, j), uv_idx(n_s, j + 1)])

    verts_arr = np.array(verts, dtype=np.float32)
    tris_arr = np.array(tris, dtype=np.int32)
    v_norms = verify_and_compute_normals(verts_arr, tris_arr, "smoke_plume")

    write_obj_and_mtl(
        MESH_DIR / "smoke_plume.obj",
        verts_arr, tris_arr, np.array(uvs, dtype=np.float32), np.array(uv_tris, dtype=np.int32), v_norms,
    )


def prepare_stanford_bunny(force: bool = False):
    dest = MESH_DIR / "stanford_bunny.obj"
    if not force and dest.exists() and dest.stat().st_size > 100_000:
        text = dest.read_text(encoding="utf-8", errors="ignore")
        v_cnt = sum(1 for ln in text.splitlines() if ln.startswith("v "))
        f_cnt = sum(1 for ln in text.splitlines() if ln.startswith("f "))
        if v_cnt > 1000 and f_cnt > 1000:
            print(f"[mesh] Existing {dest.name} valid (v={v_cnt}, f={f_cnt})")
            return

    url = "https://raw.githubusercontent.com/alecjacobson/common-3d-test-models/master/data/stanford-bunny.obj"
    print(f"[mesh] Downloading {url} ...")
    if not download_file(url, dest, timeout=45):
        raise RuntimeError(f"Failed to download {url}")

    text = dest.read_text(encoding="utf-8", errors="ignore")
    v_cnt = sum(1 for ln in text.splitlines() if ln.startswith("v "))
    f_cnt = sum(1 for ln in text.splitlines() if ln.startswith("f "))
    if v_cnt < 1000 or f_cnt < 1000:
        raise RuntimeError(f"Invalid stanford_bunny.obj: v={v_cnt}, f={f_cnt}")
    print(f"[mesh] Verified {dest.name} ({dest.stat().st_size:,} bytes, v={v_cnt}, f={f_cnt})")


def main():
    parser = argparse.ArgumentParser(description="Generate scene assets")
    parser.add_argument("--force", action="store_true", help="Re-download remote assets even if present")
    args = parser.parse_args()

    ensure_dirs()
    prepare_env_hdr(force=args.force)
    generate_sanity_normal_maps()
    generate_slate_tiles()
    generate_runic_seal()
    generate_ornate_relief()
    prepare_stanford_bunny(force=args.force)
    generate_goblet()
    generate_flask()
    generate_fluted_pedestal()
    generate_runic_medallion()
    generate_smoke_plume()
    print("[assets] All scene assets generated and verified successfully.")


if __name__ == "__main__":
    main()
