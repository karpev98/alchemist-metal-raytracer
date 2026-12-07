# Alchemist's Study Table — C++17 CPU Raytracer, Apple Metal ReSTIR/MetalFX Engine & Interactive 3D Physics Game

A hybrid physically based **C++17 CPU path/photon tracer** (`raytracer`) and **Apple Silicon Metal hardware raytracer** (`raytracer_gpu`) paired with an interactive real-time ray-traced 3D physics mini-game (*Alchemist's Sanctum Trial*).

![Hero Showcase — The Alchemist's Study Table (1920x1080)](renders/hero_1920x1080.png)

---

## Architecture Overview

### 1. `raytracer` — Multithreaded C++17 CPU Path & Photon Tracer
- **SIMD SAH BVH & Two-Level Acceleration (`code/BVH.h`, `code/Mesh.h`)**: Leaf-ordered Möller–Trumbore `TriAccel` primitives with inline SIMD 8-wide (or 4-wide NEON) SAH BVH traversal for meshes and top-level scene instances, plus `intersectAny` shadow early-exit.
- **Photon-Mapped Floor Caustics (`code/PhotonMap.h`)**: Pre-baked `O(1)` spatial hash / 2D caustic grid driven by traced refracted photon packets (`dielectric_caustics`), cleanly complementing Fresnel Beer–Lambert transmittance for non-caustic glass.
- **Zero-Allocation Participating Media (`code/Volume.h`)**: Analytical homogeneous slabs/blobs (`BlobMedium`) and ray-interval heterogeneous triangle-mesh volumes (`MeshMedium`) evaluated without per-ray heap allocations.
- **Sampling & Shading (`code/Renderer.h`, `code/Material.h`, `code/PerlinNoise.h`, `code/Texture.h`)**: Deterministic `8x8` lock-free tiled work-stealing, Welford adaptive variance sampling (`4x4` stratified batches), ACES Filmic / Reinhard / clamp tone mapping, tangent-space normal & roughness mapping, thin-lens depth of field, equirectangular `.hdr` IBL (`assets/env/studio.hdr`), and transform-invariant object-space 3D Perlin marble, wood, and 3D surface bump shaders.

### 2. `raytracer_gpu` — Apple Silicon MetalRT + ReSTIR DI + MetalFX Engine & Mini-Game
- **2-Queue Wavefront Spatiotemporal ReSTIR DI (`code/gpu/Raytracer.metal`, `code/gpu/MetalRenderer.mm`)**: Hardware Metal ray-tracing TLAS/BLAS traversal (`MTLAccelerationStructure`), Alias-Table RIS initial candidate sampling, temporal motion-vector reprojection (`prev_world_from_curr`), spatial neighbor resampling, and separated indirect wavefront queues (`wavefrontGlossyKernel` vs `wavefrontGlassKernel` with `Q16.16` atomic accumulation).
- **Two-Stage `0.25x` MetalFX Temporal Upscaler Cascade**: Combines `MTLFXTemporalScaler` with optional spatial upscaling (`0.25x` to `1.0x` render scale, dynamic motion scaling, or `OFF` native).
- **Perceptual Foveation & Low-Latency Motion Reflex**: Tursun et al. (2019) contrast-masked eccentricity + 3D distance ray budgeting (`FovLOD`, zero stationary bias after progressive frame 4) paired with 1-in-flight frame queueing, just-in-time pose latching, and Direct-to-Drawable present (`LowLat`).
- **Thin-Lens DoF & Dynamic Raycast Autofocus**: Live aperture radius control (`-`/`=`), toggle (`O`), and center-pixel autofocus (`F`) raycasting both static TLAS geometry and dynamic physics bodies (`GameWorld::raycastWorld`).
- **Interactive *Alchemist's Sanctum Trial* Mini-Game (`code/gpu/GamePhysics.h`, `code/gpu/InteractiveApp.mm`)**: C++17 4-substep / 6-iteration sequential-impulse rigid-body physics engine with Swept Sphere CCD, OBB-OBB SAT, kinematic moving platforms & orbiting hazards, first-person capsule controller (jump, coyote time, crouch, sprint, step-up, wall-slide), solid collision across both Game Mode and Free-Fly Mode (`N` toggles noclip), telekinesis grab/throw, glowing Arcane Plasma Blaster, shattering crystal target waves, `kDynRing = 4` Shared buffers with inline GPU TLAS rebuild, and a `hudOverlayKernel` GPU HUD.

| Naive 1-Light vs Spatiotemporal ReSTIR DI (1 spp) | Live Ray-Traced *Alchemist's Sanctum Trial* (720p, HUD + Physics) |
| :---: | :---: |
| ![ReSTIR 1 spp Comparison](renders/comp_restir_1spp_naive_vs_full.png) | ![Alchemist's Sanctum Trial Live 720p](renders/game_collision_fix_720p.png) |

### Apple Silicon Hardware-Adaptive Pipeline (M1–M5+)

At startup, `MetalRenderer::initialize` probes Apple GPU family capabilities (`Apple7` M1 through `Apple11` M6+), Metal 3/4 availability, `MTLFXTemporalDenoisedScaler` support, and compiles `code/gpu/Raytracer.metal` at the highest supported MSL version (`MTLLanguageVersion4_1` → `4_0` → `3_2` → `3_1` → `3_0` → `2_4`, with `MTLMathModeFast` and `GPU_*` capability macros).

| Subsystem | M1 / M2 (`Apple7`–`Apple8`) | M3 / M4 (`Apple9`, HW RT) | M5+ (`Apple10+`, HW RT + Neural Accel) | Manual Override |
| :--- | :--- | :--- | :--- | :--- |
| **MSL & Math Mode** | Highest compiling MSL (up to `4.1` on macOS 26+) | Highest compiling MSL (up to `4.1`) | Highest compiling MSL (up to `4.1`) + tensor ops | Runtime automatic cascade |
| **Analytic Primitives (`AnalyticRTMode::AUTO`)** | Shader loop for `<= 48` analytics; unified HW BBox TLAS + IFT (`unitSphereIsect`, `unitBoxIsect`, `unitQuadIsect`) above `48` | Unified HW BBox TLAS + `MTLIntersectionFunctionTable` always enabled | Unified HW BBox TLAS + `MTLIntersectionFunctionTable` always enabled | `--analytic-rt <auto\|on\|off>` / `Y` key |
| **Denoising (`DenoiserMode::AUTO`)** | `MTLFXTemporalDenoisedScaler` when available (else `NEURAL` fallback in `1 spp` motion) | `MTLFXTemporalDenoisedScaler` (or `NEURAL` fallback if unavailable) | **`BOTH`**: inline `mpp::tensor_ops::matmul2d` Shader Tensor neural RR + `MTLFXTemporalDenoisedScaler` | `--denoiser <auto\|metalfx\|neural\|both\|off>` / `I` key |

### Measured Apple Silicon Benchmarks (M1 Pro vs. M5 Max)

Observed headless benchmarks on **Apple M1 Pro (`Apple7`, `Metal4=ON`, `HW-RT=OFF`, `NeuralAccel=OFF`, `MSL 4.1`)** vs. **Apple M5 Max (`Apple10`, 18 CPU cores / 40 GPU cores, `Metal4=ON`, `HW-RT=ON`, `NeuralAccel=ON`, `MSL 4.1`, `maxThreadsPerGroup=1024`)**:

| Benchmark (`--depth 5 --restir full` unless noted) | Apple M1 Pro (`Apple7`) | Apple M5 Max (`Apple10`) | Key Takeaway |
| :--- | :--- | :--- | :--- |
| **CPU `verify_tests` Multi-Thread Scaling** | `5.21x`–`8.05x` (`10` threads, `0.078–0.100 s`) | **`14.20x`** (`18` threads, **`0.0277 s`**) | Bit-identical across `1` vs `18` threads |
| **CPU Baked 2D Caustic Grid Lookups** | `118.9`–`124.7 M lookups/s` | **`296.34 M lookups/s`** (`0.0169 s` for 5M) | `~2.4x` higher `O(1)` grid throughput |
| **`hero` `720p` (`16f`, `2 spp`, `1.0x`) BBox RT Parity** | `RMS = 0.0348 / 255` (`77.30 dB`) | `RMS = 0.0433 / 255` (`75.40 dB`) | Sub-LSB `HW-BBox` vs analytic shader parity |
| **`hero` `720p` (`64f`, `1 spp`, `1.0x` native)** | `52.52 ms/f` (`19.04 GPU FPS`) | **`5.59 ms/f` (`178.79 GPU FPS`)** | **`9.4x`** faster native `1280x720` path tracing |
| **`alchemist_game` `720p` Native (`232` inst, `1.0x`, `1 spp`)** | — | `9.14 ms/f` (`109.40 FPS`) → **`3.91 ms/f` (`255.91 GPU FPS`)** | **`2.34x`** 3rd-gen HW BBox RT speedup (`--analytic-rt on` vs `off`) |
| **`hero` `720p` (`8f`, `1 spp`, `0.5x` MetalFX) Neural Tensor RR** | `26.04`–`29.00 ms/f` (`34.5–38.4 GPU FPS`) | **`5.69 ms/f` (`175.69 GPU FPS`)** | **`4.6x–5.1x`** speedup on `mpp::tensor_ops::matmul2d` (`NeuralAccel=ON`) |
| **`hero` `720p` (`8f`, `1 spp`, `0.5x`) `MTLFXTemporalDenoisedScaler`** | `21.18 ms/f`, `21.86 → 22.57 dB` PSNR | `12.92 ms/f`, `21.59 → 22.57 dB` PSNR (`UBFNet/dBFNet fused-MXU`) | Denoises `1 spp` speckle cleanly vs `64f` ref |
| **Live `--game --game-sim` (`0.25x` MetalFX, `AUTO` Denoiser, `720p`)** | `4.54 ms/f` (`220.15 GPU FPS`, `4.87 ms` lat) | **`4.89 ms/f` (`204.69 GPU FPS`, `5.04 ms` lat)** | M5 Max `AUTO` runs **`BOTH`** denoisers (`MTL` + `Neural`) |
| **Live `--game --game-sim` (`0.25x` MetalFX, `AUTO` Denoiser, `1080p`)** | — | **`6.67 ms/f` (`149.90 GPU FPS`, `6.83 ms` lat)** | Full `1080p` interactive physics + `232` RT instances |
| **Live `--game --game-sim` (`0.25x` MetalFX, `AUTO` Denoiser, `4K`)** | — | **`11.78 ms/f` (`84.87 GPU FPS`, `11.98 ms` lat)** | **`84.9 GPU FPS`** at `3840x2160` with `BOTH` denoisers |

---

## Repository Layout

```text
.
├── CMakeLists.txt           # C++17 CMake build: raytracer, verify_tests, and (on Apple) raytracer_gpu
├── LICENSE                  # MIT License
├── Makefile                 # Standalone Make build (zero CMake dependency)
├── README.md
├── assets/
│   ├── env/                 # Equirectangular studio.hdr environment map
│   ├── meshes/              # .obj/.mtl geometry (bunny, goblet, pedestal, flask, medallion, smoke)
│   └── textures/            # PBR albedo & tangent-space normal maps + sanity bump maps
├── code/
│   ├── BVH.h, Mesh.h        # Two-level SAH BVH, TriAccel, and OBJ/MTL loader
│   ├── Core.h, Camera.h     # Math primitives, RNG, ACES tone mapping, thin-lens camera
│   ├── Image.h, Texture.h   # HDR/PNG/PPM image I/O and bilinear texture sampling
│   ├── Lights.h, Shapes.h   # Point/Quad/Sphere area lights, analytic & transformed shapes
│   ├── Material.h, Volume.h # Lambert, metal/glossy, Beer-Lambert dielectric, MeshMedium/BlobMedium
│   ├── PerlinNoise.h        # 3D Perlin marble, walnut wood, and procedural bump evaluation
│   ├── PhotonMap.h          # Caustic photon tracer and O(1) baked floor grid
│   ├── Renderer.h           # Multithreaded tiled path tracer & Welford adaptive sampling
│   ├── Scenes.h             # Hero, sanity, comparison, and 52-light sanctum scene builders
│   ├── main.cpp             # CPU renderer CLI
│   ├── verify_tests.cpp     # 6 automated CPU verification suites
│   └── gpu/
│       ├── GpuTypes.h           # Shared CPU/Metal structs (GPUObject, GPUUniforms, GPUHudUniforms)
│       ├── GpuSceneUploader.h   # Scene packer, Alias Table builder, and dynamic index maps
│       ├── GamePhysics.h        # 3D rigid-body/capsule physics, arena builder, 9 self-tests
│       ├── MetalRenderer.h/.mm  # MetalRT, ReSTIR, Wavefront, MetalFX, ring TLAS & HUD passes
│       ├── Raytracer.metal      # Metal raytracing kernels & HUD overlay shader
│       └── InteractiveApp.mm    # Cocoa/MetalKit interactive viewer, game loop & headless CLI
├── renders/                 # Curated showcase and comparison PNGs
└── scripts/
    ├── generate_assets.py   # Procedural mesh & PBR texture generator
    └── render_all.sh        # Builds Release targets, runs verify_tests, renders all CPU figures
```

---

## Build & Automated Verification

```bash
# Configure and compile Release targets with CMake (raytracer, verify_tests, and raytracer_gpu on macOS)
cmake -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j10

# Or build directly with GNU Make (no CMake required)
make -j$(sysctl -n hw.ncpu)

# Run the 6 CPU verification suites and 9 GamePhysics self-tests (or `make test`)
./build/verify_tests
./build/raytracer_gpu --test-physics
```

---

## Interactive Launch (`raytracer_gpu`)

```bash
# Launch interactive Metal raytracer viewer on the hero scene ("The Alchemist's Study Table")
./build/raytracer_gpu

# Launch directly into Scene 9 ("Alchemist's Sanctum Trial") in playable Game Mode
./build/raytracer_gpu --game
```

### Interactive Controls

| Key / Input | Action |
| :--- | :--- |
| `W` `A` `S` `D` / `Q` `E` / `Space` `C` | Move camera (Free-Fly) or walk/jump/crouch (Game Mode); `Shift` sprints (`3x` Free-Fly, `1.75x` Game Mode) |
| `Left-Drag` / `Arrow Keys` | Look around (`Right-Click` toggles mouse capture; `Esc` releases mouse capture or quits) |
| `1` – `9` | Switch scenes (`1:hero`, `2:comp_caustic`, `3:comp_perlin`, `4:comp_glossy`, `5:comp_media`, `6:comp_env`, `7:comp_normal_detail`, `8:restir_sanctum`, `9:alchemist_game`) |
| `Tab` | Toggle between **Game Mode** (gravity + capsule collisions + platforms + HUD) and **Free-Fly Mode** |
| `N` | Toggle **Noclip** (`OFF` by default; both Game Mode and Free-Fly collide solidly with scene geometry unless enabled) |
| `Left-Click` (captured) / `X` | Fire Arcane Plasma Blaster projectile (or throw telekinetically held object) |
| `E` (Game Mode) | Grab or drop nearest dynamic object via Telekinesis (`Q`/`E` fly vertically in Free-Fly Mode) |
| `K` | Spawn bouncy glowing Arcane Orb shower in `alchemist_game` |
| `H` | Toggle GPU HUD overlay |
| `U` / `,` / `.` | Cycle Upscaler (`DYNAMIC` / `MetalFX` / `OFF`) / Decrease or increase render scale (`0.25`, `0.34`, `0.50`, `0.67`, `0.75`, `1.00`) |
| `G` / `B` | Toggle `FULL ST ReSTIR` <-> `Naive 1-Light` / Cycle all 5 ReSTIR modes (`full`, `temporal`, `ris`, `naive1`, `off`) |
| `[` / `]` | Decrease / Increase SPP per frame (`1`, `2`, `4`, `8`, `16`) |
| `O` / `F` / `-` / `=` | Toggle Thin-Lens DoF / Autofocus center pixel (static + physics bodies) / Decrease or increase aperture radius |
| `V` / `T` / `R` | Toggle Volumes / Progressive Accumulation / Reset camera or restart game wave |
| `L` / `M` | Toggle `FovLOD` (Perceptual + 3D Distance Budgeting) / `LowLat` (Motion Reflex) |
| `Y` / `I` | Cycle `AnalyticRTMode` (`AUTO` / `HW-BBox` / `ShaderLoop`) / Cycle `DenoiserMode` (`AUTO` / `MetalFX-Denoised` / `Neural-Tensor` / `Both` / `OFF`) |
| `P` | Save screenshot PNG to `renders/gpu_capture.png` |

---

## CLI Reference

### CPU Raytracer (`./build/raytracer`)

```text
Usage: ./build/raytracer [options | output_path]
  --scene <name>       Scene name (hero, sanity_normal_off, sanity_normal_flat,
                       sanity_normal_bump, comp_normal_detail, comp_stochastic,
                       comp_glossy, comp_env, comp_caustic, comp_media, comp_perlin)
  --width <int>        Image width (default: 1920 for hero, 1280 otherwise)
  --height <int>       Image height (default: 1080 for hero, 720 otherwise)
  --spp <int>          Samples per pixel (default: 64)
  --depth <int>        Max ray recursion depth (default: 7)
  --threads <int>      Worker thread count (0 = auto)
  --photons <int>      Photons per caustic target (default: 600000)
  --exposure <float>   Tone map exposure (default: 1.0)
  --tonemap <mode>     aces | reinhard | none (default: aces)
  --output <path>      Output image (.png or .ppm; default: ./result.ppm)
  --ppm <path>         Optional secondary PPM output path
  --no-adaptive        Disable Welford adaptive sampling
  --adaptive-tol <f>   Adaptive sampling tolerance (default: 0.012)
  --quiet              Disable progress output
```

For full batch rendering (builds Release, runs `verify_tests`, renders all comparison scenes, builds crops, and renders `renders/hero_1920x1080.png` + `./result.ppm`), run:

```bash
bash scripts/render_all.sh
```

### Metal GPU Raytracer (`./build/raytracer_gpu`)

```text
Usage: ./build/raytracer_gpu [options]
  --scene <name>         Scene: hero, comp_caustic, comp_perlin, comp_glossy, comp_media,
                         comp_env, comp_normal_detail, restir_sanctum, alchemist_game
  --width <int>          Viewport width (default: 1280)
  --height <int>         Viewport height (default: 720)
  --spp <int>            Samples per pixel per frame (default: 1)
  --depth <int>          Max ray bounce depth (default: 5)
  --frames <int>         Frames to run in --headless mode (default: 32)
  --restir <mode>        ReSTIR mode: full, temporal, ris, naive1, off (default: full)
  --upscale <mode>       Upscale mode: dynamic, metalfx, off (default: dynamic)
  --render-scale <f>     Internal render scale in [0.25, 1.0] (default: 0.25)
  --perceptual <on|off>  Perceptual contrast foveation + 3D distance budgeting (default: on)
  --low-latency <on|off> Low-latency motion reflex + 1-frame queue cap (default: on)
  --analytic-rt <auto|on|off> HW BBox TLAS for analytic shapes (default: auto)
  --denoiser <auto|metalfx|neural|both|off> Denoiser pipeline (default: auto)
  --dof <on|off>         Enable Thin-Lens DoF (default: scene-dependent)
  --motion-sim           Simulate continuous camera motion in --headless mode
  --game                 Start GUI directly in Scene 9 ('alchemist_game') Game Mode
  --game-sim             Simulate live AI gameplay in --headless mode
  --test-physics         Run 9 C++17 GamePhysics solver self-tests and exit
  --no-accum             Disable multi-frame image accumulation
  --headless             Run offscreen benchmark without GUI window
  --output <path.png>    Output PNG path in headless mode (default: renders/gpu_hero.png)
  -h, --help             Show this help message
```

---

## License

This project is licensed under the [MIT License](LICENSE).
