#import "GamePhysics.h"
#import "MetalRenderer.h"
#import "Scenes.h"

#import <Cocoa/Cocoa.h>
#import <CoreGraphics/CoreGraphics.h>
#import <MetalKit/MetalKit.h>
#import <QuartzCore/CAMetalLayer.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

namespace {

enum KeyMask : uint32_t {
    KEY_W     = 1u << 0,
    KEY_S     = 1u << 1,
    KEY_A     = 1u << 2,
    KEY_D     = 1u << 3,
    KEY_E     = 1u << 4,
    KEY_Q     = 1u << 5,
    KEY_SPACE = 1u << 6,
    KEY_C     = 1u << 7,
    KEY_SHIFT = 1u << 8,
    KEY_LEFT  = 1u << 9,
    KEY_RIGHT = 1u << 10,
    KEY_UP    = 1u << 11,
    KEY_DOWN  = 1u << 12
};

struct AppOptions {
    std::string scene_name = "hero";
    int width = 1280;
    int height = 720;
    int spp = 1;
    int depth = 5;
    int frames = 32;
    bool headless = false;
    bool no_accum = false;
    ReSTIRMode restir_mode = ReSTIRMode::FULL;
    UpscaleMode upscale_mode = UpscaleMode::DYNAMIC;
    float render_scale = 0.25f;
    bool enable_perceptual = true;
    bool enable_low_latency = true;
    AnalyticRTMode analytic_rt_mode = AnalyticRTMode::AUTO;
    DenoiserMode denoiser_mode = DenoiserMode::AUTO;
    bool has_dof_override = false;
    bool enable_dof = true;
    bool motion_sim = false;
    bool game_mode = false;
    bool game_sim = false;
    bool test_physics = false;
    std::string output_path = "renders/gpu_hero.png";
};

void printUsage(const char* argv0) {
    std::cout << "Usage: " << argv0 << " [options]\n"
              << "  --scene <name>        Scene: hero, comp_caustic, comp_perlin, comp_glossy, comp_media, comp_env, comp_normal_detail, restir_sanctum, alchemist_game\n"
              << "  --width <int>         Viewport width (default: 1280)\n"
              << "  --height <int>        Viewport height (default: 720)\n"
              << "  --spp <int>           Samples per pixel per frame (default: 1)\n"
              << "  --depth <int>         Max ray bounce depth (default: 5)\n"
              << "  --frames <int>        Frames to run in --headless mode (default: 32)\n"
              << "  --restir <mode>       ReSTIR mode: full, temporal, ris, naive1, off (default: full)\n"
              << "  --upscale <mode>      Upscale mode: dynamic, metalfx, off (default: dynamic)\n"
              << "  --render-scale <f>    Internal render scale in [0.25, 1.0] (default: 0.25)\n"
              << "  --perceptual <on|off> Perceptual contrast foveation + 3D distance budgeting (default: on)\n"
              << "  --low-latency <on|off> Low-latency motion reflex + 1-frame queue cap (default: on)\n"
              << "  --analytic-rt <auto|on|off> HW BBox TLAS for analytic shapes (default: auto)\n"
              << "  --denoiser <auto|metalfx|neural|both|off> Denoiser pipeline (default: auto)\n"
              << "  --dof <on|off>        Enable Thin-Lens DoF (default: scene-dependent)\n"
              << "  --motion-sim          Simulate continuous camera motion in --headless mode\n"
              << "  --game                Start GUI directly in Scene 9 ('alchemist_game') Game Mode\n"
              << "  --game-sim            Simulate live AI gameplay in --headless mode\n"
              << "  --test-physics        Run 9 C++17 GamePhysics solver self-tests and exit\n"
              << "  --no-accum            Disable multi-frame image accumulation\n"
              << "  --headless            Run offscreen benchmark without GUI window\n"
              << "  --output <path.png>   Output PNG path in headless mode (default: renders/gpu_hero.png)\n"
              << "  -h, --help            Show this help message\n";
}

bool parseOnOff(const std::string& val, bool& out_flag) {
    if (val == "on" || val == "1" || val == "true") { out_flag = true; return true; }
    if (val == "off" || val == "0" || val == "false") { out_flag = false; return true; }
    return false;
}

bool parseRestirMode(const std::string& val, ReSTIRMode& out_mode) {
    if (val == "full") { out_mode = ReSTIRMode::FULL; return true; }
    if (val == "temporal") { out_mode = ReSTIRMode::TEMPORAL; return true; }
    if (val == "ris") { out_mode = ReSTIRMode::RIS; return true; }
    if (val == "naive1") { out_mode = ReSTIRMode::NAIVE1; return true; }
    if (val == "off") { out_mode = ReSTIRMode::OFF; return true; }
    return false;
}

bool parseUpscaleMode(const std::string& val, UpscaleMode& out_mode) {
    if (val == "dynamic") { out_mode = UpscaleMode::DYNAMIC; return true; }
    if (val == "metalfx") { out_mode = UpscaleMode::METALFX; return true; }
    if (val == "off") { out_mode = UpscaleMode::OFF; return true; }
    return false;
}

bool parseAnalyticRTMode(const std::string& val, AnalyticRTMode& out_mode) {
    if (val == "auto") { out_mode = AnalyticRTMode::AUTO; return true; }
    if (val == "on" || val == "1" || val == "true") { out_mode = AnalyticRTMode::ON; return true; }
    if (val == "off" || val == "0" || val == "false") { out_mode = AnalyticRTMode::OFF; return true; }
    return false;
}

bool parseDenoiserMode(const std::string& val, DenoiserMode& out_mode) {
    if (val == "auto") { out_mode = DenoiserMode::AUTO; return true; }
    if (val == "metalfx") { out_mode = DenoiserMode::METALFX; return true; }
    if (val == "neural") { out_mode = DenoiserMode::NEURAL; return true; }
    if (val == "both") { out_mode = DenoiserMode::BOTH; return true; }
    if (val == "off") { out_mode = DenoiserMode::OFF; return true; }
    return false;
}

bool parseArgs(int argc, const char** argv, AppOptions& opts) {
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        auto needVal = [&](const char* flag) -> const char* {
            if (i + 1 >= argc) {
                std::cerr << "Missing value for " << flag << "\n";
                return nullptr;
            }
            return argv[++i];
        };
        if (arg == "--scene") {
            const char* v = needVal("--scene");
            if (!v) return false;
            opts.scene_name = v;
        } else if (arg == "--width") {
            const char* v = needVal("--width");
            if (!v) return false;
            opts.width = std::max(64, std::atoi(v));
        } else if (arg == "--height") {
            const char* v = needVal("--height");
            if (!v) return false;
            opts.height = std::max(64, std::atoi(v));
        } else if (arg == "--spp") {
            const char* v = needVal("--spp");
            if (!v) return false;
            opts.spp = std::max(1, std::atoi(v));
        } else if (arg == "--depth") {
            const char* v = needVal("--depth");
            if (!v) return false;
            opts.depth = std::max(0, std::atoi(v));
        } else if (arg == "--frames") {
            const char* v = needVal("--frames");
            if (!v) return false;
            opts.frames = std::max(1, std::atoi(v));
        } else if (arg == "--restir") {
            const char* v = needVal("--restir");
            if (!v || !parseRestirMode(v, opts.restir_mode)) {
                std::cerr << "Invalid --restir mode (expected full|temporal|ris|naive1|off)\n";
                return false;
            }
        } else if (arg == "--upscale") {
            const char* v = needVal("--upscale");
            if (!v || !parseUpscaleMode(v, opts.upscale_mode)) {
                std::cerr << "Invalid --upscale mode (expected dynamic|metalfx|off)\n";
                return false;
            }
        } else if (arg == "--render-scale") {
            const char* v = needVal("--render-scale");
            if (!v) return false;
            opts.render_scale = std::clamp(static_cast<float>(std::atof(v)), 0.25f, 1.0f);
        } else if (arg == "--perceptual") {
            const char* v = needVal("--perceptual");
            if (!v || !parseOnOff(v, opts.enable_perceptual)) {
                std::cerr << "Invalid --perceptual value (expected on|off)\n";
                return false;
            }
        } else if (arg == "--low-latency") {
            const char* v = needVal("--low-latency");
            if (!v || !parseOnOff(v, opts.enable_low_latency)) {
                std::cerr << "Invalid --low-latency value (expected on|off)\n";
                return false;
            }
        } else if (arg == "--analytic-rt") {
            const char* v = needVal("--analytic-rt");
            if (!v || !parseAnalyticRTMode(v, opts.analytic_rt_mode)) {
                std::cerr << "Invalid --analytic-rt mode (expected auto|on|off)\n";
                return false;
            }
        } else if (arg == "--denoiser") {
            const char* v = needVal("--denoiser");
            if (!v || !parseDenoiserMode(v, opts.denoiser_mode)) {
                std::cerr << "Invalid --denoiser mode (expected auto|metalfx|neural|both|off)\n";
                return false;
            }
        } else if (arg == "--dof") {
            const char* v = needVal("--dof");
            if (!v || !parseOnOff(v, opts.enable_dof)) {
                std::cerr << "Invalid --dof value (expected on|off)\n";
                return false;
            }
            opts.has_dof_override = true;
        } else if (arg == "--motion-sim") {
            opts.motion_sim = true;
        } else if (arg == "--game") {
            opts.game_mode = true;
            opts.scene_name = "alchemist_game";
        } else if (arg == "--game-sim") {
            opts.game_sim = true;
            opts.game_mode = true;
            if (opts.scene_name == "hero") opts.scene_name = "alchemist_game";
        } else if (arg == "--test-physics") {
            opts.test_physics = true;
        } else if (arg == "--no-accum") {
            opts.no_accum = true;
        } else if (arg == "--headless") {
            opts.headless = true;
        } else if (arg == "--output") {
            const char* v = needVal("--output");
            if (!v) return false;
            opts.output_path = v;
        } else if (arg == "-h" || arg == "--help") {
            printUsage(argv[0]);
            std::exit(0);
        } else {
            std::cerr << "Unknown option: " << arg << "\n";
            return false;
        }
    }
    return true;
}

Scene buildAndPrepareScene(const std::string& name,
                           int width,
                           int height,
                           int max_depth,
                           GamePhysics::GameWorld* out_game_world = nullptr) {
    int w = width;
    int h = height;
    const auto t0 = std::chrono::steady_clock::now();
    Scene scene = (name == "alchemist_game" && out_game_world != nullptr)
        ? out_game_world->buildArenaScene(w, h)
        : Scenes::buildSceneByName(name, w, h);

    RenderConfig cfg;
    cfg.width = w;
    cfg.height = h;
    cfg.max_depth = max_depth;
    cfg.photons_per_target = 600000;
    cfg.show_progress = false;
    scene.buildAcceleration(cfg);

    const auto t1 = std::chrono::steady_clock::now();
    const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    std::cout << "[Scene] Built '" << name << "' + BVH/Caustics in " << ms << " ms\n";
    return scene;
}

} // namespace

// ============================================================================
// Interactive MTKView + Cocoa Controller
// ============================================================================
@interface RaytracerView : MTKView <MTKViewDelegate>
@property (nonatomic, weak) NSWindow* hostWindow;
- (instancetype)initWithFrame:(NSRect)frameRect
                       device:(id<MTLDevice>)device
                  initialOpts:(AppOptions)opts;
- (void)releaseMouseCapture;
@end

@implementation RaytracerView {
    MetalRenderer _renderer;
    Scene _scene;
    CameraState _cam;
    CameraState _initialCam;
    RenderSettings _settings;
    std::string _sceneName;

    uint32_t _keyMask;
    uint32_t _frameIndex;
    uint64_t _accumSpp;
    int _motionSettleRemaining;
    bool _wasUsingMetalFX;
    bool _mouseCaptured;
    bool _leftDragging;
    bool _dofUserOverridden;

    std::chrono::steady_clock::time_point _lastTick;
    std::chrono::steady_clock::time_point _lastTitleUpdate;
    double _smoothedFps;
    double _smoothedMs;
    std::atomic<double> _lastGpuMs;

    dispatch_semaphore_t _inflightSem;
    std::atomic<int> _inflightCount;
    float _pendingYawDelta;
    float _pendingPitchDelta;
    double _gpuMotionMs;
    float _governedScale;

    GamePhysics::GameWorld _gameWorld;
    GPUSceneData _dynScene;
    bool _gameMode;
    bool _hudEnabled;
    bool _jumpQueued;
    bool _noclip;
    RenderSettings _lastTitleSettings;
    bool _lastTitleUseMetalFX;
    float _lastTitleScale;
    int _lastTitleEffSpp;
}

- (instancetype)initWithFrame:(NSRect)frameRect
                       device:(id<MTLDevice>)device
                  initialOpts:(AppOptions)opts {
    self = [super initWithFrame:frameRect device:device];
    if (self) {
        self.delegate = self;
        self.colorPixelFormat = MTLPixelFormatBGRA8Unorm;
        self.framebufferOnly = NO;
        self.preferredFramesPerSecond = 60;
        self.autoResizeDrawable = NO;
        self.drawableSize = CGSizeMake(opts.width, opts.height);

        CAMetalLayer* metalLayer = (CAMetalLayer*)self.layer;
        if (metalLayer) {
            metalLayer.maximumDrawableCount = 2;
            metalLayer.framebufferOnly = NO;
        }

        _sceneName = opts.scene_name;
        _settings.spp_per_frame = opts.spp;
        _settings.max_depth = opts.depth;
        _dofUserOverridden = opts.has_dof_override;
        _settings.enable_dof = opts.has_dof_override ? opts.enable_dof : true;
        _settings.enable_volumes = true;
        _settings.enable_accumulation = !opts.no_accum;
        _settings.restir_mode = opts.restir_mode;
        _settings.upscale_mode = opts.upscale_mode;
        _settings.render_scale = opts.render_scale;
        _settings.enable_perceptual_foveation = opts.enable_perceptual;
        _settings.enable_low_latency_motion = opts.enable_low_latency;
        _settings.analytic_rt_mode = opts.analytic_rt_mode;
        _settings.denoiser_mode = opts.denoiser_mode;
        _settings.gaze_uv = glm::vec2(0.5f, 0.5f);
        _settings.in_motion = false;

        _keyMask = 0u;
        _frameIndex = 0u;
        _accumSpp = 0u;
        _motionSettleRemaining = 0;
        _wasUsingMetalFX = false;
        _mouseCaptured = false;
        _leftDragging = false;
        _smoothedFps = 60.0;
        _smoothedMs = 16.6;
        _lastGpuMs.store(0.0);

        _inflightSem = dispatch_semaphore_create(2);
        _inflightCount.store(0);
        _pendingYawDelta = 0.0f;
        _pendingPitchDelta = 0.0f;
        _gpuMotionMs = 10.0;
        _governedScale = opts.render_scale;
        _gameMode = opts.game_mode || (opts.scene_name == "alchemist_game");
        _hudEnabled = _gameMode;
        _jumpQueued = false;
        _noclip = false;
        _lastTitleSettings = _settings;
        _lastTitleUseMetalFX = false;
        _lastTitleScale = opts.render_scale;
        _lastTitleEffSpp = opts.spp;

        std::string err;
        if (!_renderer.initialize(err)) {
            std::cerr << "[Fatal] " << err << "\n";
            return nil;
        }
        _renderer.resize(opts.width, opts.height);
        [self loadSceneByName:_sceneName width:opts.width height:opts.height];

        _lastTick = std::chrono::steady_clock::now();
        _lastTitleUpdate = _lastTick;
    }
    return self;
}

- (void)loadSceneByName:(const std::string&)name width:(int)w height:(int)h {
    _sceneName = name;
    const bool is_game_scene = (name == "alchemist_game");
    _scene = buildAndPrepareScene(name, w, h, _settings.max_depth, is_game_scene ? &_gameWorld : nullptr);
    _renderer.uploadScene(_scene);
    _dynScene = GpuSceneUploader::packScene(_scene);
    if (is_game_scene) {
        _gameWorld.bindSceneMappings(_dynScene);
    } else {
        _gameWorld.initFromExistingScene(_scene, _dynScene);
    }
    _gameMode = is_game_scene;
    _hudEnabled = is_game_scene;
    if (!is_game_scene) {
        _renderer.setHudState(GPUHudUniforms{});
    }
    _cam = CameraState::fromCamera(_scene.camera);
    _cam.setAspect(w, h);
    if (!_dofUserOverridden) {
        _settings.enable_dof = (_cam.aperture_radius > 1e-5f);
    }
    if (_settings.enable_dof && _cam.aperture_radius <= 1e-5f) {
        _cam.aperture_radius = 0.028f;
        _cam.focal_distance = std::max(0.15f, _cam.focal_distance);
    }
    _initialCam = _cam;
    _frameIndex = 0u;
    _accumSpp = 0u;
    _motionSettleRemaining = 0;
    _wasUsingMetalFX = false;
    _jumpQueued = false;
}

- (BOOL)acceptsFirstResponder {
    return YES;
}

- (void)setFrameSize:(NSSize)newSize {
    [super setFrameSize:newSize];
    int w = std::max(64, static_cast<int>(newSize.width));
    int h = std::max(64, static_cast<int>(newSize.height));
    self.drawableSize = CGSizeMake(w, h);
    _renderer.resize(w, h);
    _cam.setAspect(w, h);
    _frameIndex = 0u;
    _accumSpp = 0u;
}

- (void)releaseMouseCapture {
    if (_mouseCaptured) {
        _mouseCaptured = false;
        CGAssociateMouseAndMouseCursorPosition(true);
        [NSCursor unhide];
    }
}

- (void)resetInputState {
    _keyMask = 0u;
    _leftDragging = false;
    [self releaseMouseCapture];
}

- (void)mtkView:(MTKView*)view drawableSizeWillChange:(CGSize)size {
    (void)view;
    int w = std::max(64, static_cast<int>(size.width));
    int h = std::max(64, static_cast<int>(size.height));
    _renderer.resize(w, h);
    _cam.setAspect(w, h);
    _frameIndex = 0u;
    _accumSpp = 0u;
}

- (bool)updateCameraFromInput:(double)dt {
    bool moved = false;
    const float base_speed = (_keyMask & KEY_SHIFT) ? 6.0f : 2.0f;
    const float move_dist = base_speed * static_cast<float>(dt);
    const float rot_speed = 1.65f * static_cast<float>(dt);

    glm::vec3 delta(0.0f);
    if (_keyMask & KEY_W) delta += _cam.forward;
    if (_keyMask & KEY_S) delta -= _cam.forward;
    if (_keyMask & KEY_D) delta += _cam.right;
    if (_keyMask & KEY_A) delta -= _cam.right;
    if (_keyMask & (KEY_E | KEY_SPACE)) delta += glm::vec3(0.0f, 1.0f, 0.0f);
    if (_keyMask & (KEY_Q | KEY_C)) delta -= glm::vec3(0.0f, 1.0f, 0.0f);

    if (glm::dot(delta, delta) > 1e-8f) {
        _cam.eye += glm::normalize(delta) * move_dist;
        moved = true;
    }

    float dyaw = 0.0f;
    float dpitch = 0.0f;
    if (_keyMask & KEY_RIGHT) dyaw += rot_speed;
    if (_keyMask & KEY_LEFT)  dyaw -= rot_speed;
    if (_keyMask & KEY_UP)    dpitch += rot_speed;
    if (_keyMask & KEY_DOWN)  dpitch -= rot_speed;

    if (dyaw != 0.0f || dpitch != 0.0f) {
        _cam.yaw_rad += dyaw;
        _cam.pitch_rad += dpitch;
        _cam.updateBasisFromYawPitch();
        moved = true;
    }

    if (!_gameMode && !_noclip && _gameWorld.initialized) {
        const glm::vec3 before_col = _cam.eye;
        _gameWorld.resolveFreeFlyCamera(_cam.eye, 0.24f);
        if (glm::length(_cam.eye - before_col) > 1e-5f) {
            moved = true;
        }
    }

    return moved;
}

- (void)drawInMTKView:(MTKView*)view {
    const bool has_pending_look = (std::abs(_pendingYawDelta) > 1e-6f || std::abs(_pendingPitchDelta) > 1e-6f);
    const bool active_input = (_keyMask != 0u) || has_pending_look || _gameWorld.is_arena;
    const bool motion_reflex_now = (active_input || _motionSettleRemaining > 0) && _settings.enable_low_latency_motion;

    if (motion_reflex_now) {
        // Cap to 1 in-flight GPU frame during motion (sleep until prior frame completes)
        dispatch_semaphore_wait(_inflightSem, DISPATCH_TIME_FOREVER);
        dispatch_semaphore_wait(_inflightSem, DISPATCH_TIME_FOREVER);
        dispatch_semaphore_signal(_inflightSem);
    } else {
        dispatch_semaphore_wait(_inflightSem, DISPATCH_TIME_FOREVER);
    }

    CAMetalLayer* metalLayer = (CAMetalLayer*)self.layer;
    if (metalLayer) {
        metalLayer.displaySyncEnabled = !motion_reflex_now;
    }

    id<CAMetalDrawable> drawable = view.currentDrawable;
    if (!drawable) {
        dispatch_semaphore_signal(_inflightSem);
        return;
    }

    // Just-in-Time pose: sample clock & latch WASD + pending mouse deltas AFTER waiting for drawable
    const auto now = std::chrono::steady_clock::now();
    const double dt = std::clamp(std::chrono::duration<double>(now - _lastTick).count(), 1e-4, 0.25);
    _lastTick = now;

    bool moved = false;
    if (std::abs(_pendingYawDelta) > 1e-6f || std::abs(_pendingPitchDelta) > 1e-6f) {
        _cam.yaw_rad += _pendingYawDelta;
        _cam.pitch_rad += _pendingPitchDelta;
        _pendingYawDelta = 0.0f;
        _pendingPitchDelta = 0.0f;
        _cam.updateBasisFromYawPitch();
        moved = true;
    }

    if (_gameMode && !_noclip) {
        const float rot_speed = 1.65f * static_cast<float>(dt);
        float dyaw = 0.0f, dpitch = 0.0f;
        if (_keyMask & KEY_RIGHT) dyaw += rot_speed;
        if (_keyMask & KEY_LEFT)  dyaw -= rot_speed;
        if (_keyMask & KEY_UP)    dpitch += rot_speed;
        if (_keyMask & KEY_DOWN)  dpitch -= rot_speed;
        if (dyaw != 0.0f || dpitch != 0.0f) {
            _cam.yaw_rad += dyaw;
            _cam.pitch_rad += dpitch;
            _cam.updateBasisFromYawPitch();
            moved = true;
        }

        glm::vec3 fwd_xz(_cam.forward.x, 0.0f, _cam.forward.z);
        if (glm::dot(fwd_xz, fwd_xz) > 1e-6f) fwd_xz = glm::normalize(fwd_xz);
        else fwd_xz = glm::vec3(0.0f, 0.0f, -1.0f);
        glm::vec3 right_xz(_cam.right.x, 0.0f, _cam.right.z);
        if (glm::dot(right_xz, right_xz) > 1e-6f) right_xz = glm::normalize(right_xz);
        else right_xz = glm::vec3(1.0f, 0.0f, 0.0f);

        glm::vec3 wish_xz(0.0f);
        if (_keyMask & KEY_W) wish_xz += fwd_xz;
        if (_keyMask & KEY_S) wish_xz -= fwd_xz;
        if (_keyMask & KEY_D) wish_xz += right_xz;
        if (_keyMask & KEY_A) wish_xz -= right_xz;

        const bool jump_req = _jumpQueued;
        _jumpQueued = false;
        _gameWorld.step(
            static_cast<float>(dt), true, wish_xz, jump_req,
            (_keyMask & KEY_C) != 0u, (_keyMask & KEY_SHIFT) != 0u, _cam
        );
        if (glm::dot(wish_xz, wish_xz) > 1e-6f || jump_req || glm::length(_gameWorld.player.vel) > 0.05f) {
            moved = true;
        }
    } else {
        if ([self updateCameraFromInput:dt]) {
            moved = true;
        }
        if (_gameWorld.is_arena) {
            _gameWorld.step(static_cast<float>(dt), false, glm::vec3(0.0f), false, false, false, _cam);
        }
    }

    if (_gameWorld.is_arena) {
        _gameWorld.syncToGPUScene(_dynScene);
        _renderer.updateDynamicScene(_dynScene);
    }
    _renderer.setHudState(_gameWorld.buildHudUniforms(_renderer.width(), _renderer.height(), _hudEnabled, _cam));

    if (moved) {
        _frameIndex = 0u;
        _accumSpp = 0u;
        _motionSettleRemaining = 6;
    }

    const bool is_in_motion = moved || _gameWorld.is_arena || (_motionSettleRemaining > 0);
    if (!moved && _motionSettleRemaining > 0) {
        --_motionSettleRemaining;
    }

    RenderSettings frame_settings = _settings;
    frame_settings.in_motion = is_in_motion;

    bool use_metalfx = false;
    float active_scale = 1.0f;
    if (is_in_motion && _settings.enable_low_latency_motion) {
        if (frame_settings.restir_mode == ReSTIRMode::OFF) {
            frame_settings.restir_mode = ReSTIRMode::FULL;
        }
        frame_settings.spp_per_frame = 1;
        frame_settings.restir_m_init = std::min(frame_settings.restir_m_init, 6u);
        frame_settings.restir_spatial_neighbors = std::min(frame_settings.restir_spatial_neighbors, 2u);
        frame_settings.max_depth = std::min(frame_settings.max_depth, 3);
    }

    if (frame_settings.restir_mode != ReSTIRMode::OFF && _renderer.supportsMetalFX()) {
        if (frame_settings.upscale_mode == UpscaleMode::METALFX ||
            (frame_settings.upscale_mode == UpscaleMode::DYNAMIC && is_in_motion)) {
            use_metalfx = true;
            if (is_in_motion && _settings.enable_low_latency_motion) {
                if (_gpuMotionMs > 15.0) {
                    _governedScale = std::max(0.25f, _governedScale * 0.85f);
                } else if (_gpuMotionMs < 11.0) {
                    _governedScale = std::min(_settings.render_scale, _governedScale + 0.05f);
                }
                active_scale = std::clamp(_governedScale, 0.25f, _settings.render_scale);
            } else {
                active_scale = _settings.render_scale;
            }
        }
    }

    if (!is_in_motion && _lastGpuMs.load(std::memory_order_relaxed) > 30.0) {
        frame_settings.spp_per_frame = 1;
    }

    if (use_metalfx && !_wasUsingMetalFX) {
        _renderer.resetMetalFXHistory();
    } else if (!use_metalfx && _wasUsingMetalFX) {
        _frameIndex = 0u;
        _accumSpp = 0u;
    }
    _wasUsingMetalFX = use_metalfx;

    const uint32_t dispatch_frame = (frame_settings.enable_accumulation && !use_metalfx && !is_in_motion)
        ? _frameIndex
        : 0u;
    const int eff_spp = use_metalfx ? 1 : frame_settings.spp_per_frame;
    if (dispatch_frame == 0u) {
        _accumSpp = static_cast<uint64_t>(eff_spp);
    } else {
        _accumSpp += static_cast<uint64_t>(eff_spp);
    }

    _inflightCount.fetch_add(1, std::memory_order_release);
    __weak RaytracerView* weakSelf = self;
    _renderer.encodeFrameToDrawable(drawable.texture, drawable, _cam, frame_settings,
                                    dispatch_frame, use_metalfx, active_scale,
        ^(double gpu_ms) {
            RaytracerView* strongSelf = weakSelf;
            if (strongSelf) {
                strongSelf->_lastGpuMs.store(gpu_ms, std::memory_order_relaxed);
                if (is_in_motion) {
                    strongSelf->_gpuMotionMs = 0.7 * strongSelf->_gpuMotionMs + 0.3 * gpu_ms;
                }
                strongSelf->_inflightCount.fetch_sub(1, std::memory_order_release);
                dispatch_semaphore_signal(strongSelf->_inflightSem);
            }
        });

    if (frame_settings.enable_accumulation && !use_metalfx && !is_in_motion) {
        ++_frameIndex;
    } else {
        _frameIndex = 0u;
    }

    const double inst_ms = dt * 1000.0;
    const double inst_fps = 1.0 / dt;
    _smoothedMs = 0.85 * _smoothedMs + 0.15 * inst_ms;
    _smoothedFps = 0.85 * _smoothedFps + 0.15 * inst_fps;

    _lastTitleSettings = frame_settings;
    _lastTitleUseMetalFX = use_metalfx;
    _lastTitleScale = active_scale;
    _lastTitleEffSpp = eff_spp;

    if (std::chrono::duration<double>(now - _lastTitleUpdate).count() >= 0.15 && self.hostWindow) {
        _lastTitleUpdate = now;
        [self updateWindowTitle];
    }
}

- (void)updateWindowTitle {
    if (!self.hostWindow) return;
    const double gpu_ms = _lastGpuMs.load(std::memory_order_relaxed);
    const int pct = static_cast<int>(std::lround(_lastTitleScale * 100.0f));
    const int out_w = _renderer.width();
    const int out_h = _renderer.height();
    const int render_w = _lastTitleUseMetalFX
        ? std::max(64, static_cast<int>(std::lround(static_cast<double>(out_w) * _lastTitleScale)))
        : out_w;
    const int render_h = _lastTitleUseMetalFX
        ? std::max(64, static_cast<int>(std::lround(static_cast<double>(out_h) * _lastTitleScale)))
        : out_h;
    const char* fxLabel = _lastTitleUseMetalFX
        ? (_renderer.isUsingSpatialCascade() ? "MetalFX T+S" : "MetalFX")
        : "Native";
    std::ostringstream title;
    title << std::fixed << std::setprecision(1)
          << "Alchemist Metal Raytracer | " << _sceneName
          << " | [" << restirModeLabel(_lastTitleSettings.restir_mode) << "]"
          << " | Scale:" << pct << "% (" << render_w << "x" << render_h << "->" << out_w << "x" << out_h
          << ", " << fxLabel << ", " << upscaleModeLabel(_lastTitleSettings.upscale_mode) << ")"
          << " | " << _smoothedFps << " FPS (" << _smoothedMs << " ms, GPU " << gpu_ms << " ms)"
          << " | SPP:" << _lastTitleEffSpp << "/f (Accum:" << _accumSpp << ")"
          << " | DoF:" << (_lastTitleSettings.enable_dof ? "ON" : "OFF")
          << " Vol:" << (_lastTitleSettings.enable_volumes ? "ON" : "OFF")
          << " FovLOD:" << (_settings.enable_perceptual_foveation ? "ON" : "OFF")
          << " LowLat:" << (_settings.enable_low_latency_motion ? "ON" : "OFF")
          << " RT:" << analyticRTModeLabel(_settings.analytic_rt_mode)
          << " Den:" << denoiserModeLabel(_settings.denoiser_mode)
          << (_noclip ? " | [Noclip]" : "")
          << " | Pos(" << std::setprecision(2) << _cam.eye.x << ", " << _cam.eye.y << ", " << _cam.eye.z << ")";
    NSString* nsTitle = [NSString stringWithUTF8String:title.str().c_str()];
    dispatch_async(dispatch_get_main_queue(), ^{
        self.hostWindow.title = nsTitle;
    });
}

- (void)updateMaskForKeyEvent:(NSEvent*)event isDown:(bool)down {
    const unsigned short kc = event.keyCode;
    auto setBit = [&](uint32_t bit) {
        if (down) _keyMask |= bit;
        else _keyMask &= ~bit;
    };

    switch (kc) {
        case 13: setBit(KEY_W); break;
        case 1:  setBit(KEY_S); break;
        case 0:  setBit(KEY_A); break;
        case 2:  setBit(KEY_D); break;
        case 14: setBit(KEY_E); break;
        case 12: setBit(KEY_Q); break;
        case 49: setBit(KEY_SPACE); break;
        case 8:  setBit(KEY_C); break;
        case 123: setBit(KEY_LEFT); break;
        case 124: setBit(KEY_RIGHT); break;
        case 126: setBit(KEY_UP); break;
        case 125: setBit(KEY_DOWN); break;
        default: break;
    }

    if (event.modifierFlags & NSEventModifierFlagShift) {
        _keyMask |= KEY_SHIFT;
    } else {
        _keyMask &= ~KEY_SHIFT;
    }
}

- (void)flagsChanged:(NSEvent*)event {
    if (event.modifierFlags & NSEventModifierFlagShift) {
        _keyMask |= KEY_SHIFT;
    } else {
        _keyMask &= ~KEY_SHIFT;
    }
}

- (void)keyDown:(NSEvent*)event {
    [self updateMaskForKeyEvent:event isDown:true];
    if (event.isARepeat) return;

    const unsigned short kc = event.keyCode;
    if (kc == 53) { // Esc
        if (_mouseCaptured) {
            [self releaseMouseCapture];
        } else {
            [NSApp terminate:nil];
        }
        return;
    }

    if (kc == 49 && _gameMode) { // Spacebar jump in Game Mode
        _jumpQueued = true;
    }

    if (kc == 48) { // Tab toggles Game Mode <-> Free-Fly Mode
        if (!_gameMode && !_gameWorld.initialized) {
            _dynScene = GpuSceneUploader::packScene(_scene);
            _gameWorld.initFromExistingScene(_scene, _dynScene);
        }
        _gameMode = !_gameMode;
        _hudEnabled = _gameMode;
        if (_gameMode) {
            _gameWorld.player.feet_pos = glm::max(glm::vec3(-100.0f, 0.0f, -100.0f),
                                                  _cam.eye - glm::vec3(0.0f, _gameWorld.player.current_eye_height, 0.0f));
            _gameWorld.player.vel = glm::vec3(0.0f);
        }
        _renderer.setHudState(_gameWorld.buildHudUniforms(_renderer.width(), _renderer.height(), _hudEnabled, _cam));
        std::cout << "[Mode] " << (_gameMode ? "GAME MODE (Gravity + Collisions + HUD)" : "FREE-FLY MODE") << "\n";
        return;
    }

    NSString* chars = [event.charactersIgnoringModifiers lowercaseString];
    unichar ch = (chars && chars.length > 0) ? [chars characterAtIndex:0] : 0;
    if (ch == 0 && kc != 31 && kc != 45 && kc != 16 && kc != 34) return;

    if (ch == '\t') return;

    static const int kSppSteps[5] = {1, 2, 4, 8, 16};
    static const float kScaleSteps[6] = {0.25f, 0.34f, 0.50f, 0.67f, 0.75f, 1.00f};

    auto nearestScaleIndex = [&](float s) -> int {
        int best = 0;
        float best_diff = std::abs(s - kScaleSteps[0]);
        for (int i = 1; i < 6; ++i) {
            const float diff = std::abs(s - kScaleSteps[i]);
            if (diff < best_diff) {
                best_diff = diff;
                best = i;
            }
        }
        return best;
    };

    if (ch == '[') {
        int next_spp = kSppSteps[0];
        for (int s : kSppSteps) {
            if (s < _settings.spp_per_frame) next_spp = s;
        }
        _settings.spp_per_frame = next_spp;
        _frameIndex = 0u;
        _accumSpp = 0u;
    } else if (ch == ']') {
        int next_spp = kSppSteps[4];
        for (int i = 4; i >= 0; --i) {
            if (kSppSteps[i] > _settings.spp_per_frame) next_spp = kSppSteps[i];
        }
        _settings.spp_per_frame = next_spp;
        _frameIndex = 0u;
        _accumSpp = 0u;
    } else if (ch == 'u') {
        if (_settings.upscale_mode == UpscaleMode::DYNAMIC) _settings.upscale_mode = UpscaleMode::METALFX;
        else if (_settings.upscale_mode == UpscaleMode::METALFX) _settings.upscale_mode = UpscaleMode::OFF;
        else _settings.upscale_mode = UpscaleMode::DYNAMIC;
        _renderer.resetMetalFXHistory();
        _frameIndex = 0u;
        _accumSpp = 0u;
    } else if (ch == ',') {
        const int cur = nearestScaleIndex(_settings.render_scale);
        _settings.render_scale = kScaleSteps[std::max(0, cur - 1)];
        _governedScale = _settings.render_scale;
        _renderer.resetMetalFXHistory();
        _frameIndex = 0u;
        _accumSpp = 0u;
    } else if (ch == '.') {
        const int cur = nearestScaleIndex(_settings.render_scale);
        _settings.render_scale = kScaleSteps[std::min(5, cur + 1)];
        _governedScale = _settings.render_scale;
        _renderer.resetMetalFXHistory();
        _frameIndex = 0u;
        _accumSpp = 0u;
    } else if (ch == 'l') {
        _settings.enable_perceptual_foveation = !_settings.enable_perceptual_foveation;
        _frameIndex = 0u;
        _accumSpp = 0u;
        std::cout << "[FovLOD] " << (_settings.enable_perceptual_foveation ? "ON" : "OFF") << "\n";
    } else if (ch == 'm') {
        _settings.enable_low_latency_motion = !_settings.enable_low_latency_motion;
        if (!_settings.enable_low_latency_motion) {
            CAMetalLayer* metalLayer = (CAMetalLayer*)self.layer;
            if (metalLayer) metalLayer.displaySyncEnabled = YES;
        }
        std::cout << "[LowLat] " << (_settings.enable_low_latency_motion ? "ON" : "OFF") << "\n";
    } else if (ch == 'g') {
        _settings.restir_mode = (_settings.restir_mode == ReSTIRMode::FULL)
            ? ReSTIRMode::NAIVE1
            : ReSTIRMode::FULL;
        _renderer.resetTemporalHistory();
        _frameIndex = 0u;
        _accumSpp = 0u;
    } else if (ch == 'b') {
        static const ReSTIRMode kModes[5] = {
            ReSTIRMode::FULL,
            ReSTIRMode::TEMPORAL,
            ReSTIRMode::RIS,
            ReSTIRMode::NAIVE1,
            ReSTIRMode::OFF
        };
        int cur = 0;
        for (int i = 0; i < 5; ++i) {
            if (kModes[i] == _settings.restir_mode) { cur = i; break; }
        }
        _settings.restir_mode = kModes[(cur + 1) % 5];
        _renderer.resetTemporalHistory();
        _frameIndex = 0u;
        _accumSpp = 0u;
    } else if (ch == 'o' || kc == 31) {
        _settings.enable_dof = !_settings.enable_dof;
        _dofUserOverridden = true;
        if (_settings.enable_dof && _cam.aperture_radius <= 1e-5f) {
            _cam.aperture_radius = 0.028f;
            _cam.focal_distance = std::max(0.15f, _cam.focal_distance);
        }
        _renderer.resetMetalFXHistory();
        _renderer.resetTemporalHistory();
        _frameIndex = 0u;
        _accumSpp = 0u;
        _lastTitleUpdate = std::chrono::steady_clock::time_point{};
        if (_settings.enable_dof) {
            std::cout << "[DoF] ON (aperture=" << _cam.aperture_radius << ", focal=" << _cam.focal_distance << ")\n";
        } else {
            std::cout << "[DoF] OFF\n";
        }
    } else if (ch == 'f') {
        const Ray center_ray = _cam.centerRay();
        Hit h = _scene.intersect(center_ray, EPSILON, INF);
        float dyn_dist = INF;
        const bool dyn_hit = _gameWorld.initialized && _gameWorld.raycastWorld(center_ray, dyn_dist);
        float best_t = INF;
        if (h.hit) best_t = std::min(best_t, h.distance);
        if (dyn_hit) best_t = std::min(best_t, dyn_dist);
        if (best_t < INF) {
            _cam.focal_distance = std::max(0.15f, best_t);
            _settings.enable_dof = true;
            _cam.aperture_radius = std::max(_cam.aperture_radius, 0.025f);
            _renderer.resetMetalFXHistory();
            _renderer.resetTemporalHistory();
            _frameIndex = 0u;
            _accumSpp = 0u;
            _lastTitleUpdate = std::chrono::steady_clock::time_point{};
            std::cout << "[Autofocus] focal_distance = " << _cam.focal_distance << "\n";
        }
    } else if (ch == '-') {
        const float cur = (_cam.aperture_radius > 1e-5f) ? _cam.aperture_radius : 0.028f;
        _cam.aperture_radius = std::clamp(cur * 0.75f, 0.004f, 0.12f);
        _cam.focal_distance = std::max(0.15f, _cam.focal_distance);
        _settings.enable_dof = true;
        _dofUserOverridden = true;
        _renderer.resetMetalFXHistory();
        _renderer.resetTemporalHistory();
        _frameIndex = 0u;
        _accumSpp = 0u;
        _lastTitleUpdate = std::chrono::steady_clock::time_point{};
        std::cout << "[DoF] aperture = " << _cam.aperture_radius << "\n";
    } else if (ch == '=' || ch == '+') {
        const float cur = (_cam.aperture_radius > 1e-5f) ? _cam.aperture_radius : 0.028f;
        _cam.aperture_radius = std::clamp(cur * 1.33f, 0.004f, 0.12f);
        _cam.focal_distance = std::max(0.15f, _cam.focal_distance);
        _settings.enable_dof = true;
        _dofUserOverridden = true;
        _renderer.resetMetalFXHistory();
        _renderer.resetTemporalHistory();
        _frameIndex = 0u;
        _accumSpp = 0u;
        _lastTitleUpdate = std::chrono::steady_clock::time_point{};
        std::cout << "[DoF] aperture = " << _cam.aperture_radius << "\n";
    } else if (ch == 'v') {
        _settings.enable_volumes = !_settings.enable_volumes;
        _frameIndex = 0u;
        _accumSpp = 0u;
    } else if (ch == 't') {
        _settings.enable_accumulation = !_settings.enable_accumulation;
        _frameIndex = 0u;
        _accumSpp = 0u;
    } else if (ch == 'r') {
        if (_gameWorld.is_arena || _gameMode) {
            _gameWorld.resetGame(_cam);
        } else {
            _cam = _initialCam;
        }
        _cam.setAspect(_renderer.width(), _renderer.height());
        _renderer.resetTemporalHistory();
        _renderer.resetMetalFXHistory();
        _motionSettleRemaining = 0;
        _frameIndex = 0u;
        _accumSpp = 0u;
    } else if (ch == 'x') {
        if (_gameWorld.initialized) {
            _gameWorld.fireBlaster(_cam);
        }
    } else if (ch == 'e' && _gameMode) {
        if (_gameWorld.initialized) {
            _gameWorld.toggleTelekinesis(_cam);
        }
    } else if (ch == 'k') {
        if (_gameWorld.is_arena) {
            _gameWorld.spawnOrbShower();
        }
    } else if (ch == 'h') {
        _hudEnabled = !_hudEnabled;
        _renderer.setHudState(_gameWorld.buildHudUniforms(_renderer.width(), _renderer.height(), _hudEnabled, _cam));
        std::cout << "[HUD] " << (_hudEnabled ? "ON" : "OFF") << "\n";
    } else if (ch == 'y' || kc == 16) {
        if (_settings.analytic_rt_mode == AnalyticRTMode::AUTO) _settings.analytic_rt_mode = AnalyticRTMode::ON;
        else if (_settings.analytic_rt_mode == AnalyticRTMode::ON) _settings.analytic_rt_mode = AnalyticRTMode::OFF;
        else _settings.analytic_rt_mode = AnalyticRTMode::AUTO;
        _renderer.resetMetalFXHistory();
        _renderer.resetTemporalHistory();
        _frameIndex = 0u;
        _accumSpp = 0u;
        _lastTitleSettings = _settings;
        _lastTitleUpdate = std::chrono::steady_clock::time_point{};
        [self updateWindowTitle];
        std::cout << "[AnalyticRT] " << analyticRTModeLabel(_settings.analytic_rt_mode) << "\n";
    } else if (ch == 'i' || kc == 34) {
        if (_settings.denoiser_mode == DenoiserMode::AUTO) _settings.denoiser_mode = DenoiserMode::METALFX;
        else if (_settings.denoiser_mode == DenoiserMode::METALFX) _settings.denoiser_mode = DenoiserMode::NEURAL;
        else if (_settings.denoiser_mode == DenoiserMode::NEURAL) _settings.denoiser_mode = DenoiserMode::BOTH;
        else if (_settings.denoiser_mode == DenoiserMode::BOTH) _settings.denoiser_mode = DenoiserMode::OFF;
        else _settings.denoiser_mode = DenoiserMode::AUTO;
        _renderer.resetMetalFXHistory();
        _renderer.resetTemporalHistory();
        _frameIndex = 0u;
        _accumSpp = 0u;
        _lastTitleSettings = _settings;
        _lastTitleUpdate = std::chrono::steady_clock::time_point{};
        [self updateWindowTitle];
        std::cout << "[Denoiser] " << denoiserModeLabel(_settings.denoiser_mode) << "\n";
    } else if (ch == 'n' || kc == 45) {
        _noclip = !_noclip;
        if (!_noclip && _gameMode && _gameWorld.initialized) {
            _gameWorld.player.feet_pos = glm::vec3(
                _cam.eye.x,
                std::max(_gameWorld.ground_y, _cam.eye.y - _gameWorld.player.current_eye_height),
                _cam.eye.z
            );
            _gameWorld.player.vel = glm::vec3(0.0f);
        }
        std::cout << "[Collision] Noclip: " << (_noclip ? "ON" : "OFF") << "\n";
        _lastTitleUpdate = std::chrono::steady_clock::time_point{};
        [self updateWindowTitle];
    } else if (ch == 'p') {
        if (_renderer.savePNG("renders/gpu_capture.png")) {
            std::cout << "[Capture] Saved renders/gpu_capture.png\n";
        } else {
            std::cerr << "[Capture] Failed to save renders/gpu_capture.png\n";
        }
    } else if (ch >= '1' && ch <= '9') {
        static const char* kScenes[9] = {
            "hero",
            "comp_caustic",
            "comp_perlin",
            "comp_glossy",
            "comp_media",
            "comp_env",
            "comp_normal_detail",
            "restir_sanctum",
            "alchemist_game"
        };
        const int idx = static_cast<int>(ch - '1');
        [self loadSceneByName:kScenes[idx] width:_renderer.width() height:_renderer.height()];
    }
}

- (void)keyUp:(NSEvent*)event {
    [self updateMaskForKeyEvent:event isDown:false];
}

- (void)queueMouseLookDeltaX:(CGFloat)dx deltaY:(CGFloat)dy {
    const float sens = 0.0035f;
    _pendingYawDelta += static_cast<float>(dx) * sens;
    _pendingPitchDelta -= static_cast<float>(dy) * sens;
    _motionSettleRemaining = 6;
}

- (void)updateGazeFromEvent:(NSEvent*)event {
    if (_mouseCaptured) {
        _settings.gaze_uv = glm::vec2(0.5f, 0.5f);
        return;
    }
    NSPoint pt = [self convertPoint:[event locationInWindow] fromView:nil];
    NSSize sz = self.bounds.size;
    if (sz.width > 1.0 && sz.height > 1.0) {
        float gx = std::clamp(static_cast<float>(pt.x / sz.width), 0.05f, 0.95f);
        float gy = std::clamp(1.0f - static_cast<float>(pt.y / sz.height), 0.05f, 0.95f);
        _settings.gaze_uv = glm::vec2(gx, gy);
    }
}

- (void)mouseDown:(NSEvent*)event {
    _leftDragging = true;
    [self updateGazeFromEvent:event];
    if (_mouseCaptured && _gameMode && _gameWorld.initialized) {
        _gameWorld.fireBlaster(_cam);
    }
}

- (void)mouseUp:(NSEvent*)event {
    (void)event;
    _leftDragging = false;
}

- (void)mouseDragged:(NSEvent*)event {
    [self updateGazeFromEvent:event];
    if (_leftDragging || _mouseCaptured) {
        [self queueMouseLookDeltaX:event.deltaX deltaY:event.deltaY];
    }
}

- (void)mouseMoved:(NSEvent*)event {
    [self updateGazeFromEvent:event];
    if (_mouseCaptured) {
        [self queueMouseLookDeltaX:event.deltaX deltaY:event.deltaY];
    }
}

- (void)rightMouseDown:(NSEvent*)event {
    (void)event;
    if (_mouseCaptured) {
        [self releaseMouseCapture];
    } else {
        _mouseCaptured = true;
        _settings.gaze_uv = glm::vec2(0.5f, 0.5f);
        CGAssociateMouseAndMouseCursorPosition(false);
        [NSCursor hide];
    }
}

@end

// ============================================================================
// Cocoa App Delegate
// ============================================================================
@interface RaytracerAppDelegate : NSObject <NSApplicationDelegate, NSWindowDelegate>
@property (nonatomic, strong) NSWindow* window;
@property (nonatomic, strong) RaytracerView* view;
@property (nonatomic, assign) AppOptions options;
@end

@implementation RaytracerAppDelegate

- (void)applicationDidFinishLaunching:(NSNotification*)notification {
    (void)notification;

    id<MTLDevice> device = MTLCreateSystemDefaultDevice();
    if (!device) {
        NSArray<id<MTLDevice>>* devs = MTLCopyAllDevices();
        for (id<MTLDevice> d in devs) {
            if (!d.isLowPower && !d.isRemovable) {
                device = d;
                break;
            }
        }
        if (!device && devs.count > 0) {
            device = devs[0];
        }
    }
    if (!device) {
        std::cerr << "[Fatal] No Metal GPU device available.\n";
        [NSApp terminate:nil];
        return;
    }

    NSMenu* menubar = [[NSMenu alloc] init];
    NSMenuItem* appMenuItem = [[NSMenuItem alloc] init];
    [menubar addItem:appMenuItem];
    [NSApp setMainMenu:menubar];

    NSMenu* appMenu = [[NSMenu alloc] init];
    NSMenuItem* quitItem = [[NSMenuItem alloc] initWithTitle:@"Quit Metal Raytracer"
                                                      action:@selector(terminate:)
                                               keyEquivalent:@"q"];
    [appMenu addItem:quitItem];
    [appMenuItem setSubmenu:appMenu];

    const NSRect rect = NSMakeRect(0, 0, _options.width, _options.height);
    const NSWindowStyleMask style =
        NSWindowStyleMaskTitled | NSWindowStyleMaskClosable |
        NSWindowStyleMaskMiniaturizable | NSWindowStyleMaskResizable;

    _window = [[NSWindow alloc] initWithContentRect:rect
                                          styleMask:style
                                            backing:NSBackingStoreBuffered
                                              defer:NO];
    _window.title = @"Alchemist Metal Raytracer (Initializing...)";
    _window.delegate = self;
    _window.acceptsMouseMovedEvents = YES;

    _view = [[RaytracerView alloc] initWithFrame:rect device:device initialOpts:_options];
    if (!_view) {
        [NSApp terminate:nil];
        return;
    }
    _view.hostWindow = _window;
    _window.contentView = _view;
    [_window center];
    [_window makeKeyAndOrderFront:nil];
    [_window makeFirstResponder:_view];
    [NSApp activateIgnoringOtherApps:YES];

    std::cout << "\n[Interactive Controls]\n"
              << "  WASD / QE / Space / C : Fly camera (Shift = 3x sprint)\n"
              << "  Left-Drag / Arrows    : Look around (Right-Click = capture mouse, Esc = uncapture/quit)\n"
              << "  U / , / .             : Cycle Upscale (DYNAMIC / MetalFX / OFF) / Scale (0.25, 0.34, 0.50, 0.67, 0.75, 1.00)\n"
              << "  G / B                 : Toggle FULL ST ReSTIR <-> Naive 1-Light / Cycle all 5 ReSTIR modes\n"
              << "  [ / ]                 : Decrease / Increase SPP per frame (1, 2, 4, 8, 16)\n"
              << "  O / F / - / =         : Toggle DoF / Autofocus center pixel / Aperture radius -/+\n"
              << "  V / T / R             : Toggle Volumes / Progressive Accum / Reset camera/wave\n"
              << "  L / M / Y / I         : Toggle FovLOD / LowLat / Cycle AnalyticRT / Cycle Denoiser\n"
              << "  Tab / N / X / E / K / H: Toggle Game Mode / Noclip / Blaster / Telekinesis / Orbs / HUD\n"
              << "  Left-Click (captured) : Fire Arcane Plasma Blaster (or throw grabbed object)\n"
              << "  1..9                  : Switch scenes (1:hero .. 8:restir_sanctum, 9:alchemist_game)\n"
              << "  P                     : Save PNG to renders/gpu_capture.png\n\n";
}

- (void)windowDidResignKey:(NSNotification*)notification {
    (void)notification;
    [_view resetInputState];
}

- (void)windowWillClose:(NSNotification*)notification {
    (void)notification;
    [_view releaseMouseCapture];
    [NSApp terminate:nil];
}

- (BOOL)applicationShouldTerminateAfterLastWindowClosed:(NSApplication*)sender {
    (void)sender;
    return YES;
}

@end

// ============================================================================
// Entry Point
// ============================================================================
int main(int argc, const char** argv) {
    AppOptions opts;
    if (!parseArgs(argc, argv, opts)) {
        printUsage(argv[0]);
        return 1;
    }

    if (opts.test_physics) {
        return GamePhysics::GameWorld::runSelfTests() ? 0 : 1;
    }

    if (opts.headless) {
        @autoreleasepool {
            MetalRenderer renderer;
            std::string err;
            if (!renderer.initialize(err)) {
                std::cerr << "[Fatal] " << err << "\n";
                return 1;
            }

            GamePhysics::GameWorld sim_world;
            GPUSceneData dyn_scene;
            const bool is_game_sim = opts.game_sim || (opts.scene_name == "alchemist_game");
            Scene scene = buildAndPrepareScene(
                opts.scene_name, opts.width, opts.height, opts.depth,
                is_game_sim ? &sim_world : nullptr
            );
            renderer.uploadScene(scene);
            renderer.resize(opts.width, opts.height);

            if (is_game_sim) {
                dyn_scene = GpuSceneUploader::packScene(scene);
                sim_world.bindSceneMappings(dyn_scene);
            }

            CameraState cam = CameraState::fromCamera(scene.camera);
            cam.setAspect(opts.width, opts.height);

            RenderSettings settings;
            settings.spp_per_frame = opts.spp;
            settings.max_depth = opts.depth;
            settings.enable_dof = opts.has_dof_override ? opts.enable_dof : (cam.aperture_radius > 1e-5f);
            if (settings.enable_dof && cam.aperture_radius <= 1e-5f) {
                cam.aperture_radius = 0.028f;
                cam.focal_distance = std::max(0.15f, cam.focal_distance);
            }
            settings.enable_volumes = true;
            settings.enable_accumulation = !opts.no_accum;
            settings.restir_mode = opts.restir_mode;
            settings.upscale_mode = opts.upscale_mode;
            settings.render_scale = opts.render_scale;
            settings.enable_perceptual_foveation = opts.enable_perceptual;
            settings.enable_low_latency_motion = opts.enable_low_latency;
            settings.analytic_rt_mode = opts.analytic_rt_mode;
            settings.denoiser_mode = opts.denoiser_mode;
            settings.in_motion = opts.motion_sim || opts.game_sim;

            std::function<void(uint32_t, double, CameraState&, RenderSettings&)> step_cb;
            if (is_game_sim) {
                step_cb = [&](uint32_t frame_idx, double dt, CameraState& c, RenderSettings& rs) {
                    const float t = static_cast<float>(frame_idx) * static_cast<float>(dt);
                    const glm::vec3 fwd_xz = glm::normalize(glm::vec3(c.forward.x, 0.0f, c.forward.z));
                    const glm::vec3 right_xz = glm::normalize(glm::vec3(c.right.x, 0.0f, c.right.z));
                    const glm::vec3 wish = fwd_xz * (0.4f * std::sin(t * 1.4f)) + right_xz * std::cos(t * 0.9f);
                    const bool jump = (frame_idx % 45u == 10u);
                    if (frame_idx == 12u) sim_world.spawnOrbShower();

                    sim_world.step(static_cast<float>(dt), true, wish, jump, false, false, c, opts.game_sim);
                    sim_world.syncToGPUScene(dyn_scene);
                    renderer.updateDynamicScene(dyn_scene);
                    renderer.setHudState(sim_world.buildHudUniforms(opts.width, opts.height, true, c));
                    rs.in_motion = true;
                };
            }

            double avg_gpu_ms = 0.0;
            double avg_latency_ms = 0.0;
            const double wall_sec = renderer.renderHeadless(
                opts.frames, cam, settings, avg_gpu_ms, &avg_latency_ms, step_cb
            );
            const double wall_ms_per_frame = (wall_sec * 1000.0) / static_cast<double>(opts.frames);
            const double gpu_fps = (avg_gpu_ms > 0.0) ? (1000.0 / avg_gpu_ms) : 0.0;
            const double wall_fps = (wall_sec > 0.0) ? (static_cast<double>(opts.frames) / wall_sec) : 0.0;
            const uint64_t total_spp = settings.enable_accumulation
                ? (static_cast<uint64_t>(opts.frames) * static_cast<uint64_t>(opts.spp))
                : static_cast<uint64_t>(opts.spp);

            const bool hl_metalfx = renderer.supportsMetalFX() &&
                                    (settings.restir_mode != ReSTIRMode::OFF) &&
                                    ((settings.upscale_mode == UpscaleMode::METALFX) ||
                                     (settings.in_motion && settings.upscale_mode == UpscaleMode::DYNAMIC));
            const float hl_scale = hl_metalfx ? std::clamp(settings.render_scale, 0.25f, 1.0f) : 1.0f;
            const int hl_render_w = hl_metalfx
                ? std::max(64, static_cast<int>(std::lround(static_cast<double>(opts.width) * hl_scale)))
                : opts.width;
            const int hl_render_h = hl_metalfx
                ? std::max(64, static_cast<int>(std::lround(static_cast<double>(opts.height) * hl_scale)))
                : opts.height;
            const char* hl_upscale_str = hl_metalfx
                ? (renderer.isUsingSpatialCascade() ? "MetalFX T+S" : "MetalFX")
                : upscaleModeLabel(settings.upscale_mode);

            std::cout << std::fixed << std::setprecision(2)
                      << "[Headless Benchmark] scene=" << opts.scene_name
                      << " restir=" << restirModeLabel(settings.restir_mode)
                      << " upscale=" << hl_upscale_str
                      << " scale=" << hl_scale
                      << " accum=" << (settings.enable_accumulation ? "on" : "off")
                      << " motion=" << (opts.game_sim ? "game-sim" : (settings.in_motion ? "sim" : "static"))
                      << " FovLOD=" << (settings.enable_perceptual_foveation ? "ON" : "OFF")
                      << " LowLat=" << (settings.enable_low_latency_motion ? "ON" : "OFF")
                      << " res=" << hl_render_w << "x" << hl_render_h << "->" << opts.width << "x" << opts.height
                      << " spp/frame=" << opts.spp
                      << " frames=" << opts.frames
                      << " displayed_spp=" << total_spp
                      << " depth=" << opts.depth << "\n"
                      << "  Avg GPU kernel time       : " << avg_gpu_ms << " ms/frame (" << gpu_fps << " GPU FPS)\n"
                      << "  Avg input-to-done latency : " << avg_latency_ms << " ms\n"
                      << "  Total wall time           : " << wall_sec << " s (" << wall_ms_per_frame
                      << " ms/frame, " << wall_fps << " FPS)\n";
            if (is_game_sim) {
                std::cout << "  [Game Sim Stats] shots=" << sim_world.player.shots_fired
                          << " hits=" << sim_world.player.target_hits
                          << " score=" << sim_world.player.score
                          << " wave=" << sim_world.player.wave
                          << " hp=" << sim_world.player.health << "\n";
            }

            if (!renderer.savePNG(opts.output_path)) {
                std::cerr << "[Error] Failed to write PNG: " << opts.output_path << "\n";
                return 1;
            }
            std::cout << "[Output] Saved " << opts.output_path << "\n";
            return 0;
        }
    }

    @autoreleasepool {
        [NSApplication sharedApplication];
        [NSApp setActivationPolicy:NSApplicationActivationPolicyRegular];
        RaytracerAppDelegate* delegate = [[RaytracerAppDelegate alloc] init];
        delegate.options = opts;
        [NSApp setDelegate:delegate];
        [NSApp run];
    }
    return 0;
}
