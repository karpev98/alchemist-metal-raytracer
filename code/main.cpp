#include "Scenes.h"
#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <string>

static bool endsWithIgnoreCase(const std::string& s, const std::string& suffix) {
    if (s.size() < suffix.size()) return false;
    size_t off = s.size() - suffix.size();
    for (size_t i = 0; i < suffix.size(); ++i) {
        if (std::tolower(static_cast<unsigned char>(s[off + i])) !=
            std::tolower(static_cast<unsigned char>(suffix[i]))) {
            return false;
        }
    }
    return true;
}

static void printUsage(const char* prog) {
    std::cout << "Usage: " << prog << " [options | output_path]\n"
              << "Options:\n"
              << "  --scene <name>       Scene name (hero, sanity_normal_off, sanity_normal_flat,\n"
              << "                       sanity_normal_bump, comp_normal_detail, comp_stochastic,\n"
              << "                       comp_glossy, comp_env, comp_caustic, comp_media, comp_perlin)\n"
              << "  --width <int>        Image width\n"
              << "  --height <int>       Image height\n"
              << "  --spp <int>          Samples per pixel (default: 64)\n"
              << "  --depth <int>        Max ray recursion depth (default: 7)\n"
              << "  --threads <int>      Worker thread count (0 = auto)\n"
              << "  --photons <int>      Photons per caustic target (default: 600000)\n"
              << "  --exposure <float>   Tone map exposure (default: 1.0)\n"
              << "  --tonemap <mode>     aces | reinhard | none (default: aces)\n"
              << "  --output <path>      Output image (.png or .ppm)\n"
              << "  --ppm <path>         Optional secondary PPM output path\n"
              << "  --no-adaptive        Disable Welford adaptive sampling\n"
              << "  --adaptive-tol <f>   Adaptive sampling tolerance (default: 0.012)\n"
              << "  --quiet              Disable progress output\n";
}

int main(int argc, const char* argv[]) {
    std::string scene_name = "hero";
    int width = -1;
    int height = -1;
    int spp = 64;
    int max_depth = 7;
    int threads = 0;
    size_t photons = 600000;
    float exposure = 1.0f;
    ToneMapMode tone_map = ToneMapMode::ACES;
    std::string output_path = "./result.ppm";
    std::string secondary_ppm;
    bool show_progress = true;
    bool adaptive_sampling = true;
    float adaptive_tol = 0.012f;

    if (argc == 2 && argv[1][0] != '-') {
        output_path = argv[1];
    } else {
        for (int i = 1; i < argc; ++i) {
            std::string arg = argv[i];
            auto nextVal = [&](const char* flag) -> std::string {
                if (i + 1 >= argc) {
                    std::cerr << "Missing value after " << flag << "\n";
                    std::exit(1);
                }
                return argv[++i];
            };

            if (arg == "--help" || arg == "-h") {
                printUsage(argv[0]);
                return 0;
            } else if (arg == "--scene") {
                scene_name = nextVal("--scene");
            } else if (arg == "--width") {
                width = std::stoi(nextVal("--width"));
            } else if (arg == "--height") {
                height = std::stoi(nextVal("--height"));
            } else if (arg == "--spp") {
                spp = std::stoi(nextVal("--spp"));
            } else if (arg == "--depth") {
                max_depth = std::stoi(nextVal("--depth"));
            } else if (arg == "--threads") {
                threads = std::stoi(nextVal("--threads"));
            } else if (arg == "--photons") {
                photons = static_cast<size_t>(std::stoull(nextVal("--photons")));
            } else if (arg == "--exposure") {
                exposure = std::stof(nextVal("--exposure"));
            } else if (arg == "--tonemap") {
                std::string tm = nextVal("--tonemap");
                if (tm == "aces") tone_map = ToneMapMode::ACES;
                else if (tm == "reinhard") tone_map = ToneMapMode::REINHARD;
                else if (tm == "none") tone_map = ToneMapMode::NONE_CLAMP;
                else {
                    std::cerr << "Unknown tonemap mode: " << tm << "\n";
                    return 1;
                }
            } else if (arg == "--output" || arg == "-o") {
                output_path = nextVal("--output");
            } else if (arg == "--ppm") {
                secondary_ppm = nextVal("--ppm");
            } else if (arg == "--no-adaptive") {
                adaptive_sampling = false;
            } else if (arg == "--adaptive-tol") {
                adaptive_tol = std::stof(nextVal("--adaptive-tol"));
            } else if (arg == "--quiet") {
                show_progress = false;
            } else {
                std::cerr << "Unknown argument: " << arg << "\n";
                printUsage(argv[0]);
                return 1;
            }
        }
    }

    if (width <= 0 || height <= 0) {
        if (scene_name == "hero") {
            width = (width > 0) ? width : 1920;
            height = (height > 0) ? height : 1080;
        } else {
            width = (width > 0) ? width : 1280;
            height = (height > 0) ? height : 720;
        }
    }

    RenderConfig cfg;
    cfg.width = width;
    cfg.height = height;
    cfg.spp = std::max(1, spp);
    cfg.max_depth = std::max(1, max_depth);
    cfg.num_threads = threads;
    cfg.photons_per_target = photons;
    cfg.tone_map = tone_map;
    cfg.exposure = exposure;
    cfg.show_progress = show_progress;
    cfg.adaptive_sampling = adaptive_sampling;
    cfg.adaptive_tolerance = adaptive_tol;

    uint32_t actual_threads = resolveThreadCount(cfg.num_threads);
    std::cout << "=== Alchemist Raytracer ===\n"
              << "Scene: " << scene_name << " | Resolution: " << cfg.width << "x" << cfg.height
              << " | SPP: " << cfg.spp << (cfg.adaptive_sampling && cfg.spp >= 32 ? " (adaptive)" : " (fixed)")
              << " | Threads: " << actual_threads << "\n";

    WallTimer total_timer;
    WallTimer accel_timer;
    Scene scene = Scenes::buildSceneByName(scene_name, cfg.width, cfg.height);
    scene.buildAcceleration(cfg);
    double accel_sec = accel_timer.elapsedSeconds();

    if (scene.enable_photons) {
        std::cout << "BVH + Photon pass (" << scene.photon_map.storedPhotonCount()
                  << " stored floor photons) built in " << accel_sec << " s\n";
    } else {
        std::cout << "BVH acceleration built in " << accel_sec << " s\n";
    }

    WallTimer render_timer;
    Renderer renderer;
    uint64_t total_samples = 0;
    Image img = renderer.render(scene, cfg, &total_samples);
    double render_sec = render_timer.elapsedSeconds();
    double total_sec = total_timer.elapsedSeconds();

    double avg_spp = static_cast<double>(total_samples) / (static_cast<double>(cfg.width) * cfg.height);
    std::cout << "Rendered in " << render_sec << " s wall-clock (avg "
              << avg_spp << " SPP, "
              << (static_cast<double>(total_samples) / std::max(1e-6, render_sec) / 1e6)
              << " M primary rays/s, total " << total_sec << " s)\n";

    std::filesystem::path out_p(output_path);
    if (out_p.has_parent_path()) {
        std::filesystem::create_directories(out_p.parent_path());
    }

    if (endsWithIgnoreCase(output_path, ".png")) {
        if (!img.writePNG(output_path.c_str())) {
            std::cerr << "Failed to write PNG: " << output_path << "\n";
            return 1;
        }
    } else {
        img.writeImage(output_path.c_str());
    }
    std::cout << "Wrote " << output_path << "\n";

    if (!secondary_ppm.empty()) {
        std::filesystem::path ppm_p(secondary_ppm);
        if (ppm_p.has_parent_path()) {
            std::filesystem::create_directories(ppm_p.parent_path());
        }
        img.writeImage(secondary_ppm.c_str());
        std::cout << "Wrote " << secondary_ppm << "\n";
    }

    return 0;
}
