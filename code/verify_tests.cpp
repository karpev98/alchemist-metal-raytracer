#include "Scenes.h"
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <string>
#include <vector>

static int g_failures = 0;

static void check(bool cond, const std::string& label) {
    if (cond) {
        std::cout << "  [PASS] " << label << "\n";
    } else {
        std::cerr << "  [FAIL] " << label << "\n";
        ++g_failures;
    }
}

static void testBVHEquivalenceAndSpeedup() {
    std::cout << "\n[Test 1] SAH BVH vs Brute-Force Equivalence & Speedup\n";
    auto mesh_data = MeshData::loadOBJ("assets/meshes/stanford_bunny.obj", true);
    if (!mesh_data || mesh_data->triangles.empty()) {
        mesh_data = MeshData::loadOBJ("assets/meshes/alchemist_goblet.obj", true);
    }
    check(mesh_data && mesh_data->triangles.size() > 500,
          "Loaded high-poly mesh (" +
              std::to_string(mesh_data ? mesh_data->triangles.size() : 0) + " tris)");
    if (!mesh_data) return;

    Material mat;
    Mesh mesh(mesh_data, mat);
    AABB b = mesh_data->local_bounds;
    glm::vec3 center = b.centroid();
    float radius = 0.75f * glm::length(b.max_pt - b.min_pt);

    const int N_RAYS = 10000;
    std::vector<Ray> rays;
    rays.reserve(N_RAYS);
    RNG rng(1337ULL);
    for (int i = 0; i < N_RAYS; ++i) {
        glm::vec3 p_src = center + rng.randomUnitVector() * radius * 1.4f;
        glm::vec3 p_tgt = center + glm::vec3(
            rng.uniformRange(-0.5f, 0.5f) * (b.max_pt.x - b.min_pt.x),
            rng.uniformRange(-0.5f, 0.5f) * (b.max_pt.y - b.min_pt.y),
            rng.uniformRange(-0.5f, 0.5f) * (b.max_pt.z - b.min_pt.z)
        );
        rays.emplace_back(p_src, glm::normalize(p_tgt - p_src));
    }

    std::vector<Hit> bvh_hits(N_RAYS);
    std::vector<Hit> bf_hits(N_RAYS);

    WallTimer t_bvh;
    for (int i = 0; i < N_RAYS; ++i) {
        bvh_hits[i] = mesh.intersect(rays[i], EPSILON, INF);
    }
    double sec_bvh = t_bvh.elapsedSeconds();

    WallTimer t_bf;
    for (int i = 0; i < N_RAYS; ++i) {
        bf_hits[i] = mesh_data->intersectBruteForce(rays[i], EPSILON, INF, &mat);
    }
    double sec_bf = t_bf.elapsedSeconds();

    int mismatches = 0;
    for (int i = 0; i < N_RAYS; ++i) {
        if (bvh_hits[i].hit != bf_hits[i].hit) {
            ++mismatches;
        } else if (bvh_hits[i].hit) {
            if (std::abs(bvh_hits[i].distance - bf_hits[i].distance) > 1e-4f) {
                ++mismatches;
            }
        }
    }
    double speedup = sec_bf / std::max(1e-6, sec_bvh);
    std::cout << "  BVH: " << sec_bvh << " s | Brute-force: " << sec_bf
              << " s | Speedup: " << speedup << "x\n";
    check(mismatches == 0, "10,000 rays BVH vs brute-force 0 mismatches (found " +
                               std::to_string(mismatches) + ")");
    check(speedup > 5.0, "SAH BVH speedup > 5x");

    // Verify intersectAny consistency
    int any_mismatches = 0;
    for (int i = 0; i < 2000; ++i) {
        bool any_bvh = mesh.intersectAny(rays[i], EPSILON, 1.5f);
        bool expected = bvh_hits[i].hit && bvh_hits[i].distance <= 1.5f;
        if (any_bvh != expected) ++any_mismatches;
    }
    check(any_mismatches == 0, "intersectAny 0 mismatches against closest hit");
}

static void testMultithreadedDeterminism() {
    std::cout << "\n[Test 2] 1-Thread vs Multi-Thread Bit-Identical Determinism & Speedup\n";
    RenderConfig cfg;
    cfg.width = 256;
    cfg.height = 144;
    cfg.spp = 64;
    cfg.max_depth = 6;
    cfg.show_progress = false;
    cfg.adaptive_sampling = true;

    Scene scene = Scenes::buildCompStochastic(cfg.width, cfg.height);
    scene.buildAcceleration(cfg);
    Renderer renderer;

    cfg.num_threads = 1;
    uint64_t samples_1 = 0;
    WallTimer t1;
    Image img1 = renderer.render(scene, cfg, &samples_1);
    double sec1 = t1.elapsedSeconds();

    int multi = static_cast<int>(resolveThreadCount(0));
    cfg.num_threads = multi;
    uint64_t samples_N = 0;
    WallTimer tN;
    Image imgN = renderer.render(scene, cfg, &samples_N);
    double secN = tN.elapsedSeconds();

    int diff_pixels = 0;
    for (int y = 0; y < cfg.height; ++y) {
        for (int x = 0; x < cfg.width; ++x) {
            glm::vec3 a = img1.getLinearPixel(x, y);
            glm::vec3 b = imgN.getLinearPixel(x, y);
            if (a.x != b.x || a.y != b.y || a.z != b.z) {
                ++diff_pixels;
            }
        }
    }

    double speedup = sec1 / std::max(1e-6, secN);
    std::cout << "  1 thread: " << sec1 << " s | " << multi << " threads: " << secN
              << " s | Speedup: " << speedup << "x | Samples: " << samples_1 << "\n";
    check(diff_pixels == 0 && samples_1 == samples_N,
          "Bit-identical linear buffer & adaptive sample count across 1 vs " +
              std::to_string(multi) + " threads");
    if (multi > 1) {
        check(speedup > 1.5, "Multi-core speedup > 1.5x");
    }
}

static void testNormalMappingSanityChecks() {
    std::cout << "\n[Test 3] Normal Mapping Sanity Checks 1 (flat) & 2 (raised bump)\n";
    RenderConfig cfg;
    cfg.width = 256;
    cfg.height = 256;
    cfg.spp = 1;
    cfg.max_depth = 3;
    cfg.show_progress = false;

    Renderer renderer;

    // Check 1: off vs flat_normal.png
    Scene s_off = Scenes::buildSanityNormalScene(0, cfg.width, cfg.height);
    s_off.buildAcceleration(cfg);
    Image img_off = renderer.render(s_off, cfg);

    Scene s_flat = Scenes::buildSanityNormalScene(1, cfg.width, cfg.height);
    s_flat.buildAcceleration(cfg);
    Image img_flat = renderer.render(s_flat, cfg);

    double sq_err = 0.0;
    int count = cfg.width * cfg.height;
    for (int y = 0; y < cfg.height; ++y) {
        for (int x = 0; x < cfg.width; ++x) {
            glm::vec3 c0 = img_off.getDisplayPixel01(x, y) * 255.0f;
            glm::vec3 c1 = img_flat.getDisplayPixel01(x, y) * 255.0f;
            glm::vec3 d = c0 - c1;
            sq_err += (d.x * d.x + d.y * d.y + d.z * d.z) / 3.0;
        }
    }
    double rms = std::sqrt(sq_err / count);
    std::cout << "  Flat normal vs Off RMS error: " << rms << " / 255\n";
    check(rms < 1.5, "Sanity Check 1: flat_normal.png matches unmapped (< 1.5/255 RMS)");

    // Check 2: single_bump_normal.png raised dome orientation
    Scene s_bump = Scenes::buildSanityNormalScene(2, cfg.width, cfg.height);
    s_bump.buildAcceleration(cfg);
    Image img_bump = renderer.render(s_bump, cfg);

    auto avgLum = [&](int x0, int y0, int x1, int y1) {
        double sum = 0.0;
        int n = 0;
        for (int y = y0; y < y1; ++y) {
            for (int x = x0; x < x1; ++x) {
                glm::vec3 c = img_bump.getLinearPixel(x, y);
                sum += 0.2126 * c.r + 0.7152 * c.g + 0.0722 * c.b;
                ++n;
            }
        }
        return sum / std::max(1, n);
    };

    // Quad spans [-1,1]^2; camera at z=2.2 with 45deg FOV -> quad fills most of center.
    // Light is at (+2.2, +2.2, +2.4) => upper-right of bump should be brightest, lower-left darkest.
    // Note py=0 is top (+Y), px=width-1 is right (+X).
    double lum_tr = avgLum(142, 92, 162, 112);   // upper-right of center (128,128)
    double lum_bl = avgLum(94, 144, 114, 164);   // lower-left of center
    double lum_flat_bg = avgLum(20, 20, 40, 40); // outside bump radius

    std::cout << "  Bump luminances -> upper-right: " << lum_tr
              << " | flat bg: " << lum_flat_bg
              << " | lower-left: " << lum_bl << "\n";
    check(lum_tr > lum_flat_bg + 0.05 && lum_tr > lum_bl + 0.15,
          "Sanity Check 2: raised bump upper-right faces light (+X,+Y) and lower-left is shadowed");
}

static void testBeerLambertAndMeshMedium() {
    std::cout << "\n[Test 4] Beer-Lambert Colored Glass & MeshMedium Volume Intervals\n";
    RenderConfig cfg;
    cfg.num_threads = 1;

    // Two scenes with identical sigma but different radius spheres
    auto evalGlassShadow = [&](float radius) -> glm::vec3 {
        Scene sc;
        Material glass;
        glass.is_dielectric = true;
        glass.ior = 1.5f;
        glass.absorption_sigma = glm::vec3(1.5f, 0.2f, 2.0f);
        glass.cast_caustic = false;
        sc.addObject(std::make_shared<Sphere>(radius, glm::vec3(0.0f, 0.0f, 0.0f), glass));
        sc.buildAcceleration(cfg);
        Ray sr(glm::vec3(0.0f, 0.0f, 5.0f), glm::vec3(0.0f, 0.0f, -1.0f));
        return sc.shadowTransmittance(sr, 10.0f);
    };

    glm::vec3 t_thin = evalGlassShadow(0.3f);
    glm::vec3 t_thick = evalGlassShadow(0.8f);
    float f0 = (1.5f - 1.0f) / (1.5f + 1.0f);
    f0 = f0 * f0;
    glm::vec3 expected_thin = (1.0f - f0) * (1.0f - f0) * glm::exp(-glm::vec3(1.5f, 0.2f, 2.0f) * 0.6f);
    check(glm::length(t_thin - expected_thin) < 1e-4f,
          "Beer-Lambert + Fresnel shadow transmittance matches exact analytic formula");
    check(t_thick.r < t_thin.r && t_thick.g < t_thin.g && t_thick.b < t_thin.b &&
          t_thin.g > t_thin.r && t_thin.g > t_thin.b,
          "Thicker emerald glass absorbs strictly more and preserves dominant green channel");

    auto smoke_data = MeshData::loadOBJ("assets/meshes/smoke_plume.obj", true);
    check(smoke_data && !smoke_data->triangles.empty(), "Loaded watertight smoke_plume.obj");
    if (smoke_data) {
        auto smoke_mesh = std::make_shared<Mesh>(smoke_data, Material{});
        MeshMedium med(smoke_mesh, glm::vec3(1.0f));
        AABB b = smoke_mesh->worldBounds();
        glm::vec3 c = b.centroid();

        Ray r_out(glm::vec3(c.x, c.y, b.max_pt.z + 2.0f), glm::vec3(0.0f, 0.0f, -1.0f));
        float d_short = med.distanceInside(r_out, 2.1f);
        float d_full = med.distanceInside(r_out, 20.0f);
        check(d_full > 0.05f && d_full >= d_short,
              "MeshMedium distanceInside positive (" + std::to_string(d_full) +
                  ") and monotonic with t_max");

        Ray r_in(c, glm::vec3(0.0f, 1.0f, 0.0f));
        float d_in = med.distanceInside(r_in, 20.0f);
        check(d_in > 0.01f && std::isfinite(d_in),
              "MeshMedium ray originating inside returns valid exit distance (" +
                  std::to_string(d_in) + ")");
    }
}

static void testPerlinObjectSpaceInvariance() {
    std::cout << "\n[Test 5] 3D Perlin Object-Space Transform Invariance\n";
    Material m;
    m.procedural_type = ProceduralType::MARBLE;
    m.noise_scale = 2.5f;
    m.turbulence_strength = 5.0f;
    m.bump_strength = 0.0f;
    m.color_a = glm::vec3(0.95f);
    m.color_b = glm::vec3(0.70f);
    m.vein_color = glm::vec3(0.10f);

    auto s1 = std::make_shared<Sphere>(0.5f, glm::vec3(0.0f), m);
    auto s2 = std::make_shared<Sphere>(0.5f, glm::vec3(0.0f), m);
    glm::mat4 M = Scenes::makeXform(glm::vec3(2.3f, -1.1f, 0.7f), glm::vec3(1.5f), 42.0f, 18.0f, -25.0f);
    s2->setTransform(M);

    glm::vec3 p_local = glm::normalize(glm::vec3(0.4f, 0.7f, 0.58f)) * 0.5f;
    glm::vec3 d_local = glm::normalize(-p_local);
    Ray r1(p_local - d_local * 2.0f, d_local);

    glm::vec3 p_world = glm::vec3(M * glm::vec4(p_local, 1.0f));
    glm::vec3 d_world = glm::normalize(glm::vec3(M * glm::vec4(d_local, 0.0f)));
    Ray r2(p_world - d_world * 2.0f, d_world);

    Hit h1 = s1->intersect(r1, EPSILON, INF);
    Hit h2 = s2->intersect(r2, EPSILON, INF);
    check(h1.hit && h2.hit, "Both untransformed and transformed spheres hit");

    glm::vec3 kd1 = m.diffuse, ks1 = m.specular, sn1 = h1.shading_normal;
    float sh1 = m.shininess;
    PerlinNoise::evaluateProcedural(m, h1.local_point, h1.geo_normal, s1->normal_matrix, kd1, ks1, sh1, sn1);

    glm::vec3 kd2 = m.diffuse, ks2 = m.specular, sn2 = h2.shading_normal;
    float sh2 = m.shininess;
    PerlinNoise::evaluateProcedural(m, h2.local_point, h2.geo_normal, s2->normal_matrix, kd2, ks2, sh2, sn2);

    float color_diff = glm::length(kd1 - kd2) + glm::length(ks1 - ks2);
    std::cout << "  Object-space Perlin color delta after rigid+scale transform: " << color_diff << "\n";
    check(color_diff < 1e-4f, "Perlin marble color strictly invariant under object transform");
}

static void testCausticIrradianceLookupSpeed() {
    std::cout << "\n[Test 6] Baked 2D Caustic Grid Lookup Throughput & Peak Verification\n";
    RenderConfig cfg;
    cfg.width = 640;
    cfg.height = 360;
    cfg.photons_per_target = 300000;
    Scene scene = Scenes::buildCompCaustic(cfg.width, cfg.height);
    scene.buildAcceleration(cfg);

    check(scene.photon_map.storedPhotonCount() > 10000,
          "Populated caustic photon map (" +
              std::to_string(scene.photon_map.storedPhotonCount()) + " photons)");

    // Sample across the floor around the right caustic sphere (0.95, 0, 0) .. (0.95, 0, 1.5)
    glm::vec3 peak_irr(0.0f);
    for (float z = -0.2f; z <= 1.6f; z += 0.02f) {
        for (float x = 0.2f; x <= 1.6f; x += 0.02f) {
            glm::vec3 irr = scene.photon_map.estimateIrradiance(
                glm::vec3(x, 0.0f, z), glm::vec3(0.0f, 1.0f, 0.0f)
            );
            peak_irr = glm::max(peak_irr, irr);
        }
    }
    check(glm::length(peak_irr) > 0.5f,
          "Focused caustic peak irradiance > 0.5 (peak norm = " +
              std::to_string(glm::length(peak_irr)) + ")");

    const int N_LOOKUPS = 5000000;
    glm::vec3 sink(0.0f);
    glm::vec3 up(0.0f, 1.0f, 0.0f);
    WallTimer t_lookup;
    for (int i = 0; i < N_LOOKUPS; ++i) {
        float fx = -2.0f + 4.0f * (static_cast<float>(i & 1023) / 1023.0f);
        float fz = -2.0f + 4.0f * (static_cast<float>((i >> 10) & 1023) / 1023.0f);
        sink += scene.photon_map.estimateIrradiance(glm::vec3(fx, 0.0f, fz), up);
    }
    double sec = t_lookup.elapsedSeconds();
    double m_lookups_per_s = (static_cast<double>(N_LOOKUPS) / std::max(1e-6, sec)) / 1e6;
    std::cout << "  " << N_LOOKUPS << " caustic lookups in " << sec << " s ("
              << m_lookups_per_s << " M lookups/s, sink=" << sink.x << ")\n";
    check(m_lookups_per_s > 5.0, "Caustic irradiance lookup > 5 M lookups/s");
}

int main() {
    std::cout << "=== Running Raytracer Verification Suite ===\n";
    testBVHEquivalenceAndSpeedup();
    testMultithreadedDeterminism();
    testNormalMappingSanityChecks();
    testBeerLambertAndMeshMedium();
    testPerlinObjectSpaceInvariance();
    testCausticIrradianceLookupSpeed();

    std::cout << "\n=== Verification Summary: " << g_failures << " failure(s) ===\n";
    return (g_failures == 0) ? 0 : 1;
}
