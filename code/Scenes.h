#ifndef Scenes_h
#define Scenes_h

#include "Renderer.h"
#include <iostream>
#include <memory>
#include <string>
#include <vector>

namespace Scenes {

inline std::shared_ptr<ImageTexture> loadTexSafe(const std::string& path, bool is_srgb) {
    auto tex = ImageTexture::load(path, is_srgb);
    if (!tex || !tex->valid()) {
        std::cerr << "[Scenes] Warning: failed to load texture: " << path << "\n";
        return nullptr;
    }
    return tex;
}

inline std::shared_ptr<EnvironmentMap> loadEnvSafe(const std::string& path,
                                                   float intensity = 1.0f,
                                                   float rotation_rad = 0.0f,
                                                   float max_radiance = 18.0f) {
    auto env = std::make_shared<EnvironmentMap>();
    if (!env->loadHDR(path, intensity, rotation_rad, max_radiance)) {
        std::cerr << "[Scenes] Warning: failed to load HDR env map: " << path << "\n";
        return nullptr;
    }
    return env;
}

inline std::shared_ptr<MeshData> loadMeshSafe(const std::string& path, bool normalize = true) {
    auto m = MeshData::loadOBJ(path, normalize);
    if (!m || m->triangles.empty()) {
        std::cerr << "[Scenes] Warning: failed to load OBJ mesh: " << path << "\n";
        return nullptr;
    }
    return m;
}

inline glm::mat4 makeXform(const glm::vec3& translate,
                           const glm::vec3& scale_xyz = glm::vec3(1.0f),
                           float yaw_deg = 0.0f,
                           float pitch_deg = 0.0f,
                           float roll_deg = 0.0f) {
    glm::mat4 M(1.0f);
    M = glm::translate(M, translate);
    if (yaw_deg != 0.0f) M = glm::rotate(M, glm::radians(yaw_deg), glm::vec3(0.0f, 1.0f, 0.0f));
    if (pitch_deg != 0.0f) M = glm::rotate(M, glm::radians(pitch_deg), glm::vec3(1.0f, 0.0f, 0.0f));
    if (roll_deg != 0.0f) M = glm::rotate(M, glm::radians(roll_deg), glm::vec3(0.0f, 0.0f, 1.0f));
    M = glm::scale(M, scale_xyz);
    return M;
}

// ============================================================================
// Normal Mapping Sanity Scenes (used by verify_tests)
// ============================================================================
inline Scene buildSanityNormalScene(int mode, int width, int height) {
    // mode: 0 = off, 1 = flat_normal.png, 2 = single_bump_normal.png
    Scene scene;
    scene.ambient_light = glm::vec3(0.04f);
    scene.background_color = glm::vec3(0.02f);

    scene.camera = Camera(
        glm::vec3(0.0f, 0.0f, 2.2f),
        glm::vec3(0.0f, 0.0f, 0.0f),
        glm::vec3(0.0f, 1.0f, 0.0f),
        45.0f, width, height
    );

    Material mat;
    mat.diffuse = glm::vec3(0.75f, 0.74f, 0.72f);
    mat.specular = glm::vec3(0.25f);
    mat.shininess = 32.0f;
    if (mode == 1) {
        mat.normal_map = loadTexSafe("assets/textures/flat_normal.png", false);
    } else if (mode == 2) {
        mat.normal_map = loadTexSafe("assets/textures/single_bump_normal.png", false);
    }

    // Quad facing +Z with T = +X, B = +Y, N = +Z
    auto quad = std::make_shared<Quad>(
        glm::vec3(-1.0f, -1.0f, 0.0f),
        glm::vec3(2.0f, 0.0f, 0.0f),
        glm::vec3(0.0f, 2.0f, 0.0f),
        mat
    );
    scene.addObject(quad);

    // Light in upper-right-front (+X, +Y, +Z) so raised bump is bright in top-right!
    scene.addLight(std::make_shared<PointLight>(
        glm::vec3(2.2f, 2.2f, 2.4f),
        glm::vec3(1.15f, 1.12f, 1.08f)
    ));
    return scene;
}

// ============================================================================
// Comparison 1: Normal Mapping Detail (Smooth vs Normal-Mapped Relief)
// ============================================================================
inline Scene buildCompNormalDetail(int width, int height) {
    Scene scene;
    scene.ambient_light = glm::vec3(0.05f);
    scene.env_map = loadEnvSafe("assets/env/studio.hdr", 0.35f, 0.2f, 10.0f);

    scene.camera = Camera(
        glm::vec3(0.0f, 1.65f, 3.85f),
        glm::vec3(0.0f, 0.48f, 0.0f),
        glm::vec3(0.0f, 1.0f, 0.0f),
        40.0f, width, height
    );

    // Tabletop floor
    Material table_mat;
    table_mat.diffuse = glm::vec3(0.32f, 0.33f, 0.36f);
    table_mat.albedo_map = loadTexSafe("assets/textures/slate_tiles_albedo.png", true);
    table_mat.normal_map = loadTexSafe("assets/textures/slate_tiles_normal.png", false);
    table_mat.normal_strength = 1.2f;
    table_mat.uv_scale = glm::vec2(4.0f, 4.0f);
    table_mat.specular = glm::vec3(0.18f);
    table_mat.shininess = 28.0f;
    scene.addObject(std::make_shared<Quad>(
        glm::vec3(-6.0f, 0.0f, 6.0f),
        glm::vec3(12.0f, 0.0f, 0.0f),
        glm::vec3(0.0f, 0.0f, -12.0f),
        table_mat
    ));

    auto relief_alb = loadTexSafe("assets/textures/ornate_relief_albedo.png", true);
    auto relief_nrm = loadTexSafe("assets/textures/ornate_relief_normal.png", false);
    auto runic_alb = loadTexSafe("assets/textures/runic_seal_albedo.png", true);
    auto runic_nrm = loadTexSafe("assets/textures/runic_seal_normal.png", false);

    // Left: NO normal map (flat geometry only)
    Material left_plaque;
    left_plaque.diffuse = glm::vec3(0.85f, 0.80f, 0.72f);
    left_plaque.albedo_map = relief_alb;
    left_plaque.specular = glm::vec3(0.35f);
    left_plaque.shininess = 48.0f;
    auto q_left = std::make_shared<Quad>(
        glm::vec3(-1.45f, 0.10f, 0.0f),
        glm::vec3(1.25f, 0.0f, 0.0f),
        glm::vec3(0.0f, 1.25f, -0.35f),
        left_plaque
    );
    scene.addObject(q_left);

    // Right: WITH normal map
    Material right_plaque = left_plaque;
    right_plaque.normal_map = relief_nrm;
    right_plaque.normal_strength = 1.6f;
    auto q_right = std::make_shared<Quad>(
        glm::vec3(0.20f, 0.10f, 0.0f),
        glm::vec3(1.25f, 0.0f, 0.0f),
        glm::vec3(0.0f, 1.25f, -0.35f),
        right_plaque
    );
    scene.addObject(q_right);

    // Foreground flat vs normal-mapped spheres
    Material sph_off;
    sph_off.diffuse = glm::vec3(0.85f);
    sph_off.albedo_map = runic_alb;
    sph_off.specular = glm::vec3(0.45f);
    sph_off.shininess = 64.0f;
    sph_off.uv_scale = glm::vec2(2.0f, 1.0f);
    scene.addObject(std::make_shared<Sphere>(0.38f, glm::vec3(-0.82f, 0.38f, 0.85f), sph_off));

    Material sph_on = sph_off;
    sph_on.normal_map = runic_nrm;
    sph_on.normal_strength = 1.6f;
    scene.addObject(std::make_shared<Sphere>(0.38f, glm::vec3(0.82f, 0.38f, 0.85f), sph_on));

    // Raking key light from upper right to emphasize micro-relief
    scene.addLight(std::make_shared<PointLight>(
        glm::vec3(2.8f, 2.4f, 1.8f),
        glm::vec3(1.35f, 1.22f, 1.05f)
    ));
    scene.addAreaLight(std::make_shared<QuadAreaLight>(
        glm::vec3(-2.6f, 2.8f, 2.2f),
        glm::vec3(0.8f, 0.0f, 0.0f),
        glm::vec3(0.0f, 0.8f, 0.0f),
        glm::vec3(0.45f, 0.52f, 0.65f),
        glm::vec3(2.5f, 2.8f, 3.2f)
    ));
    return scene;
}

// ============================================================================
// Comparison 2: Stochastic Raytracer (AA, Thin-Lens DoF, Visible Area Light)
// ============================================================================
inline Scene buildCompStochastic(int width, int height) {
    Scene scene;
    scene.ambient_light = glm::vec3(0.05f);
    scene.env_map = loadEnvSafe("assets/env/studio.hdr", 0.35f, 0.0f, 10.0f);

    glm::vec3 eye(0.0f, 1.15f, 4.2f);
    glm::vec3 focus_pt(0.0f, 0.55f, 0.0f);
    float focal_dist = glm::length(focus_pt - eye);

    scene.camera = Camera(
        eye, focus_pt, glm::vec3(0.0f, 1.0f, 0.0f),
        40.0f, width, height,
        0.048f, focal_dist
    );

    Material floor_mat;
    floor_mat.diffuse = glm::vec3(0.45f, 0.44f, 0.42f);
    floor_mat.albedo_map = loadTexSafe("assets/textures/slate_tiles_albedo.png", true);
    floor_mat.normal_map = loadTexSafe("assets/textures/slate_tiles_normal.png", false);
    floor_mat.uv_scale = glm::vec2(5.0f, 5.0f);
    floor_mat.specular = glm::vec3(0.15f);
    floor_mat.shininess = 24.0f;
    scene.addObject(std::make_shared<Quad>(
        glm::vec3(-7.0f, 0.0f, 7.0f),
        glm::vec3(14.0f, 0.0f, 0.0f),
        glm::vec3(0.0f, 0.0f, -14.0f),
        floor_mat
    ));

    // In-focus centerpiece: Stanford Bunny or crisp spheres
    auto bunny_data = loadMeshSafe("assets/meshes/stanford_bunny.obj", true);
    Material focus_mat;
    focus_mat.procedural_type = ProceduralType::MARBLE;
    focus_mat.color_a = glm::vec3(0.95f, 0.93f, 0.89f);
    focus_mat.color_b = glm::vec3(0.72f, 0.68f, 0.64f);
    focus_mat.vein_color = glm::vec3(0.12f, 0.13f, 0.16f);
    focus_mat.specular = glm::vec3(0.6f);
    focus_mat.shininess = 96.0f;
    if (bunny_data) {
        auto bunny = std::make_shared<Mesh>(bunny_data, focus_mat);
        bunny->setTransform(makeXform(glm::vec3(0.0f, 0.0f, 0.0f), glm::vec3(1.15f), -18.0f));
        scene.addObject(bunny);
    } else {
        scene.addObject(std::make_shared<Sphere>(0.55f, focus_pt, focus_mat));
    }

    // Foreground out-of-focus sphere (left)
    Material fg_mat;
    fg_mat.diffuse = glm::vec3(0.85f, 0.22f, 0.18f);
    fg_mat.specular = glm::vec3(0.6f);
    fg_mat.shininess = 80.0f;
    fg_mat.reflectivity = 0.25f;
    scene.addObject(std::make_shared<Sphere>(0.26f, glm::vec3(-0.95f, 0.26f, 2.0f), fg_mat));

    // Background out-of-focus spheres (right & behind)
    Material bg1;
    bg1.diffuse = glm::vec3(0.18f, 0.52f, 0.82f);
    bg1.specular = glm::vec3(0.55f);
    bg1.shininess = 64.0f;
    bg1.reflectivity = 0.35f;
    scene.addObject(std::make_shared<Sphere>(0.52f, glm::vec3(1.25f, 0.52f, -2.1f), bg1));

    Material bg2;
    bg2.diffuse = glm::vec3(0.85f, 0.68f, 0.22f);
    bg2.specular = glm::vec3(0.7f);
    bg2.shininess = 90.0f;
    bg2.reflectivity = 0.55f;
    bg2.roughness = 0.08f;
    scene.addObject(std::make_shared<Sphere>(0.45f, glm::vec3(-1.35f, 0.45f, -2.5f), bg2));

    // Visible warm QuadAreaLight in upper-left of frame + overhead softbox
    scene.addAreaLight(std::make_shared<QuadAreaLight>(
        glm::vec3(-1.85f, 1.40f, -1.8f),
        glm::vec3(0.85f, 0.0f, 0.35f),
        glm::vec3(0.0f, 0.55f, 0.15f),
        glm::vec3(1.15f, 0.98f, 0.78f),
        glm::vec3(6.5f, 5.2f, 3.4f)
    ));
    scene.addAreaLight(std::make_shared<QuadAreaLight>(
        glm::vec3(-0.8f, 2.45f, 0.2f),
        glm::vec3(1.6f, 0.0f, 0.0f),
        glm::vec3(0.0f, -0.25f, 1.2f),
        glm::vec3(1.10f, 1.02f, 0.92f),
        glm::vec3(5.0f, 4.4f, 3.6f)
    ));
    return scene;
}

// ============================================================================
// Comparison 3: Glossy Reflections (Varying Roughness)
// ============================================================================
inline Scene buildCompGlossy(int width, int height) {
    Scene scene;
    scene.ambient_light = glm::vec3(0.04f);
    scene.env_map = loadEnvSafe("assets/env/studio.hdr", 0.90f, 0.5f, 14.0f);

    scene.camera = Camera(
        glm::vec3(0.0f, 1.35f, 4.4f),
        glm::vec3(0.0f, 0.50f, 0.0f),
        glm::vec3(0.0f, 1.0f, 0.0f),
        40.0f, width, height
    );

    Material floor_mat;
    floor_mat.diffuse = glm::vec3(0.35f, 0.35f, 0.38f);
    floor_mat.albedo_map = loadTexSafe("assets/textures/slate_tiles_albedo.png", true);
    floor_mat.normal_map = loadTexSafe("assets/textures/slate_tiles_normal.png", false);
    floor_mat.uv_scale = glm::vec2(5.0f, 5.0f);
    floor_mat.specular = glm::vec3(0.2f);
    floor_mat.shininess = 32.0f;
    scene.addObject(std::make_shared<Quad>(
        glm::vec3(-7.0f, 0.0f, 7.0f),
        glm::vec3(14.0f, 0.0f, 0.0f),
        glm::vec3(0.0f, 0.0f, -14.0f),
        floor_mat
    ));

    const float roughnesses[4] = {0.0f, 0.06f, 0.16f, 0.32f};
    const float xs[4] = {-1.50f, -0.50f, 0.50f, 1.50f};
    const glm::vec3 uniform_tint(0.92f, 0.72f, 0.38f);

    for (int i = 0; i < 4; ++i) {
        Material m;
        m.diffuse = uniform_tint * 0.45f;
        m.specular = uniform_tint;
        m.shininess = 120.0f;
        m.reflectivity = 0.85f;
        m.roughness = roughnesses[i];
        scene.addObject(std::make_shared<Sphere>(0.42f, glm::vec3(xs[i], 0.42f, 0.0f), m));
    }

    // Bright overhead & side area lights so reflection blur differences are dramatic
    scene.addAreaLight(std::make_shared<QuadAreaLight>(
        glm::vec3(-2.2f, 2.4f, 1.2f),
        glm::vec3(4.4f, 0.0f, 0.0f),
        glm::vec3(0.0f, 0.0f, -1.2f),
        glm::vec3(1.1f, 1.05f, 0.95f),
        glm::vec3(7.5f, 6.8f, 5.8f)
    ));
    scene.addLight(std::make_shared<PointLight>(
        glm::vec3(2.8f, 2.0f, 2.8f),
        glm::vec3(0.75f, 0.75f, 0.80f)
    ));
    return scene;
}

// ============================================================================
// Comparison 4: Radiance .hdr Environment Mapping
// ============================================================================
inline Scene buildCompEnv(int width, int height) {
    Scene scene;
    scene.ambient_light = glm::vec3(0.02f);
    scene.env_map = loadEnvSafe("assets/env/studio.hdr", 1.15f, 0.35f, 18.0f);

    scene.camera = Camera(
        glm::vec3(0.0f, 1.10f, 3.85f),
        glm::vec3(0.0f, 0.55f, 0.0f),
        glm::vec3(0.0f, 1.0f, 0.0f),
        45.0f, width, height
    );

    // Small reflective pedestal base so full .hdr horizon surrounds the objects
    Material base_mat;
    base_mat.diffuse = glm::vec3(0.22f, 0.23f, 0.26f);
    base_mat.specular = glm::vec3(0.45f);
    base_mat.shininess = 64.0f;
    base_mat.reflectivity = 0.35f;
    base_mat.roughness = 0.08f;
    scene.addObject(std::make_shared<Box>(
        glm::vec3(-2.1f, -0.25f, -1.1f),
        glm::vec3(2.1f, 0.0f, 1.1f),
        base_mat
    ));

    // Left: Pure chrome mirror sphere reflecting the .hdr studio
    Material chrome;
    chrome.diffuse = glm::vec3(0.15f);
    chrome.specular = glm::vec3(1.0f);
    chrome.shininess = 200.0f;
    chrome.reflectivity = 0.95f;
    chrome.roughness = 0.0f;
    scene.addObject(std::make_shared<Sphere>(0.50f, glm::vec3(-1.15f, 0.50f, 0.0f), chrome));

    // Center: Clear refractive crystal bunny or sphere refracting the .hdr studio
    auto bunny_data = loadMeshSafe("assets/meshes/stanford_bunny.obj", true);
    Material glass;
    glass.is_dielectric = true;
    glass.ior = 1.52f;
    glass.absorption_sigma = glm::vec3(0.04f, 0.02f, 0.01f);
    if (bunny_data) {
        auto bunny = std::make_shared<Mesh>(bunny_data, glass);
        bunny->setTransform(makeXform(glm::vec3(0.0f, 0.0f, 0.05f), glm::vec3(1.1f), -20.0f));
        scene.addObject(bunny);
    } else {
        scene.addObject(std::make_shared<Sphere>(0.50f, glm::vec3(0.0f, 0.50f, 0.0f), glass));
    }

    // Right: Warm gold/brass goblet
    auto goblet_data = loadMeshSafe("assets/meshes/alchemist_goblet.obj", true);
    Material gold;
    gold.diffuse = glm::vec3(0.92f, 0.64f, 0.20f);
    gold.specular = glm::vec3(1.0f, 0.82f, 0.38f);
    gold.shininess = 120.0f;
    gold.reflectivity = 0.60f;
    gold.roughness = 0.09f;
    if (goblet_data) {
        auto goblet = std::make_shared<Mesh>(goblet_data, gold);
        goblet->setTransform(makeXform(glm::vec3(1.15f, 0.0f, 0.0f), glm::vec3(0.95f)));
        scene.addObject(goblet);
    } else {
        scene.addObject(std::make_shared<Sphere>(0.50f, glm::vec3(1.15f, 0.50f, 0.0f), gold));
    }

    // Subtle key light to complement the .hdr environment
    scene.addLight(std::make_shared<PointLight>(
        glm::vec3(2.2f, 3.0f, 2.5f),
        glm::vec3(0.55f, 0.52f, 0.48f)
    ));
    return scene;
}

// ============================================================================
// Comparison 5: Caustics (Left: A4 Fresnel Shadow vs Right: Photon Caustic)
// ============================================================================
inline Scene buildCompCaustic(int width, int height) {
    Scene scene;
    scene.ambient_light = glm::vec3(0.05f);
    scene.env_map = loadEnvSafe("assets/env/studio.hdr", 0.28f, 0.0f, 8.0f);
    scene.enable_photons = true;
    scene.floor_y = 0.0f;
    scene.floor_min_xz = glm::vec2(-5.0f, -5.0f);
    scene.floor_max_xz = glm::vec2(5.0f, 5.0f);
    scene.photon_radius = 0.11f;
    scene.photon_grid_res = 512;

    scene.camera = Camera(
        glm::vec3(0.0f, 2.15f, 3.85f),
        glm::vec3(0.0f, 0.35f, 0.25f),
        glm::vec3(0.0f, 1.0f, 0.0f),
        42.0f, width, height
    );

    // Matte light limestone floor to showcase crisp shadows & caustics
    Material floor_mat;
    floor_mat.diffuse = glm::vec3(0.76f, 0.74f, 0.70f);
    floor_mat.specular = glm::vec3(0.05f);
    floor_mat.shininess = 12.0f;
    scene.addObject(std::make_shared<Quad>(
        glm::vec3(-6.0f, 0.0f, 6.0f),
        glm::vec3(12.0f, 0.0f, 0.0f),
        glm::vec3(0.0f, 0.0f, -12.0f),
        floor_mat
    ));

    // Left sphere: Analytic transparent glass shadow (cast_caustic = false)
    Material left_glass;
    left_glass.is_dielectric = true;
    left_glass.ior = 1.52f;
    left_glass.absorption_sigma = glm::vec3(0.02f, 0.02f, 0.02f);
    left_glass.cast_caustic = false;
    scene.addObject(std::make_shared<Sphere>(0.55f, glm::vec3(-0.95f, 0.56f, 0.0f), left_glass));

    // Right sphere: Photon-mapped caustic glass (cast_caustic = true)
    Material right_glass;
    right_glass.is_dielectric = true;
    right_glass.ior = 1.54f;
    right_glass.absorption_sigma = glm::vec3(0.02f, 0.02f, 0.02f);
    right_glass.cast_caustic = true;
    scene.addObject(std::make_shared<Sphere>(0.55f, glm::vec3(0.95f, 0.56f, 0.0f), right_glass));
    scene.addCausticTarget(glm::vec3(0.95f, 0.56f, 0.0f), 0.57f);

    // Also add a small amber glass orb to the right casting a golden colored caustic
    Material amber_glass;
    amber_glass.is_dielectric = true;
    amber_glass.ior = 1.55f;
    amber_glass.absorption_sigma = glm::vec3(0.10f, 0.72f, 2.4f);
    amber_glass.cast_caustic = true;
    scene.addObject(std::make_shared<Sphere>(0.36f, glm::vec3(1.85f, 0.37f, -0.25f), amber_glass));
    scene.addCausticTarget(glm::vec3(1.85f, 0.37f, -0.25f), 0.38f);

    // Overhead point light positioned behind/above so shadows & caustics project forward toward camera
    scene.addLight(std::make_shared<PointLight>(
        glm::vec3(0.0f, 3.4f, -1.75f),
        glm::vec3(1.30f, 1.25f, 1.18f),
        glm::vec3(68.0f, 65.0f, 60.0f)
    ));
    return scene;
}

// ============================================================================
// Comparison 6: Colored Glass & Absorbing Media (MeshMedium + BlobMedium)
// ============================================================================
inline Scene buildCompMedia(int width, int height) {
    Scene scene;
    scene.ambient_light = glm::vec3(0.06f);
    scene.env_map = loadEnvSafe("assets/env/studio.hdr", 0.35f, 0.0f, 10.0f);

    scene.camera = Camera(
        glm::vec3(0.0f, 1.35f, 4.35f),
        glm::vec3(0.0f, 0.65f, 0.0f),
        glm::vec3(0.0f, 1.0f, 0.0f),
        42.0f, width, height
    );

    // Light floor & back grid wall so absorption is crystal clear
    Material floor_mat;
    floor_mat.diffuse = glm::vec3(0.72f, 0.71f, 0.68f);
    floor_mat.specular = glm::vec3(0.10f);
    floor_mat.shininess = 16.0f;
    scene.addObject(std::make_shared<Quad>(
        glm::vec3(-6.0f, 0.0f, 6.0f),
        glm::vec3(12.0f, 0.0f, 0.0f),
        glm::vec3(0.0f, 0.0f, -12.0f),
        floor_mat
    ));

    Material back_mat;
    back_mat.diffuse = glm::vec3(0.84f, 0.82f, 0.78f);
    back_mat.albedo_map = loadTexSafe("assets/textures/ornate_relief_albedo.png", true);
    back_mat.uv_scale = glm::vec2(3.0f, 2.0f);
    scene.addObject(std::make_shared<Quad>(
        glm::vec3(-4.5f, 0.0f, -2.0f),
        glm::vec3(9.0f, 0.0f, 0.0f),
        glm::vec3(0.0f, 4.0f, 0.0f),
        back_mat
    ));

    // Left: Ruby Beer-Lambert glass sphere + thin-to-thick ruby flask
    Material ruby_glass;
    ruby_glass.is_dielectric = true;
    ruby_glass.ior = 1.52f;
    ruby_glass.absorption_sigma = glm::vec3(0.12f, 2.2f, 2.6f);
    scene.addObject(std::make_shared<Sphere>(0.42f, glm::vec3(-1.35f, 0.43f, 0.35f), ruby_glass));

    auto flask_data = loadMeshSafe("assets/meshes/alchemist_flask.obj", true);
    Material emerald_glass;
    emerald_glass.is_dielectric = true;
    emerald_glass.ior = 1.50f;
    emerald_glass.absorption_sigma = glm::vec3(2.4f, 0.15f, 1.8f);
    if (flask_data) {
        auto flask = std::make_shared<Mesh>(flask_data, emerald_glass);
        flask->setTransform(makeXform(glm::vec3(-0.48f, 0.01f, 0.15f), glm::vec3(1.1f)));
        scene.addObject(flask);
    } else {
        scene.addObject(std::make_shared<Sphere>(0.38f, glm::vec3(-0.48f, 0.39f, 0.15f), emerald_glass));
    }

    // Center-Right: Watertight MeshMedium smoke_plume.obj
    auto smoke_data = loadMeshSafe("assets/meshes/smoke_plume.obj", true);
    if (smoke_data) {
        auto smoke_mesh = std::make_shared<Mesh>(smoke_data, Material{});
        smoke_mesh->setTransform(makeXform(glm::vec3(0.45f, 0.05f, 0.15f), glm::vec3(1.45f)));
        scene.addVolume(std::make_shared<MeshMedium>(smoke_mesh, glm::vec3(2.4f, 2.6f, 2.9f)));
    }

    // Far-Right: BlobMedium rising smoke wisps
    std::vector<SmokeBlob> wisps_blobs = {
        {glm::vec3(1.45f, 0.35f, 0.10f), 0.40f, 1.0f},
        {glm::vec3(1.38f, 0.68f, 0.15f), 0.36f, 1.0f},
        {glm::vec3(1.54f, 0.98f, 0.05f), 0.38f, 0.95f},
        {glm::vec3(1.44f, 1.28f, -0.05f), 0.32f, 0.85f}
    };
    scene.addVolume(std::make_shared<BlobMedium>(wisps_blobs, glm::vec3(2.9f, 2.2f, 1.5f), 0.13f, 0.02f, true));

    scene.addAreaLight(std::make_shared<QuadAreaLight>(
        glm::vec3(-1.5f, 3.0f, 1.6f),
        glm::vec3(3.0f, 0.0f, 0.0f),
        glm::vec3(0.0f, -0.5f, 1.0f),
        glm::vec3(1.2f, 1.18f, 1.12f),
        glm::vec3(4.0f, 3.9f, 3.7f)
    ));
    scene.addLight(std::make_shared<PointLight>(
        glm::vec3(0.0f, 2.2f, 2.8f),
        glm::vec3(0.65f, 0.65f, 0.65f)
    ));
    return scene;
}

// ============================================================================
// Comparison 7: 3D Perlin Noise (Marble, Wood, 3D Bump, Terrain, Transform Invariance)
// ============================================================================
inline Scene buildCompPerlin(int width, int height) {
    Scene scene;
    scene.ambient_light = glm::vec3(0.06f);
    scene.env_map = loadEnvSafe("assets/env/studio.hdr", 0.45f, 0.0f, 10.0f);

    scene.camera = Camera(
        glm::vec3(0.0f, 1.85f, 4.45f),
        glm::vec3(0.0f, 0.50f, 0.0f),
        glm::vec3(0.0f, 1.0f, 0.0f),
        42.0f, width, height
    );

    // Perlin procedural rocky terrain base
    auto terrain_data = MeshData::createPerlinTerrain(96, 96, 8.0f, 6.0f, 0.45f, 77, 0.55f);
    Material terrain_mat;
    terrain_mat.procedural_type = ProceduralType::TERRAIN_ROCK;
    terrain_mat.noise_scale = 1.6f;
    terrain_mat.turbulence_strength = 4.0f;
    terrain_mat.bump_strength = 0.25f;
    terrain_mat.color_a = glm::vec3(0.42f, 0.39f, 0.36f);
    terrain_mat.color_b = glm::vec3(0.24f, 0.23f, 0.22f);
    terrain_mat.vein_color = glm::vec3(0.14f, 0.16f, 0.14f);
    terrain_mat.specular = glm::vec3(0.15f);
    terrain_mat.shininess = 18.0f;
    if (terrain_data) {
        auto terrain = std::make_shared<Mesh>(terrain_data, terrain_mat);
        terrain->setTransform(makeXform(glm::vec3(0.0f, -0.05f, -0.3f)));
        scene.addObject(terrain);
    }

    // 1. Marble Stanford Bunny (object-space Perlin marble)
    auto bunny_data = loadMeshSafe("assets/meshes/stanford_bunny.obj", true);
    Material marble_mat;
    marble_mat.procedural_type = ProceduralType::MARBLE;
    marble_mat.noise_scale = 6.2f;
    marble_mat.turbulence_strength = 6.2f;
    marble_mat.bump_strength = 0.04f;
    marble_mat.color_a = glm::vec3(0.95f, 0.93f, 0.89f);
    marble_mat.color_b = glm::vec3(0.76f, 0.72f, 0.68f);
    marble_mat.vein_color = glm::vec3(0.09f, 0.11f, 0.16f);
    marble_mat.specular = glm::vec3(0.65f);
    marble_mat.shininess = 96.0f;
    if (bunny_data) {
        auto bunny = std::make_shared<Mesh>(bunny_data, marble_mat);
        bunny->setTransform(makeXform(glm::vec3(-1.30f, 0.12f, 0.25f), glm::vec3(1.05f), 25.0f));
        scene.addObject(bunny);
    }

    // 2. Carved Wood Pedestal (object-space Perlin wood rings + bump)
    auto ped_data = loadMeshSafe("assets/meshes/fluted_pedestal.obj", true);
    Material wood_mat;
    wood_mat.procedural_type = ProceduralType::WOOD;
    wood_mat.noise_scale = 2.4f;
    wood_mat.turbulence_strength = 4.2f;
    wood_mat.bump_strength = 0.18f;
    wood_mat.color_a = glm::vec3(0.54f, 0.31f, 0.14f);
    wood_mat.color_b = glm::vec3(0.28f, 0.14f, 0.06f);
    wood_mat.vein_color = glm::vec3(0.14f, 0.07f, 0.03f);
    wood_mat.specular = glm::vec3(0.32f);
    wood_mat.shininess = 36.0f;
    if (ped_data) {
        auto ped = std::make_shared<Mesh>(ped_data, wood_mat);
        ped->setTransform(makeXform(glm::vec3(-0.35f, 0.10f, 0.35f), glm::vec3(0.95f)));
        scene.addObject(ped);
    }

    // 3. Pure 3D Perlin Bump Sphere (NOISE_BUMP_ONLY)
    Material bump_mat;
    bump_mat.diffuse = glm::vec3(0.76f, 0.56f, 0.34f);
    bump_mat.specular = glm::vec3(0.45f);
    bump_mat.shininess = 48.0f;
    bump_mat.procedural_type = ProceduralType::NOISE_BUMP_ONLY;
    bump_mat.noise_scale = 5.0f;
    bump_mat.bump_strength = 0.38f;
    scene.addObject(std::make_shared<Sphere>(0.42f, glm::vec3(0.62f, 0.55f, 0.45f), bump_mat));

    // 4. Rotated & translated marble box demonstrating object-space transform invariance
    Material dark_marble = marble_mat;
    dark_marble.color_a = glm::vec3(0.22f, 0.24f, 0.28f);
    dark_marble.color_b = glm::vec3(0.12f, 0.13f, 0.16f);
    dark_marble.vein_color = glm::vec3(0.88f, 0.78f, 0.55f);
    auto box1 = std::make_shared<Box>(glm::vec3(-0.32f, 0.0f, -0.32f), glm::vec3(0.32f, 0.64f, 0.32f), dark_marble);
    box1->setTransform(makeXform(glm::vec3(1.55f, 0.18f, 0.20f), glm::vec3(1.0f), 32.0f, 14.0f, -12.0f));
    scene.addObject(box1);

    scene.addAreaLight(std::make_shared<QuadAreaLight>(
        glm::vec3(-1.8f, 3.2f, 2.0f),
        glm::vec3(1.6f, 0.0f, 0.0f),
        glm::vec3(0.0f, -0.4f, 1.2f),
        glm::vec3(1.25f, 1.15f, 1.00f),
        glm::vec3(4.5f, 4.0f, 3.4f)
    ));
    scene.addLight(std::make_shared<PointLight>(
        glm::vec3(2.8f, 2.6f, 2.2f),
        glm::vec3(0.75f, 0.75f, 0.80f)
    ));
    return scene;
}

// ============================================================================
// HERO SCENE: "The Alchemist's Study Table" (1920x1080 showcase)
// Showcases ALL 7 Extensions + High-Poly .obj Meshes cohesively
// ============================================================================
inline Scene buildHeroScene(int width, int height) {
    Scene scene;
    scene.ambient_light = glm::vec3(0.085f, 0.082f, 0.088f);
    // Rotate studio.hdr so warm studio window reflects cleanly without ceiling wireframe triangles on flask
    scene.env_map = loadEnvSafe("assets/env/studio.hdr", 0.80f, 2.35f, 16.0f);

    // Caustic Photon Mapping on tabletop y = 0
    scene.enable_photons = true;
    scene.floor_y = 0.0f;
    scene.floor_min_xz = glm::vec2(-4.5f, -4.5f);
    scene.floor_max_xz = glm::vec2(4.5f, 4.5f);
    scene.photon_radius = 0.095f;
    scene.photon_grid_res = 512;

    // Camera focused on centerpiece (marble bunny on walnut pedestal + crystal orb)
    glm::vec3 eye(0.10f, 1.54f, 3.92f);
    glm::vec3 look_at(0.04f, 0.54f, -0.06f);
    float focal_dist = glm::length(look_at - eye);

    scene.camera = Camera(
        eye, look_at, glm::vec3(0.0f, 1.0f, 0.0f),
        38.0f, width, height,
        0.020f, focal_dist
    );

    // 1. Main Extension 2: Normal-mapped Slate Flagstone Tabletop (y = 0)
    Material slate_mat;
    slate_mat.diffuse = glm::vec3(0.56f, 0.57f, 0.60f);
    slate_mat.albedo_map = loadTexSafe("assets/textures/slate_tiles_albedo.png", true);
    slate_mat.normal_map = loadTexSafe("assets/textures/slate_tiles_normal.png", false);
    slate_mat.normal_strength = 1.25f;
    slate_mat.uv_scale = glm::vec2(5.5f, 5.5f);
    slate_mat.specular = glm::vec3(0.24f);
    slate_mat.shininess = 36.0f;
    slate_mat.reflectivity = 0.0f;
    scene.addObject(std::make_shared<Quad>(
        glm::vec3(-6.5f, 0.0f, 6.5f),
        glm::vec3(13.0f, 0.0f, 0.0f),
        glm::vec3(0.0f, 0.0f, -13.0f),
        slate_mat
    ));

    // Sandstone/travertine tablet under the glass orbs (y = 0.014 < 0.03 so PhotonMap captures caustics cleanly)
    Material caustic_mat_slab;
    caustic_mat_slab.diffuse = glm::vec3(0.68f, 0.64f, 0.57f);
    caustic_mat_slab.normal_map = loadTexSafe("assets/textures/slate_tiles_normal.png", false);
    caustic_mat_slab.normal_strength = 0.25f;
    caustic_mat_slab.uv_scale = glm::vec2(2.2f, 2.2f);
    caustic_mat_slab.specular = glm::vec3(0.06f);
    caustic_mat_slab.shininess = 16.0f;
    scene.addObject(std::make_shared<Box>(
        glm::vec3(-0.15f, 0.0f, -0.25f),
        glm::vec3(1.48f, 0.014f, 1.28f),
        caustic_mat_slab
    ));

    // Ornate normal-mapped coaster plaque under centerpiece
    Material coaster_mat;
    coaster_mat.diffuse = glm::vec3(0.75f, 0.68f, 0.58f);
    coaster_mat.albedo_map = loadTexSafe("assets/textures/ornate_relief_albedo.png", true);
    coaster_mat.normal_map = loadTexSafe("assets/textures/ornate_relief_normal.png", false);
    coaster_mat.normal_strength = 1.4f;
    coaster_mat.specular = glm::vec3(0.32f);
    coaster_mat.shininess = 48.0f;
    auto coaster = std::make_shared<Box>(
        glm::vec3(-0.68f, 0.0f, -0.55f),
        glm::vec3(0.68f, 0.045f, 0.55f),
        coaster_mat
    );
    coaster->setTransform(makeXform(glm::vec3(-0.22f, 0.0f, -0.22f), glm::vec3(1.0f), 8.0f));
    scene.addObject(coaster);

    // 2. Advanced Extension 3: 3D Perlin Carved Walnut Pedestal + Carrara Marble Bunny
    auto ped_data = loadMeshSafe("assets/meshes/fluted_pedestal.obj", true);
    Material walnut_mat;
    walnut_mat.procedural_type = ProceduralType::WOOD;
    walnut_mat.noise_scale = 2.6f;
    walnut_mat.turbulence_strength = 4.2f;
    walnut_mat.bump_strength = 0.16f;
    walnut_mat.color_a = glm::vec3(0.56f, 0.32f, 0.14f);
    walnut_mat.color_b = glm::vec3(0.26f, 0.13f, 0.05f);
    walnut_mat.vein_color = glm::vec3(0.12f, 0.06f, 0.02f);
    walnut_mat.specular = glm::vec3(0.35f);
    walnut_mat.shininess = 42.0f;
    float bunny_base_y = 0.045f;
    if (ped_data) {
        auto ped = std::make_shared<Mesh>(ped_data, walnut_mat);
        ped->setTransform(makeXform(glm::vec3(-0.22f, 0.045f, -0.24f), glm::vec3(0.95f, 0.48f, 0.95f), 12.0f));
        scene.addObject(ped);
        bunny_base_y = 0.045f + 0.48f * ped_data->local_bounds.max_pt.y;
    }

    auto bunny_data = loadMeshSafe("assets/meshes/stanford_bunny.obj", true);
    Material marble_mat;
    marble_mat.procedural_type = ProceduralType::MARBLE;
    marble_mat.noise_scale = 6.5f;
    marble_mat.turbulence_strength = 6.5f;
    marble_mat.bump_strength = 0.04f;
    marble_mat.color_a = glm::vec3(0.96f, 0.94f, 0.90f);
    marble_mat.color_b = glm::vec3(0.75f, 0.71f, 0.67f);
    marble_mat.vein_color = glm::vec3(0.08f, 0.10f, 0.15f);
    marble_mat.specular = glm::vec3(0.65f);
    marble_mat.shininess = 100.0f;
    if (bunny_data) {
        auto bunny = std::make_shared<Mesh>(bunny_data, marble_mat);
        bunny->setTransform(makeXform(glm::vec3(-0.22f, bunny_base_y, -0.24f), glm::vec3(0.88f), -18.0f));
        scene.addObject(bunny);
    }

    // 3. Advanced Extension 1: Photon-Mapped Caustic Crystal & Amber Orbs
    Material clear_glass;
    clear_glass.is_dielectric = true;
    clear_glass.ior = 1.54f;
    clear_glass.absorption_sigma = glm::vec3(0.015f, 0.012f, 0.010f);
    clear_glass.cast_caustic = true;
    scene.addObject(std::make_shared<Sphere>(0.40f, glm::vec3(0.72f, 0.405f, 0.28f), clear_glass));
    scene.addCausticTarget(glm::vec3(0.72f, 0.405f, 0.28f), 0.42f);

    Material amber_glass;
    amber_glass.is_dielectric = true;
    amber_glass.ior = 1.55f;
    amber_glass.absorption_sigma = glm::vec3(0.10f, 0.68f, 2.30f);
    amber_glass.cast_caustic = true;
    scene.addObject(std::make_shared<Sphere>(0.25f, glm::vec3(0.16f, 0.255f, 0.66f), amber_glass));
    scene.addCausticTarget(glm::vec3(0.16f, 0.255f, 0.66f), 0.26f);

    // 4. Advanced Extension 2: Beer-Lambert Colored Glass Flask + MeshMedium & BlobMedium Vapor
    auto flask_data = loadMeshSafe("assets/meshes/alchemist_flask.obj", true);
    Material emerald_glass;
    emerald_glass.is_dielectric = true;
    emerald_glass.ior = 1.51f;
    emerald_glass.absorption_sigma = glm::vec3(2.3f, 0.14f, 1.7f);
    emerald_glass.cast_caustic = false; // casts crisp emerald Beer-Lambert shadow
    if (flask_data) {
        auto flask = std::make_shared<Mesh>(flask_data, emerald_glass);
        flask->setTransform(makeXform(glm::vec3(-1.14f, 0.005f, 0.34f), glm::vec3(0.95f), 15.0f));
        scene.addObject(flask);
    } else {
        scene.addObject(std::make_shared<Sphere>(0.34f, glm::vec3(-1.14f, 0.345f, 0.34f), emerald_glass));
    }

    // Watertight MeshMedium vapor rising directly from the emerald potion flask mouth
    auto smoke_data = loadMeshSafe("assets/meshes/smoke_plume.obj", true);
    if (smoke_data) {
        auto smoke_mesh = std::make_shared<Mesh>(smoke_data, Material{});
        smoke_mesh->setTransform(makeXform(glm::vec3(-1.08f, 0.84f, 0.34f), glm::vec3(0.95f, 1.12f, 0.95f), -10.0f));
        scene.addVolume(std::make_shared<MeshMedium>(smoke_mesh, glm::vec3(2.4f, 2.05f, 2.15f)));
    }

    // 5. Extra 2: Mirror vs Brushed Satin Glossy Objects (Alchemist Goblet & Chrome Sphere)
    auto goblet_data = loadMeshSafe("assets/meshes/alchemist_goblet.obj", true);
    Material brushed_brass;
    brushed_brass.diffuse = glm::vec3(0.90f, 0.64f, 0.20f);
    brushed_brass.specular = glm::vec3(1.0f, 0.82f, 0.40f);
    brushed_brass.shininess = 90.0f;
    brushed_brass.reflectivity = 0.62f;
    brushed_brass.roughness = 0.13f;
    if (goblet_data) {
        auto goblet = std::make_shared<Mesh>(goblet_data, brushed_brass);
        goblet->setTransform(makeXform(glm::vec3(1.48f, 0.0f, -0.32f), glm::vec3(0.94f)));
        scene.addObject(goblet);
    }

    // BlobMedium warm incense wisps rising cleanly out of the golden goblet
    std::vector<SmokeBlob> wisps = {
        {glm::vec3(1.48f, 0.94f, -0.32f), 0.36f, 1.0f},
        {glm::vec3(1.38f, 1.20f, -0.34f), 0.36f, 0.95f},
        {glm::vec3(1.52f, 1.46f, -0.36f), 0.34f, 0.85f},
        {glm::vec3(1.42f, 1.68f, -0.38f), 0.28f, 0.75f}
    };
    scene.addVolume(std::make_shared<BlobMedium>(wisps, glm::vec3(3.10f, 2.55f, 2.10f), 0.12f, 0.03f, true));

    Material mirror_chrome;
    mirror_chrome.diffuse = glm::vec3(0.15f);
    mirror_chrome.specular = glm::vec3(1.0f);
    mirror_chrome.shininess = 200.0f;
    mirror_chrome.reflectivity = 0.92f;
    mirror_chrome.roughness = 0.0f;
    scene.addObject(std::make_shared<Sphere>(0.30f, glm::vec3(-0.84f, 0.305f, -0.68f), mirror_chrome));

    // 6. Foreground out-of-focus Normal-Mapped Runic Medallion + Perlin 3D Bump Stone Sphere
    auto medal_data = loadMeshSafe("assets/meshes/runic_medallion.obj", true);
    Material runic_mat;
    runic_mat.diffuse = glm::vec3(0.56f, 0.44f, 0.26f);
    runic_mat.albedo_map = loadTexSafe("assets/textures/runic_seal_albedo.png", true);
    runic_mat.normal_map = loadTexSafe("assets/textures/runic_seal_normal.png", false);
    runic_mat.normal_strength = 1.5f;
    runic_mat.specular = glm::vec3(0.32f, 0.26f, 0.16f);
    runic_mat.shininess = 48.0f;
    runic_mat.reflectivity = 0.14f;
    runic_mat.roughness = 0.20f;
    if (medal_data) {
        auto medal = std::make_shared<Mesh>(medal_data, runic_mat);
        medal->setTransform(makeXform(glm::vec3(-0.60f, 0.0f, 1.38f), glm::vec3(0.60f), 28.0f));
        scene.addObject(medal);
    }

    // Smoothly shaded 3D Perlin rock/bump sphere (avoiding harsh NdotL clipping)
    Material perlin_stone;
    perlin_stone.procedural_type = ProceduralType::TERRAIN_ROCK;
    perlin_stone.color_a = glm::vec3(0.72f, 0.58f, 0.44f);
    perlin_stone.color_b = glm::vec3(0.50f, 0.39f, 0.29f);
    perlin_stone.vein_color = glm::vec3(0.32f, 0.25f, 0.19f);
    perlin_stone.specular = glm::vec3(0.24f);
    perlin_stone.shininess = 28.0f;
    perlin_stone.noise_scale = 3.2f;
    perlin_stone.turbulence_strength = 3.5f;
    perlin_stone.bump_strength = 0.12f;
    scene.addObject(std::make_shared<Sphere>(0.22f, glm::vec3(-1.35f, 0.22f, 1.15f), perlin_stone));

    // 7. Lighting:
    // Framed Standing Alchemist Brass Lantern (visible QuadAreaLight inside a dark bronze frame on back-left of table)
    Material lantern_frame;
    lantern_frame.diffuse = glm::vec3(0.20f, 0.16f, 0.12f);
    lantern_frame.specular = glm::vec3(0.45f, 0.36f, 0.22f);
    lantern_frame.shininess = 48.0f;
    lantern_frame.reflectivity = 0.30f;
    lantern_frame.roughness = 0.18f;

    // Lantern base, posts, top cap, and back housing centered around (-1.92, 0..0.90, -0.36) rotated toward table center
    const glm::mat4 l_xform = makeXform(glm::vec3(-1.92f, 0.0f, -0.36f), glm::vec3(1.0f), 62.0f);
    auto addLanternPart = [&](const glm::vec3& bmin, const glm::vec3& bmax) {
        auto bx = std::make_shared<Box>(bmin, bmax, lantern_frame);
        bx->setTransform(l_xform);
        scene.addObject(bx);
    };
    addLanternPart(glm::vec3(-0.28f, 0.00f, -0.18f), glm::vec3(0.28f, 0.08f, 0.18f));   // plinth
    addLanternPart(glm::vec3(-0.24f, 0.08f, -0.14f), glm::vec3(-0.19f, 0.82f, 0.14f)); // left post
    addLanternPart(glm::vec3( 0.19f, 0.08f, -0.14f), glm::vec3( 0.24f, 0.82f, 0.14f)); // right post
    addLanternPart(glm::vec3(-0.24f, 0.08f, -0.14f), glm::vec3( 0.24f, 0.82f, -0.09f));// back housing
    addLanternPart(glm::vec3(-0.30f, 0.82f, -0.20f), glm::vec3( 0.30f, 0.90f, 0.20f)); // cap

    // Glowing lantern front pane (QuadAreaLight transformed cleanly via corner/u/v)
    glm::vec3 l_corner = glm::vec3(l_xform * glm::vec4(-0.19f, 0.10f, 0.12f, 1.0f));
    glm::vec3 l_u      = glm::vec3(l_xform * glm::vec4( 0.38f, 0.00f, 0.00f, 0.0f));
    glm::vec3 l_v      = glm::vec3(l_xform * glm::vec4( 0.00f, 0.70f, 0.00f, 0.0f));
    scene.addAreaLight(std::make_shared<QuadAreaLight>(
        l_corner, l_u, l_v,
        glm::vec3(1.10f, 0.86f, 0.56f),
        glm::vec3(2.40f, 1.55f, 0.65f)
    ));

    // Dedicated Caustic PointLight positioned high back-right to focus bright caustics onto the sandstone mat
    scene.addLight(std::make_shared<PointLight>(
        glm::vec3(1.45f, 2.55f, -1.25f),
        glm::vec3(0.95f, 0.90f, 0.82f),
        glm::vec3(260.0f, 240.0f, 210.0f)
    ));

    return scene;
}

// ============================================================================
// MANY-LIGHT SHOWCASE SCENE: "restir_sanctum" (52 Heterogeneous Light Sources)
// Designed for HPG 2021 Spatiotemporal ReSTIR benchmarking & showcase
// ============================================================================
inline Scene buildRestirSanctum(int width, int height) {
    Scene scene;
    scene.ambient_light = glm::vec3(0.025f, 0.026f, 0.032f);
    // Low-intensity twilight studio HDR so direct lighting from the 52 emitters dominates
    scene.env_map = loadEnvSafe("assets/env/studio.hdr", 0.15f, 2.35f, 16.0f);

    scene.enable_photons = true;
    scene.floor_y = 0.0f;
    scene.floor_min_xz = glm::vec2(-4.5f, -4.5f);
    scene.floor_max_xz = glm::vec2(4.5f, 4.5f);
    scene.photon_radius = 0.095f;
    scene.photon_grid_res = 512;

    glm::vec3 eye(0.10f, 1.54f, 3.92f);
    glm::vec3 look_at(0.04f, 0.54f, -0.06f);
    float focal_dist = glm::length(look_at - eye);

    scene.camera = Camera(
        eye, look_at, glm::vec3(0.0f, 1.0f, 0.0f),
        38.0f, width, height,
        0.018f, focal_dist
    );

    // 1. Normal-mapped Slate Flagstone Tabletop (y = 0)
    Material slate_mat;
    slate_mat.diffuse = glm::vec3(0.56f, 0.57f, 0.60f);
    slate_mat.albedo_map = loadTexSafe("assets/textures/slate_tiles_albedo.png", true);
    slate_mat.normal_map = loadTexSafe("assets/textures/slate_tiles_normal.png", false);
    slate_mat.normal_strength = 1.25f;
    slate_mat.uv_scale = glm::vec2(5.5f, 5.5f);
    slate_mat.specular = glm::vec3(0.24f);
    slate_mat.shininess = 36.0f;
    slate_mat.reflectivity = 0.0f;
    scene.addObject(std::make_shared<Quad>(
        glm::vec3(-6.5f, 0.0f, 6.5f),
        glm::vec3(13.0f, 0.0f, 0.0f),
        glm::vec3(0.0f, 0.0f, -13.0f),
        slate_mat
    ));

    // Sandstone/travertine caustic tablet
    Material caustic_mat_slab;
    caustic_mat_slab.diffuse = glm::vec3(0.68f, 0.64f, 0.57f);
    caustic_mat_slab.normal_map = loadTexSafe("assets/textures/slate_tiles_normal.png", false);
    caustic_mat_slab.normal_strength = 0.25f;
    caustic_mat_slab.uv_scale = glm::vec2(2.2f, 2.2f);
    caustic_mat_slab.specular = glm::vec3(0.06f);
    caustic_mat_slab.shininess = 16.0f;
    scene.addObject(std::make_shared<Box>(
        glm::vec3(-0.15f, 0.0f, -0.25f),
        glm::vec3(1.48f, 0.014f, 1.28f),
        caustic_mat_slab
    ));

    // Ornate coaster
    Material coaster_mat;
    coaster_mat.diffuse = glm::vec3(0.75f, 0.68f, 0.58f);
    coaster_mat.albedo_map = loadTexSafe("assets/textures/ornate_relief_albedo.png", true);
    coaster_mat.normal_map = loadTexSafe("assets/textures/ornate_relief_normal.png", false);
    coaster_mat.normal_strength = 1.4f;
    coaster_mat.specular = glm::vec3(0.32f);
    coaster_mat.shininess = 48.0f;
    auto coaster = std::make_shared<Box>(
        glm::vec3(-0.68f, 0.0f, -0.55f),
        glm::vec3(0.68f, 0.045f, 0.55f),
        coaster_mat
    );
    coaster->setTransform(makeXform(glm::vec3(-0.22f, 0.0f, -0.22f), glm::vec3(1.0f), 8.0f));
    scene.addObject(coaster);

    // 2. Perlin Walnut Pedestal + Perlin Marble Bunny
    auto ped_data = loadMeshSafe("assets/meshes/fluted_pedestal.obj", true);
    Material walnut_mat;
    walnut_mat.procedural_type = ProceduralType::WOOD;
    walnut_mat.noise_scale = 2.6f;
    walnut_mat.turbulence_strength = 4.2f;
    walnut_mat.bump_strength = 0.16f;
    walnut_mat.color_a = glm::vec3(0.56f, 0.32f, 0.14f);
    walnut_mat.color_b = glm::vec3(0.26f, 0.13f, 0.05f);
    walnut_mat.vein_color = glm::vec3(0.12f, 0.06f, 0.02f);
    walnut_mat.specular = glm::vec3(0.35f);
    walnut_mat.shininess = 42.0f;
    float bunny_base_y = 0.045f;
    if (ped_data) {
        auto ped = std::make_shared<Mesh>(ped_data, walnut_mat);
        ped->setTransform(makeXform(glm::vec3(-0.22f, 0.045f, -0.24f), glm::vec3(0.95f, 0.48f, 0.95f), 12.0f));
        scene.addObject(ped);
        bunny_base_y = 0.045f + 0.48f * ped_data->local_bounds.max_pt.y;
    }

    auto bunny_data = loadMeshSafe("assets/meshes/stanford_bunny.obj", true);
    Material marble_mat;
    marble_mat.procedural_type = ProceduralType::MARBLE;
    marble_mat.noise_scale = 6.5f;
    marble_mat.turbulence_strength = 6.5f;
    marble_mat.bump_strength = 0.04f;
    marble_mat.color_a = glm::vec3(0.96f, 0.94f, 0.90f);
    marble_mat.color_b = glm::vec3(0.75f, 0.71f, 0.67f);
    marble_mat.vein_color = glm::vec3(0.08f, 0.10f, 0.15f);
    marble_mat.specular = glm::vec3(0.65f);
    marble_mat.shininess = 100.0f;
    if (bunny_data) {
        auto bunny = std::make_shared<Mesh>(bunny_data, marble_mat);
        bunny->setTransform(makeXform(glm::vec3(-0.22f, bunny_base_y, -0.24f), glm::vec3(0.88f), -18.0f));
        scene.addObject(bunny);
    }

    // 3. Clear & Amber Glass Caustic Orbs
    Material clear_glass;
    clear_glass.is_dielectric = true;
    clear_glass.ior = 1.54f;
    clear_glass.absorption_sigma = glm::vec3(0.015f, 0.012f, 0.010f);
    clear_glass.cast_caustic = true;
    scene.addObject(std::make_shared<Sphere>(0.40f, glm::vec3(0.72f, 0.405f, 0.28f), clear_glass));
    scene.addCausticTarget(glm::vec3(0.72f, 0.405f, 0.28f), 0.42f);

    Material amber_glass;
    amber_glass.is_dielectric = true;
    amber_glass.ior = 1.55f;
    amber_glass.absorption_sigma = glm::vec3(0.10f, 0.68f, 2.30f);
    amber_glass.cast_caustic = true;
    scene.addObject(std::make_shared<Sphere>(0.25f, glm::vec3(0.16f, 0.255f, 0.66f), amber_glass));
    scene.addCausticTarget(glm::vec3(0.16f, 0.255f, 0.66f), 0.26f);

    // 4. Emerald Beer-Lambert Flask + Chrome Sphere + Brushed Brass Goblet
    auto flask_data = loadMeshSafe("assets/meshes/alchemist_flask.obj", true);
    Material emerald_glass;
    emerald_glass.is_dielectric = true;
    emerald_glass.ior = 1.51f;
    emerald_glass.absorption_sigma = glm::vec3(2.3f, 0.14f, 1.7f);
    emerald_glass.cast_caustic = false;
    if (flask_data) {
        auto flask = std::make_shared<Mesh>(flask_data, emerald_glass);
        flask->setTransform(makeXform(glm::vec3(-1.14f, 0.005f, 0.34f), glm::vec3(0.95f), 15.0f));
        scene.addObject(flask);
    }

    auto goblet_data = loadMeshSafe("assets/meshes/alchemist_goblet.obj", true);
    Material brushed_brass;
    brushed_brass.diffuse = glm::vec3(0.90f, 0.64f, 0.20f);
    brushed_brass.specular = glm::vec3(1.0f, 0.82f, 0.40f);
    brushed_brass.shininess = 90.0f;
    brushed_brass.reflectivity = 0.62f;
    brushed_brass.roughness = 0.13f;
    if (goblet_data) {
        auto goblet = std::make_shared<Mesh>(goblet_data, brushed_brass);
        goblet->setTransform(makeXform(glm::vec3(1.48f, 0.0f, -0.32f), glm::vec3(0.94f)));
        scene.addObject(goblet);
    }

    Material mirror_chrome;
    mirror_chrome.diffuse = glm::vec3(0.15f);
    mirror_chrome.specular = glm::vec3(1.0f);
    mirror_chrome.shininess = 200.0f;
    mirror_chrome.reflectivity = 0.92f;
    mirror_chrome.roughness = 0.0f;
    scene.addObject(std::make_shared<Sphere>(0.30f, glm::vec3(-0.84f, 0.305f, -0.68f), mirror_chrome));

    // 5. Foreground Runic Medallion + Perlin Sandstone Orb
    auto medal_data = loadMeshSafe("assets/meshes/runic_medallion.obj", true);
    Material runic_mat;
    runic_mat.diffuse = glm::vec3(0.56f, 0.44f, 0.26f);
    runic_mat.albedo_map = loadTexSafe("assets/textures/runic_seal_albedo.png", true);
    runic_mat.normal_map = loadTexSafe("assets/textures/runic_seal_normal.png", false);
    runic_mat.normal_strength = 1.5f;
    runic_mat.specular = glm::vec3(0.32f, 0.26f, 0.16f);
    runic_mat.shininess = 48.0f;
    runic_mat.reflectivity = 0.14f;
    runic_mat.roughness = 0.20f;
    if (medal_data) {
        auto medal = std::make_shared<Mesh>(medal_data, runic_mat);
        medal->setTransform(makeXform(glm::vec3(-0.60f, 0.0f, 1.38f), glm::vec3(0.60f), 28.0f));
        scene.addObject(medal);
    }

    Material perlin_stone;
    perlin_stone.procedural_type = ProceduralType::TERRAIN_ROCK;
    perlin_stone.color_a = glm::vec3(0.72f, 0.58f, 0.44f);
    perlin_stone.color_b = glm::vec3(0.50f, 0.39f, 0.29f);
    perlin_stone.vein_color = glm::vec3(0.32f, 0.25f, 0.19f);
    perlin_stone.specular = glm::vec3(0.24f);
    perlin_stone.shininess = 28.0f;
    perlin_stone.noise_scale = 3.2f;
    perlin_stone.turbulence_strength = 3.5f;
    perlin_stone.bump_strength = 0.12f;
    scene.addObject(std::make_shared<Sphere>(0.22f, glm::vec3(-1.35f, 0.22f, 1.15f), perlin_stone));

    // 6. 52 Heterogeneous Light Sources:
    // (A) 2 QuadAreaLights: framed warm bronze lantern (left) + cool moonlight skylight panel (upper right)
    Material lantern_frame;
    lantern_frame.diffuse = glm::vec3(0.20f, 0.16f, 0.12f);
    lantern_frame.specular = glm::vec3(0.45f, 0.36f, 0.22f);
    lantern_frame.shininess = 48.0f;
    lantern_frame.reflectivity = 0.30f;
    lantern_frame.roughness = 0.18f;
    const glm::mat4 l_xform = makeXform(glm::vec3(-1.92f, 0.0f, -0.36f), glm::vec3(1.0f), 62.0f);
    auto addLanternPart = [&](const glm::vec3& bmin, const glm::vec3& bmax) {
        auto bx = std::make_shared<Box>(bmin, bmax, lantern_frame);
        bx->setTransform(l_xform);
        scene.addObject(bx);
    };
    addLanternPart(glm::vec3(-0.28f, 0.00f, -0.18f), glm::vec3(0.28f, 0.08f, 0.18f));
    addLanternPart(glm::vec3(-0.24f, 0.08f, -0.14f), glm::vec3(-0.19f, 0.82f, 0.14f));
    addLanternPart(glm::vec3( 0.19f, 0.08f, -0.14f), glm::vec3( 0.24f, 0.82f, 0.14f));
    addLanternPart(glm::vec3(-0.24f, 0.08f, -0.14f), glm::vec3( 0.24f, 0.82f, -0.09f));
    addLanternPart(glm::vec3(-0.30f, 0.82f, -0.20f), glm::vec3( 0.30f, 0.90f, 0.20f));

    glm::vec3 l_corner = glm::vec3(l_xform * glm::vec4(-0.19f, 0.10f, 0.12f, 1.0f));
    glm::vec3 l_u      = glm::vec3(l_xform * glm::vec4( 0.38f, 0.00f, 0.00f, 0.0f));
    glm::vec3 l_v      = glm::vec3(l_xform * glm::vec4( 0.00f, 0.70f, 0.00f, 0.0f));
    scene.addAreaLight(std::make_shared<QuadAreaLight>(
        l_corner, l_u, l_v,
        glm::vec3(0.60f, 0.42f, 0.22f),
        glm::vec3(2.40f, 1.55f, 0.65f)
    ));

    // Cool moonlight skylight panel upper-right
    scene.addAreaLight(std::make_shared<QuadAreaLight>(
        glm::vec3(1.15f, 1.85f, -2.35f),
        glm::vec3(1.15f, 0.00f, 0.20f),
        glm::vec3(0.00f, 0.55f, 0.15f),
        glm::vec3(0.32f, 0.44f, 0.72f),
        glm::vec3(1.15f, 1.55f, 2.60f)
    ));

    // (B) 18 Visible SphereAreaLights (floating arcane orbs & candle flames in warm gold, emerald, sapphire, violet, ruby)
    struct OrbSpec {
        glm::vec3 pos;
        float radius;
        glm::vec3 color;
    };
    const OrbSpec orbs[18] = {
        {{-2.15f, 1.15f, -1.25f}, 0.070f, {1.00f, 0.68f, 0.24f}}, // warm gold
        {{-1.55f, 1.38f, -1.55f}, 0.060f, {0.25f, 0.95f, 0.55f}}, // emerald
        {{-0.95f, 1.48f, -1.75f}, 0.075f, {0.35f, 0.62f, 1.00f}}, // sapphire
        {{-0.35f, 1.62f, -1.65f}, 0.055f, {0.78f, 0.36f, 1.00f}}, // violet
        {{ 0.25f, 1.55f, -1.80f}, 0.065f, {1.00f, 0.28f, 0.35f}}, // ruby
        {{ 0.85f, 1.42f, -1.60f}, 0.070f, {1.00f, 0.72f, 0.26f}}, // gold
        {{ 1.65f, 1.28f, -1.25f}, 0.065f, {0.28f, 0.90f, 0.62f}}, // emerald
        {{ 2.20f, 1.10f, -0.85f}, 0.075f, {0.40f, 0.68f, 1.00f}}, // sapphire
        {{-2.35f, 0.62f,  0.45f}, 0.055f, {1.00f, 0.58f, 0.20f}}, // amber candle left
        {{-1.68f, 0.46f,  0.85f}, 0.048f, {1.00f, 0.32f, 0.30f}}, // ruby candle front-left
        {{ 1.88f, 0.52f,  0.65f}, 0.055f, {0.76f, 0.42f, 1.00f}}, // violet candle right
        {{ 1.22f, 0.26f,  1.25f}, 0.045f, {1.00f, 0.74f, 0.30f}}, // gold orb front-right
        {{-0.05f, 0.16f,  1.45f}, 0.046f, {0.28f, 0.92f, 0.68f}}, // emerald orb front-center
        {{-1.25f, 1.08f, -0.45f}, 0.052f, {0.95f, 0.45f, 0.85f}}, // magenta wisp
        {{ 0.65f, 1.18f, -0.65f}, 0.050f, {1.00f, 0.80f, 0.38f}}, // golden wisp
        {{-0.48f, 1.12f, -0.95f}, 0.058f, {0.36f, 0.74f, 1.00f}}, // arcane blue
        {{ 2.45f, 1.48f, -1.95f}, 0.080f, {1.00f, 0.64f, 0.25f}}, // background gold
        {{-2.65f, 1.52f, -2.05f}, 0.080f, {0.70f, 0.38f, 1.00f}}, // background violet
    };
    for (const auto& o : orbs) {
        const float hemi_area = 2.0f * PI * o.radius * o.radius;
        const glm::vec3 rad = o.color * (0.09f / std::max(hemi_area, 1e-4f));
        const glm::vec3 vis = o.color * 2.4f;
        scene.addAreaLight(std::make_shared<SphereAreaLight>(o.pos, o.radius, rad, vis, 1.2f));
    }

    // (C) 32 PointLights (falloff = 1.8f, distributed across [-3.5..3.5] x [0.2..2.8] x [-3.0..2.2])
    const glm::vec3 palette[6] = {
        {0.34f, 0.22f, 0.10f}, // warm amber
        {0.10f, 0.28f, 0.18f}, // emerald glint
        {0.12f, 0.20f, 0.36f}, // sapphire rim
        {0.26f, 0.12f, 0.34f}, // violet rim
        {0.32f, 0.10f, 0.12f}, // ruby glint
        {0.30f, 0.28f, 0.24f}, // neutral studio glint
    };
    for (int i = 0; i < 32; ++i) {
        if (i == 0) {
            // Caustic-casting overhead point light
            scene.addLight(std::make_shared<PointLight>(
                glm::vec3(1.45f, 2.55f, -1.25f),
                glm::vec3(0.42f, 0.39f, 0.34f),
                glm::vec3(165.0f, 150.0f, 130.0f),
                1.8f
            ));
            continue;
        }
        const float fx = static_cast<float>((i * 7) % 11) / 10.0f;
        const float fy = static_cast<float>((i * 5) % 9) / 8.0f;
        const float fz = static_cast<float>((i * 3) % 13) / 12.0f;
        const glm::vec3 p(
            -3.4f + fx * 6.8f,
             0.35f + fy * 2.35f,
            -2.9f + fz * 4.9f
        );
        const glm::vec3 c = palette[i % 6];
        scene.addLight(std::make_shared<PointLight>(p, c, glm::vec3(0.0f), 1.8f));
    }

    return scene;
}

inline Scene buildSceneByName(const std::string& name, int& width, int& height) {
    if (name == "hero") {
        return buildHeroScene(width, height);
    } else if (name == "restir_sanctum") {
        return buildRestirSanctum(width, height);
    } else if (name == "sanity_normal_off") {
        return buildSanityNormalScene(0, width, height);
    } else if (name == "sanity_normal_flat") {
        return buildSanityNormalScene(1, width, height);
    } else if (name == "sanity_normal_bump") {
        return buildSanityNormalScene(2, width, height);
    } else if (name == "comp_normal_detail") {
        return buildCompNormalDetail(width, height);
    } else if (name == "comp_stochastic") {
        return buildCompStochastic(width, height);
    } else if (name == "comp_glossy") {
        return buildCompGlossy(width, height);
    } else if (name == "comp_env") {
        return buildCompEnv(width, height);
    } else if (name == "comp_caustic") {
        return buildCompCaustic(width, height);
    } else if (name == "comp_media") {
        return buildCompMedia(width, height);
    } else if (name == "comp_perlin") {
        return buildCompPerlin(width, height);
    }
    std::cerr << "[Scenes] Unknown scene '" << name << "', defaulting to 'hero'.\n";
    return buildHeroScene(width, height);
}

} // namespace Scenes

#endif /* Scenes_h */
