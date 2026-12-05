#ifndef METAL_RENDERER_H
#define METAL_RENDERER_H

#include "Core.h"
#include "GpuSceneUploader.h"
#include "GpuTypes.h"
#include "Image.h"
#include "Renderer.h"

#include <cstdint>
#include <functional>
#include <memory>
#include <string>

#ifdef __OBJC__
@protocol MTLTexture;
@protocol CAMetalDrawable;
#endif

enum class ReSTIRMode : uint32_t {
    OFF      = 0u, // Brute-force all lights
    NAIVE1   = 1u, // Naive 1-light uniform baseline
    RIS      = 2u, // RIS + initial visibility
    TEMPORAL = 3u, // RIS + temporal reuse
    FULL     = 4u  // Full HPG 2021 spatiotemporal ReSTIR
};

enum class UpscaleMode : uint32_t {
    DYNAMIC = 0u, // Motion scale + MetalFX while moving, 1.0x native progressive when stationary
    METALFX = 1u, // Always render at render_scale + MTLFXTemporalScaler
    OFF     = 2u  // Always 1.0x native resolution without MetalFX
};

enum class AnalyticRTMode : uint32_t {
    AUTO = 0u, // Enable unified HW BBox TLAS when Apple9+ HW RT OR >48 bounded analytics
    ON   = 1u, // Force unified HW BBox TLAS for bounded analytic primitives
    OFF  = 2u  // Force analytical loop + triangle-only TLAS
};

enum class DenoiserMode : uint32_t {
    AUTO    = 0u,
    METALFX = 1u,
    NEURAL  = 2u,
    BOTH    = 3u,
    OFF     = 4u
};

struct GpuHardwareCaps {
    uint32_t apple_family = 7u;
    bool supports_metal3 = false;
    bool supports_metal4 = false;
    bool has_hw_raytracing = false;
    bool has_neural_accelerators = false;
    bool supports_metalfx = false;
    bool supports_metalfx_denoiser = false;
    uint32_t msl_version_code = 300u;
    std::string msl_version_str = "3.0";
};

inline const char* restirModeLabel(ReSTIRMode mode) {
    switch (mode) {
        case ReSTIRMode::OFF:      return "Brute Force";
        case ReSTIRMode::NAIVE1:   return "Naive 1-Light";
        case ReSTIRMode::RIS:      return "RIS + Vis";
        case ReSTIRMode::TEMPORAL: return "Temporal ReSTIR";
        case ReSTIRMode::FULL:     return "FULL ST ReSTIR";
    }
    return "Unknown";
}

inline const char* upscaleModeLabel(UpscaleMode mode) {
    switch (mode) {
        case UpscaleMode::DYNAMIC: return "DYNAMIC";
        case UpscaleMode::METALFX: return "MetalFX";
        case UpscaleMode::OFF:     return "OFF";
    }
    return "Unknown";
}

inline const char* analyticRTModeLabel(AnalyticRTMode mode) {
    switch (mode) {
        case AnalyticRTMode::AUTO: return "AUTO";
        case AnalyticRTMode::ON:   return "ON";
        case AnalyticRTMode::OFF:  return "OFF";
    }
    return "Unknown";
}

inline const char* denoiserModeLabel(DenoiserMode mode) {
    switch (mode) {
        case DenoiserMode::AUTO:    return "AUTO";
        case DenoiserMode::METALFX: return "MetalFX";
        case DenoiserMode::NEURAL:  return "Neural";
        case DenoiserMode::BOTH:    return "Both";
        case DenoiserMode::OFF:     return "OFF";
    }
    return "Unknown";
}

struct CameraState {
    glm::vec3 eye{0.0f, 1.5f, 4.0f};
    glm::vec3 forward{0.0f, 0.0f, -1.0f};
    glm::vec3 right{1.0f, 0.0f, 0.0f};
    glm::vec3 up{0.0f, 1.0f, 0.0f};
    float half_width = 0.57735f;
    float half_height = 0.32476f;
    float aperture_radius = 0.0f;
    float focal_distance = 4.0f;
    float yaw_rad = -1.5707963f;
    float pitch_rad = 0.0f;
    float fov_deg = 40.0f;

    static CameraState fromCamera(const Camera& cam) {
        CameraState st;
        st.eye = cam.getEye();
        st.forward = glm::normalize(cam.getForward());
        st.right = glm::normalize(cam.getRight());
        st.up = glm::normalize(cam.getUp());
        st.half_width = cam.getHalfWidth();
        st.half_height = cam.getHalfHeight();
        st.aperture_radius = cam.getApertureRadius();
        st.focal_distance = cam.getFocalDistance();
        st.fov_deg = cam.getFovDeg();
        st.pitch_rad = std::asin(glm::clamp(st.forward.y, -0.9999f, 0.9999f));
        st.yaw_rad = std::atan2(st.forward.z, st.forward.x);
        return st;
    }

    void updateBasisFromYawPitch() {
        constexpr float max_pitch = 1.553343f; // ~89 deg
        pitch_rad = glm::clamp(pitch_rad, -max_pitch, max_pitch);
        const float cp = std::cos(pitch_rad);
        forward = glm::normalize(glm::vec3(
            cp * std::cos(yaw_rad),
            std::sin(pitch_rad),
            cp * std::sin(yaw_rad)
        ));
        glm::vec3 world_up(0.0f, 1.0f, 0.0f);
        right = glm::normalize(glm::cross(forward, world_up));
        up = glm::normalize(glm::cross(right, forward));
    }

    void setAspect(int width, int height) {
        const float w = static_cast<float>(std::max(1, width));
        const float h = static_cast<float>(std::max(1, height));
        half_height = std::tan(glm::radians(fov_deg) * 0.5f);
        half_width = (w / h) * half_height;
    }

    Ray centerRay() const {
        return Ray(eye, forward);
    }
};

struct RenderSettings {
    int spp_per_frame = 1;
    int max_depth = 5;
    bool enable_dof = true;
    bool enable_volumes = true;
    bool enable_accumulation = true;
    ToneMapMode tone_map = ToneMapMode::ACES;
    float exposure = 1.0f;
    float gamma = 2.2f;

    ReSTIRMode restir_mode = ReSTIRMode::FULL;
    uint32_t restir_m_init = 12u;
    uint32_t restir_m_temporal_cap = 20u;
    uint32_t restir_spatial_neighbors = 4u;
    float restir_spatial_radius = 14.0f;
    bool restir_initial_vis = true;

    UpscaleMode upscale_mode = UpscaleMode::DYNAMIC;
    float render_scale = 0.25f;

    bool enable_perceptual_foveation = true;
    bool enable_low_latency_motion = true;
    AnalyticRTMode analytic_rt_mode = AnalyticRTMode::AUTO;
    DenoiserMode denoiser_mode = DenoiserMode::AUTO;
    glm::vec2 gaze_uv{0.5f, 0.5f};
    bool in_motion = false;
};

class MetalRenderer {
public:
    MetalRenderer();
    ~MetalRenderer();

    MetalRenderer(const MetalRenderer&) = delete;
    MetalRenderer& operator=(const MetalRenderer&) = delete;

    bool initialize(std::string& out_error);
    void uploadScene(const Scene& scene);
    void updateDynamicScene(const GPUSceneData& dyn_packed);
    void setHudState(const GPUHudUniforms& hud);
    void resize(int width, int height);
    void resetTemporalHistory();
    void resetMetalFXHistory();

    int width() const;
    int height() const;
    bool supportsMetalFX() const;
    bool isUsingSpatialCascade() const;
    GpuHardwareCaps hardwareCaps() const;
    std::string deviceName() const;
    size_t sceneGPUMemoryBytes() const;

#ifdef __OBJC__
    void encodeFrameToDrawable(id<MTLTexture> drawable_tex,
                               id<CAMetalDrawable> drawable,
                               const CameraState& cam,
                               const RenderSettings& settings,
                               uint32_t frame_index,
                               bool use_metalfx,
                               float active_scale,
                               void (^completion_handler)(double gpu_ms));
#endif

    double renderHeadless(int num_frames,
                          const CameraState& cam,
                          const RenderSettings& settings,
                          double& out_avg_gpu_ms,
                          double* out_avg_latency_ms = nullptr,
                          const std::function<void(uint32_t frame_idx, double dt, CameraState&, RenderSettings&)>& step_cb = {});

    bool savePNG(const std::string& path);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

#endif // METAL_RENDERER_H
