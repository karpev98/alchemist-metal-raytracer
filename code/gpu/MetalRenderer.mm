#import "MetalRenderer.h"
#import "GpuSceneUploader.h"
#import "GpuTypes.h"
#import "third_party/stb_image_write.h"

#import <Cocoa/Cocoa.h>
#import <Metal/Metal.h>
#import <MetalFX/MetalFX.h>
#import <QuartzCore/CAMetalLayer.h>
#import <simd/simd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <mach-o/dyld.h>
#include <sstream>
#include <utility>
#include <vector>

namespace {

std::string executableDir() {
    uint32_t size = 0;
    _NSGetExecutablePath(nullptr, &size);
    std::string buf(size, '\0');
    if (_NSGetExecutablePath(buf.data(), &size) != 0) {
        return ".";
    }
    std::filesystem::path p(buf.c_str());
    return p.parent_path().string();
}

bool readFileText(const std::string& path, std::string& out_text) {
    std::ifstream ifs(path, std::ios::in | std::ios::binary);
    if (!ifs.is_open()) return false;
    std::ostringstream oss;
    oss << ifs.rdbuf();
    out_text = oss.str();
    return true;
}

bool locateShaderFile(const std::string& filename, std::string& out_path, std::string& out_text) {
    const std::string exe_dir = executableDir();
    const std::string src_dir = std::filesystem::path(__FILE__).parent_path().string();

    std::vector<std::string> candidates = {
        "code/gpu/" + filename,
        "../code/gpu/" + filename,
        exe_dir + "/../code/gpu/" + filename,
        exe_dir + "/" + filename,
        src_dir + "/" + filename
    };

    NSString* bundleRes = [[NSBundle mainBundle] resourcePath];
    if (bundleRes) {
        candidates.push_back(std::string([bundleRes UTF8String]) + "/" + filename);
    }

    for (const auto& c : candidates) {
        if (readFileText(c, out_text)) {
            out_path = c;
            return true;
        }
    }
    return false;
}

inline uint16_t floatToHalf(float f) {
#if defined(__aarch64__) || defined(__arm64__)
    __fp16 h = static_cast<__fp16>(f);
    uint16_t bits;
    std::memcpy(&bits, &h, sizeof(uint16_t));
    return bits;
#else
    uint32_t x;
    std::memcpy(&x, &f, sizeof(x));
    uint32_t sign = (x >> 16) & 0x8000u;
    int32_t exp = static_cast<int32_t>((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = x & 0x7FFFFFu;
    if (exp <= 0) return static_cast<uint16_t>(sign);
    if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | (mant >> 13));
#endif
}

inline float haltonSeq(uint32_t index, uint32_t base) {
    float f = 1.0f;
    float r = 0.0f;
    uint32_t i = index;
    while (i > 0u) {
        f /= static_cast<float>(base);
        r += f * static_cast<float>(i % base);
        i /= base;
    }
    return r;
}

template <typename T>
id<MTLBuffer> makePrivateBuffer(id<MTLDevice> device,
                                id<MTLBlitCommandEncoder> blit,
                                std::vector<id<MTLBuffer>>& staging_keepalive,
                                const std::vector<T>& vec,
                                size_t& accum_bytes) {
    const size_t raw_bytes = vec.size() * sizeof(T);
    const size_t alloc_bytes = std::max<size_t>(raw_bytes, 16u);
    id<MTLBuffer> priv = [device newBufferWithLength:alloc_bytes options:MTLResourceStorageModePrivate];
    id<MTLBuffer> stg = nil;
    if (raw_bytes > 0) {
        stg = [device newBufferWithBytes:vec.data() length:alloc_bytes options:MTLResourceStorageModeShared];
    } else {
        stg = [device newBufferWithLength:alloc_bytes options:MTLResourceStorageModeShared];
        if (stg) std::memset([stg contents], 0, alloc_bytes);
    }
    [blit copyFromBuffer:stg sourceOffset:0 toBuffer:priv destinationOffset:0 size:alloc_bytes];
    staging_keepalive.push_back(stg);
    accum_bytes += alloc_bytes;
    return priv;
}

} // namespace

struct MetalRenderer::Impl {
    id<MTLDevice> device = nil;
    id<MTLCommandQueue> queue = nil;
    id<MTLLibrary> library = nil;

    // Compute pipelines
    id<MTLComputePipelineState> brute_force_pipeline = nil;
    id<MTLComputePipelineState> restir_init_pipeline = nil;
    id<MTLComputePipelineState> restir_temp_pipeline = nil;
    id<MTLComputePipelineState> restir_spatial_pipeline = nil;
    id<MTLComputePipelineState> restir_direct_shade_pipeline = nil;
    id<MTLComputePipelineState> wf_build_indirect_args_pipeline = nil;
    id<MTLComputePipelineState> wf_glossy_pipeline = nil;
    id<MTLComputePipelineState> wf_glass_pipeline = nil;
    id<MTLComputePipelineState> wf_resolve_glass_pipeline = nil;
    id<MTLComputePipelineState> extract_denoiser_guides_pipeline = nil;
    id<MTLComputePipelineState> neural_reconstruct_pipeline = nil;
    id<MTLComputePipelineState> present_accum_pipeline = nil;
    id<MTLComputePipelineState> present_tonemap_pipeline = nil;
    id<MTLComputePipelineState> hud_overlay_pipeline = nil;

    // Depth32Float render pipeline for MetalFX
    id<MTLRenderPipelineState> depth_pipeline = nil;
    id<MTLDepthStencilState> depth_state = nil;

    // MetalFX temporal + optional spatial cascade (lazily sized to exact input resolution in_w x in_h)
    id<MTLFXTemporalScaler> fx_scaler = nil;
    id<MTLFXSpatialScaler> fx_spatial_scaler = nil;
#if defined(__MAC_26_0)
    id<MTLFXTemporalDenoisedScaler> fx_denoised_scaler API_AVAILABLE(macos(26.0)) = nil;
#endif
    bool supports_metalfx = false;
    bool fx_needs_reset = true;
    bool fx_use_spatial_cascade = false;
    bool fx_using_denoised_scaler = false;
    int fx_in_w = 0;
    int fx_in_h = 0;
    int fx_mid_w = 0;
    int fx_mid_h = 0;

    // Output & intermediate textures
    id<MTLTexture> raw_hdr_tex = nil;     // RGBA16Float (width x height, 1.0x native path)
    id<MTLTexture> raw_neural_tex = nil;  // RGBA16Float (width x height, native Neural Ray-Recon output)
    id<MTLTexture> fx_color_tex = nil;    // RGBA16Float (fx_in_w x fx_in_h, MetalFX input)
    id<MTLTexture> fx_neural_tex = nil;   // RGBA16Float (fx_in_w x fx_in_h, MetalFX Neural Ray-Recon output)
    id<MTLTexture> fx_depth_tex = nil;    // Depth32Float (fx_in_w x fx_in_h, MetalFX depth)
    id<MTLTexture> fx_motion_tex = nil;   // RG16Float (fx_in_w x fx_in_h, MetalFX motion)
    id<MTLTexture> fx_diff_alb_tex = nil; // RGBA16Float (fx_in_w x fx_in_h, DenoisedScaler diffuse albedo)
    id<MTLTexture> fx_spec_alb_tex = nil; // RGBA16Float (fx_in_w x fx_in_h, DenoisedScaler specular albedo)
    id<MTLTexture> fx_normal_tex = nil;   // RGBA16Float (fx_in_w x fx_in_h, DenoisedScaler world normal)
    id<MTLTexture> fx_rough_tex = nil;    // R16Float (fx_in_w x fx_in_h, DenoisedScaler roughness)
    id<MTLTexture> fx_exposure_tex = nil; // R16Float (1x1 = 1.0h, DenoisedScaler fixed preExposure=1)
    id<MTLTexture> fx_mid_tex = nil;      // RGBA16Float (fx_mid_w x fx_mid_h, Temporal->Spatial intermediate)
    id<MTLTexture> fx_output_tex = nil;   // RGBA16Float (width x height, MetalFX output)
    id<MTLTexture> accum_tex = nil;       // RGBA32Float (width x height, 1.0x progressive accumulation)
    id<MTLTexture> out_tex = nil;         // BGRA8Unorm (width x height, display & PNG capture)

    // Hardware scene textures (MTLStorageModePrivate)
    id<MTLTexture> scene_tex_array = nil;
    id<MTLTexture> env_tex = nil;
    id<MTLTexture> caustic_tex = nil;

    int width = 0;
    int height = 0;

    // Native Metal RT Acceleration Structures
    std::vector<id<MTLAccelerationStructure>> blas_list;
    id<MTLAccelerationStructure> tlas = nil;
    id<MTLFunction> isect_sphere_fn = nil;
    id<MTLFunction> isect_box_fn = nil;
    id<MTLFunction> isect_quad_fn = nil;
    id<MTLIntersectionFunctionTable> ift_brute_force = nil;
    id<MTLIntersectionFunctionTable> ift_restir_init = nil;
    id<MTLIntersectionFunctionTable> ift_restir_direct = nil;
    id<MTLIntersectionFunctionTable> ift_wf_glossy = nil;
    id<MTLIntersectionFunctionTable> ift_wf_glass = nil;

    // Private Scene Buffers
    id<MTLBuffer> instance_to_obj_buf = nil;
    id<MTLBuffer> objects_buf = nil;
    id<MTLBuffer> analytic_obj_indices_buf = nil;
    id<MTLBuffer> analytic_emitter_indices_buf = nil;
    id<MTLBuffer> tri_shading_buf = nil;
    id<MTLBuffer> vertices_buf = nil;
    id<MTLBuffer> tri_indices_buf = nil;
    id<MTLBuffer> materials_buf = nil;
    id<MTLBuffer> lights_buf = nil;
    id<MTLBuffer> alias_table_buf = nil;
    id<MTLBuffer> analytic_glass_indices_buf = nil;
    id<MTLBuffer> mesh_media_buf = nil;
    id<MTLBuffer> blob_media_buf = nil;
    id<MTLBuffer> blobs_buf = nil;
    id<MTLBuffer> perlin_tables_buf = nil;

    // Wavefront ReSTIR + 2-Queue Glossy/Glass Buffers
    id<MTLBuffer> gbuffer_buf[2] = {nil, nil};
    id<MTLBuffer> init_reservoir_buf = nil;
    id<MTLBuffer> prev_reservoir_buf = nil;
    id<MTLBuffer> temp_reservoir_buf = nil;
    id<MTLBuffer> spatial_reservoir_buf = nil;
    id<MTLBuffer> glossy_queue_buf = nil;
    id<MTLBuffer> glass_pixel_list_buf = nil;
    id<MTLBuffer> glass_ray_queue_buf = nil;
    id<MTLBuffer> wf_pixel_rgb_buf = nil;
    id<MTLBuffer> wf_counters_buf = nil;
    id<MTLBuffer> wf_indirect_args_buf = nil;

    // 4-Slot Shared Dynamic Ring & Inline TLAS + HUD
    static constexpr int kDynRing = 4;
    NSArray<id<MTLAccelerationStructure>>* blas_ns_array = nil;
    size_t dyn_inst_count = 0;
    id<MTLBuffer> dyn_objects_buf[kDynRing] = {nil, nil, nil, nil};
    id<MTLBuffer> dyn_materials_buf[kDynRing] = {nil, nil, nil, nil};
    id<MTLBuffer> dyn_lights_buf[kDynRing] = {nil, nil, nil, nil};
    id<MTLBuffer> dyn_alias_buf[kDynRing] = {nil, nil, nil, nil};
    id<MTLBuffer> dyn_inst_buf[kDynRing] = {nil, nil, nil, nil};
    id<MTLAccelerationStructure> dyn_tlas[kDynRing] = {nil, nil, nil, nil};
    id<MTLBuffer> dyn_tlas_scratch[kDynRing] = {nil, nil, nil, nil};
    int dyn_ring_slot = 0;
    bool has_dynamic_override = false;
    bool dyn_dirty_for_next_frame = false;
    GPUHudUniforms hud_state{};

    int gbuf_curr_idx = 0;
    bool has_prev_frame = false;
    CameraState prev_cam;
    uint32_t prev_render_w = 0u;
    uint32_t prev_render_h = 0u;
    uint32_t rng_frame_counter = 0u;
    uint32_t jitter_counter = 0u;
    bool out_tex_dirty = false;
    bool last_used_metalfx = false;
    GPUUniforms last_presented_uniforms{};

    size_t scene_gpu_bytes = 0;

    // Scene metadata
    GpuHardwareCaps caps{};
    uint32_t num_analytic_bounded = 0;
    uint32_t num_analytic_infinite = 0;
    uint32_t num_analytic_emitters = 0;
    uint32_t num_lights = 0;
    uint32_t num_mesh_media = 0;
    uint32_t num_blob_media = 0;
    uint32_t num_analytic_glass = 0;
    bool has_tlas_meshes = false;
    bool has_mesh_glass = false;
    bool has_any_volumes = false;
    bool has_env_tex = false;
    bool has_caustic_tex = false;
    glm::vec3 vol_union_bmin{1e30f};
    glm::vec3 vol_union_bmax{-1e30f};
    glm::vec3 mesh_glass_bmin{1e30f};
    glm::vec3 mesh_glass_bmax{-1e30f};

    glm::vec3 ambient_light{0.06f};
    glm::vec3 background_color{0.0f};
    float env_intensity = 1.0f;
    float env_rotation_rad = 0.0f;
    float env_max_radiance = 25.0f;
    bool enable_photons = false;
    float floor_y = 0.0f;
    glm::vec2 floor_min_xz{-8.0f, -8.0f};
    glm::vec2 floor_max_xz{8.0f, 8.0f};

    void resolveDenoiserFlags(const RenderSettings& settings,
                              bool use_metalfx_upscale,
                              bool& out_metalfx_denoised,
                              bool& out_neural_rr) const {
        out_metalfx_denoised = false;
        out_neural_rr = false;
        if (settings.restir_mode == ReSTIRMode::OFF) return;

        switch (settings.denoiser_mode) {
            case DenoiserMode::OFF:
                break;
            case DenoiserMode::METALFX:
                out_metalfx_denoised = caps.supports_metalfx_denoiser;
                break;
            case DenoiserMode::NEURAL:
                out_neural_rr = (neural_reconstruct_pipeline != nil);
                break;
            case DenoiserMode::BOTH:
                out_metalfx_denoised = caps.supports_metalfx_denoiser;
                out_neural_rr = (neural_reconstruct_pipeline != nil);
                break;
            case DenoiserMode::AUTO:
                if (caps.has_neural_accelerators) {
                    out_metalfx_denoised = caps.supports_metalfx_denoiser && (settings.upscale_mode != UpscaleMode::OFF);
                    out_neural_rr = (neural_reconstruct_pipeline != nil) &&
                                    (use_metalfx_upscale || settings.in_motion || settings.spp_per_frame == 1);
                } else if (caps.supports_metalfx_denoiser && (settings.upscale_mode != UpscaleMode::OFF) && use_metalfx_upscale) {
                    out_metalfx_denoised = true;
                } else if (!caps.supports_metalfx_denoiser && settings.in_motion && settings.spp_per_frame == 1) {
                    out_neural_rr = (neural_reconstruct_pipeline != nil);
                }
                break;
        }
    }

    GPUUniforms buildUniforms(const CameraState& cam,
                              const RenderSettings& settings,
                              int render_w,
                              int render_h,
                              uint32_t accum_frame_index,
                              uint32_t spp_in_dispatch,
                              uint32_t rng_frame,
                              float jx,
                              float jy,
                              bool use_jitter,
                              bool use_metalfx,
                              bool active_neural_rr) const {
        GPUUniforms u{};
        u.camera_eye = glm::vec4(cam.eye, cam.aperture_radius);
        u.camera_forward = glm::vec4(cam.forward, cam.focal_distance);
        u.camera_right = glm::vec4(cam.right, cam.half_width);
        u.camera_up = glm::vec4(cam.up, cam.half_height);

        const CameraState& pc = has_prev_frame ? prev_cam : cam;
        u.prev_camera_eye = glm::vec4(pc.eye, 0.0f);
        u.prev_camera_forward = glm::vec4(pc.forward, 0.0f);
        u.prev_camera_right = glm::vec4(pc.right, pc.half_width);
        u.prev_camera_up = glm::vec4(pc.up, pc.half_height);

        u.ambient_env = glm::vec4(ambient_light, env_intensity);
        u.background_env = glm::vec4(background_color, env_rotation_rad);
        u.caustic_bounds = glm::vec4(floor_min_xz.x, floor_min_xz.y, floor_max_xz.x, floor_max_xz.y);
        u.caustic_params = glm::vec4(floor_y, env_max_radiance, settings.exposure, settings.gamma);
        u.jitter_scale = glm::vec4(jx, jy, use_jitter ? 1.0f : 0.0f, use_metalfx ? 1.0f : 0.0f);
        u.dims = glm::uvec4(
            static_cast<uint32_t>(std::max(1, render_w)),
            static_cast<uint32_t>(std::max(1, render_h)),
            std::max(1u, spp_in_dispatch),
            accum_frame_index
        );
        u.out_dims = glm::uvec4(
            static_cast<uint32_t>(std::max(1, width)),
            static_cast<uint32_t>(std::max(1, height)),
            prev_render_w,
            prev_render_h
        );
        u.counts = glm::uvec4(num_analytic_bounded, num_analytic_infinite, num_lights,
                              static_cast<uint32_t>(std::max(0, settings.max_depth)));
        u.vol_counts = glm::uvec4(num_mesh_media, num_blob_media, num_analytic_glass,
                                  (settings.enable_volumes && has_any_volumes) ? 1u : 0u);

        int32_t tm = GPU_TONEMAP_ACES;
        if (settings.tone_map == ToneMapMode::NONE_CLAMP) tm = GPU_TONEMAP_NONE;
        else if (settings.tone_map == ToneMapMode::REINHARD) tm = GPU_TONEMAP_REINHARD;
        u.tex_flags = glm::ivec4(has_env_tex ? 1 : 0, has_caustic_tex ? 1 : 0, tm, settings.enable_dof ? 1 : 0);

        const uint32_t accum_blend_flag = (settings.enable_accumulation || accum_frame_index > 0u) ? 1u : 0u;
        u.misc_flags = glm::uvec4(
            enable_photons ? 1u : 0u,
            accum_blend_flag,
            has_tlas_meshes ? 1u : 0u,
            rng_frame
        );
        u.restir_params = glm::uvec4(
            static_cast<uint32_t>(settings.restir_mode),
            settings.restir_m_init,
            settings.restir_m_temporal_cap,
            settings.restir_spatial_neighbors
        );
        const float width_ratio = (width > 0)
            ? (static_cast<float>(render_w) / static_cast<float>(width))
            : 1.0f;
        const float eff_spatial_radius = std::max(3.5f, settings.restir_spatial_radius * width_ratio);
        u.restir_extra = glm::vec4(
            eff_spatial_radius,
            has_prev_frame ? 1.0f : 0.0f,
            settings.restir_initial_vis ? 1.0f : 0.0f,
            has_mesh_glass ? 1.0f : 0.0f
        );
        u.vol_union_bmin = glm::vec4(vol_union_bmin, 0.0f);
        u.vol_union_bmax = glm::vec4(vol_union_bmax, 0.0f);
        u.mesh_glass_bmin = glm::vec4(mesh_glass_bmin, 0.0f);
        u.mesh_glass_bmax = glm::vec4(mesh_glass_bmax, 0.0f);

        float perceptual_strength = 0.0f;
        if (settings.enable_perceptual_foveation) {
            if (settings.in_motion) {
                perceptual_strength = 1.35f;
            } else if (!use_metalfx && accum_frame_index >= 4u) {
                perceptual_strength = 0.0f; // zero stationary bias during progressive convergence
            } else {
                perceptual_strength = 1.0f;
            }
        }
        u.gaze_fovea = glm::vec4(
            settings.gaze_uv.x,
            settings.gaze_uv.y,
            perceptual_strength,
            settings.in_motion ? 1.0f : 0.0f
        );
        const bool auto_bbox_rt = caps.has_hw_raytracing || (num_analytic_bounded > 48u);
        const bool use_hw_bbox_rt =
            (settings.analytic_rt_mode == AnalyticRTMode::ON)  ? (num_analytic_bounded > 0u && has_tlas_meshes) :
            (settings.analytic_rt_mode == AnalyticRTMode::OFF) ? false :
                                                                 (auto_bbox_rt && num_analytic_bounded > 0u && has_tlas_meshes);
        u.hw_denoise_flags = glm::uvec4(
            use_hw_bbox_rt ? 1u : 0u,
            active_neural_rr ? 1u : 0u,
            num_analytic_emitters,
            caps.apple_family
        );
        return u;
    }

    id<MTLAccelerationStructure> activeTLAS() const {
        return (has_dynamic_override && has_tlas_meshes && dyn_tlas[dyn_ring_slot] != nil)
            ? dyn_tlas[dyn_ring_slot] : tlas;
    }
    id<MTLBuffer> activeObjectsBuf() const {
        return (has_dynamic_override && dyn_objects_buf[dyn_ring_slot] != nil)
            ? dyn_objects_buf[dyn_ring_slot] : objects_buf;
    }
    id<MTLBuffer> activeMaterialsBuf() const {
        return (has_dynamic_override && dyn_materials_buf[dyn_ring_slot] != nil)
            ? dyn_materials_buf[dyn_ring_slot] : materials_buf;
    }
    id<MTLBuffer> activeLightsBuf() const {
        return (has_dynamic_override && dyn_lights_buf[dyn_ring_slot] != nil)
            ? dyn_lights_buf[dyn_ring_slot] : lights_buf;
    }
    id<MTLBuffer> activeAliasBuf() const {
        return (has_dynamic_override && dyn_alias_buf[dyn_ring_slot] != nil)
            ? dyn_alias_buf[dyn_ring_slot] : alias_table_buf;
    }

    void bindRaytracingScene(id<MTLComputeCommandEncoder> enc,
                             const GPUUniforms& uniforms,
                             id<MTLIntersectionFunctionTable> ift) {
        [enc setBytes:&uniforms length:sizeof(GPUUniforms) atIndex:0];
        [enc setAccelerationStructure:activeTLAS() atBufferIndex:1];
        if (!blas_list.empty()) {
            [enc useResources:blas_list.data() count:blas_list.size() usage:MTLResourceUsageRead];
        }
        [enc setBuffer:instance_to_obj_buf offset:0 atIndex:2];
        [enc setBuffer:activeObjectsBuf() offset:0 atIndex:3];
        [enc setBuffer:analytic_obj_indices_buf offset:0 atIndex:4];
        [enc setBuffer:tri_shading_buf offset:0 atIndex:5];
        [enc setBuffer:vertices_buf offset:0 atIndex:6];
        [enc setBuffer:activeMaterialsBuf() offset:0 atIndex:7];
        [enc setBuffer:activeLightsBuf() offset:0 atIndex:8];
        [enc setBuffer:activeAliasBuf() offset:0 atIndex:9];
        [enc setBuffer:analytic_glass_indices_buf offset:0 atIndex:10];
        [enc setBuffer:mesh_media_buf offset:0 atIndex:11];
        [enc setBuffer:blob_media_buf offset:0 atIndex:12];
        [enc setBuffer:blobs_buf offset:0 atIndex:13];
        [enc setBuffer:perlin_tables_buf offset:0 atIndex:14];
        if (ift != nil) {
            [enc setIntersectionFunctionTable:ift atBufferIndex:27];
        }
        [enc setBuffer:analytic_emitter_indices_buf offset:0 atIndex:28];
    }

    void ensureMetalFXForInputSize(int in_w, int in_h, bool want_denoised) {
        if (!supports_metalfx || width <= 0 || height <= 0) return;
        const bool eff_denoised = want_denoised && caps.supports_metalfx_denoiser;
        const bool has_scaler = eff_denoised
#if defined(__MAC_26_0)
            ? (fx_denoised_scaler != nil)
#else
            ? false
#endif
            : (fx_scaler != nil);
        const bool has_guides = !eff_denoised ||
            (fx_diff_alb_tex != nil && fx_spec_alb_tex != nil && fx_normal_tex != nil &&
             fx_rough_tex != nil && fx_exposure_tex != nil);

        if (has_scaler && fx_using_denoised_scaler == eff_denoised &&
            fx_in_w == in_w && fx_in_h == in_h &&
            fx_color_tex != nil && fx_neural_tex != nil && fx_depth_tex != nil &&
            fx_motion_tex != nil && fx_output_tex != nil && has_guides &&
            (!fx_use_spatial_cascade || (fx_spatial_scaler != nil && fx_mid_tex != nil))) {
            return;
        }

        fx_scaler = nil;
#if defined(__MAC_26_0)
        if (@available(macOS 26.0, *)) {
            fx_denoised_scaler = nil;
        }
#endif
        fx_spatial_scaler = nil;
        fx_color_tex = nil;
        fx_neural_tex = nil;
        fx_depth_tex = nil;
        fx_motion_tex = nil;
        fx_diff_alb_tex = nil;
        fx_spec_alb_tex = nil;
        fx_normal_tex = nil;
        fx_rough_tex = nil;
        fx_mid_tex = nil;
        fx_output_tex = nil;
        fx_use_spatial_cascade = false;
        fx_using_denoised_scaler = eff_denoised;
        fx_in_w = in_w;
        fx_in_h = in_h;
        fx_mid_w = 0;
        fx_mid_h = 0;

        if (!fx_exposure_tex) {
            MTLTextureDescriptor* ed = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatR16Float
                                                                                          width:1
                                                                                         height:1
                                                                                      mipmapped:NO];
            ed.usage = MTLTextureUsageShaderRead;
            ed.storageMode = MTLStorageModeShared;
            fx_exposure_tex = [device newTextureWithDescriptor:ed];
            const uint16_t one_h = floatToHalf(1.0f);
            [fx_exposure_tex replaceRegion:MTLRegionMake2D(0, 0, 1, 1) mipmapLevel:0 withBytes:&one_h bytesPerRow:2];
        }

        auto makeTemporalAt = [&](int out_w, int out_h) -> bool {
            if (eff_denoised) {
#if defined(__MAC_26_0)
                if (@available(macOS 26.0, *)) {
                    MTLFXTemporalDenoisedScalerDescriptor* dd = [[MTLFXTemporalDenoisedScalerDescriptor alloc] init];
                    dd.colorTextureFormat = MTLPixelFormatRGBA16Float;
                    dd.depthTextureFormat = MTLPixelFormatDepth32Float;
                    dd.motionTextureFormat = MTLPixelFormatRG16Float;
                    dd.diffuseAlbedoTextureFormat = MTLPixelFormatRGBA16Float;
                    dd.specularAlbedoTextureFormat = MTLPixelFormatRGBA16Float;
                    dd.normalTextureFormat = MTLPixelFormatRGBA16Float;
                    dd.roughnessTextureFormat = MTLPixelFormatR16Float;
                    dd.outputTextureFormat = MTLPixelFormatRGBA16Float;
                    dd.inputWidth = static_cast<NSUInteger>(in_w);
                    dd.inputHeight = static_cast<NSUInteger>(in_h);
                    dd.outputWidth = static_cast<NSUInteger>(out_w);
                    dd.outputHeight = static_cast<NSUInteger>(out_h);
                    dd.autoExposureEnabled = NO;
                    dd.requiresSynchronousInitialization = YES;
                    fx_denoised_scaler = [dd newTemporalDenoisedScalerWithDevice:device];
                    return (fx_denoised_scaler != nil);
                }
#endif
            }
            MTLFXTemporalScalerDescriptor* fxDesc = [[MTLFXTemporalScalerDescriptor alloc] init];
            fxDesc.colorTextureFormat = MTLPixelFormatRGBA16Float;
            fxDesc.depthTextureFormat = MTLPixelFormatDepth32Float;
            fxDesc.motionTextureFormat = MTLPixelFormatRG16Float;
            fxDesc.outputTextureFormat = MTLPixelFormatRGBA16Float;
            fxDesc.inputWidth = static_cast<NSUInteger>(in_w);
            fxDesc.inputHeight = static_cast<NSUInteger>(in_h);
            fxDesc.outputWidth = static_cast<NSUInteger>(out_w);
            fxDesc.outputHeight = static_cast<NSUInteger>(out_h);
            fxDesc.inputContentPropertiesEnabled = NO;
            fxDesc.autoExposureEnabled = YES;
            fxDesc.requiresSynchronousInitialization = YES;
            fx_scaler = [fxDesc newTemporalScalerWithDevice:device];
            return (fx_scaler != nil);
        };

        bool created_single = false;
        if (width <= in_w * 3 && height <= in_h * 3) {
            created_single = makeTemporalAt(width, height);
        }

        if (!created_single) {
            fx_use_spatial_cascade = true;
            fx_mid_w = std::clamp(std::max(in_w, (width + 1) / 2), in_w, width);
            fx_mid_h = std::clamp(std::max(in_h, (height + 1) / 2), in_h, height);
            if (!makeTemporalAt(fx_mid_w, fx_mid_h)) {
                if (eff_denoised) {
                    fx_using_denoised_scaler = false;
                    MTLFXTemporalScalerDescriptor* tDesc = [[MTLFXTemporalScalerDescriptor alloc] init];
                    tDesc.colorTextureFormat = MTLPixelFormatRGBA16Float;
                    tDesc.depthTextureFormat = MTLPixelFormatDepth32Float;
                    tDesc.motionTextureFormat = MTLPixelFormatRG16Float;
                    tDesc.outputTextureFormat = MTLPixelFormatRGBA16Float;
                    tDesc.inputWidth = static_cast<NSUInteger>(in_w);
                    tDesc.inputHeight = static_cast<NSUInteger>(in_h);
                    tDesc.outputWidth = static_cast<NSUInteger>(fx_mid_w);
                    tDesc.outputHeight = static_cast<NSUInteger>(fx_mid_h);
                    tDesc.inputContentPropertiesEnabled = NO;
                    tDesc.autoExposureEnabled = YES;
                    tDesc.requiresSynchronousInitialization = YES;
                    fx_scaler = [tDesc newTemporalScalerWithDevice:device];
                }
                if (!fx_scaler) {
                    fx_use_spatial_cascade = false;
                    return;
                }
            }

            MTLFXSpatialScalerDescriptor* sDesc = [[MTLFXSpatialScalerDescriptor alloc] init];
            sDesc.colorTextureFormat = MTLPixelFormatRGBA16Float;
            sDesc.outputTextureFormat = MTLPixelFormatRGBA16Float;
            sDesc.inputWidth = static_cast<NSUInteger>(fx_mid_w);
            sDesc.inputHeight = static_cast<NSUInteger>(fx_mid_h);
            sDesc.outputWidth = static_cast<NSUInteger>(width);
            sDesc.outputHeight = static_cast<NSUInteger>(height);
            sDesc.colorProcessingMode = MTLFXSpatialScalerColorProcessingModeHDR;
            fx_spatial_scaler = [sDesc newSpatialScalerWithDevice:device];
            if (!fx_spatial_scaler) {
                sDesc.colorProcessingMode = MTLFXSpatialScalerColorProcessingModeLinear;
                fx_spatial_scaler = [sDesc newSpatialScalerWithDevice:device];
            }
            if (!fx_spatial_scaler) {
                fx_scaler = nil;
#if defined(__MAC_26_0)
                if (@available(macOS 26.0, *)) {
                    fx_denoised_scaler = nil;
                }
#endif
                fx_use_spatial_cascade = false;
                return;
            }
        }

        auto makeTexWH = [&](int tw, int th, MTLPixelFormat fmt, MTLTextureUsage usage) -> id<MTLTexture> {
            MTLTextureDescriptor* d =
                [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:fmt
                                                                   width:static_cast<NSUInteger>(tw)
                                                                  height:static_cast<NSUInteger>(th)
                                                               mipmapped:NO];
            d.usage = usage;
            d.storageMode = MTLStorageModePrivate;
            return [device newTextureWithDescriptor:d];
        };

        MTLTextureUsage u_color = MTLTextureUsageShaderRead;
        MTLTextureUsage u_depth = MTLTextureUsageRenderTarget;
        MTLTextureUsage u_motion = MTLTextureUsageShaderWrite;
        MTLTextureUsage u_out = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;

#if defined(__MAC_26_0)
        if (@available(macOS 26.0, *)) {
            if (fx_using_denoised_scaler && fx_denoised_scaler != nil) {
                u_color  |= fx_denoised_scaler.colorTextureUsage;
                u_depth  |= fx_denoised_scaler.depthTextureUsage;
                u_motion |= fx_denoised_scaler.motionTextureUsage;
                u_out    |= fx_denoised_scaler.outputTextureUsage;

                fx_diff_alb_tex = makeTexWH(
                    in_w, in_h, MTLPixelFormatRGBA16Float,
                    MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite | fx_denoised_scaler.diffuseAlbedoTextureUsage
                );
                fx_spec_alb_tex = makeTexWH(
                    in_w, in_h, MTLPixelFormatRGBA16Float,
                    MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite | fx_denoised_scaler.specularAlbedoTextureUsage
                );
                fx_normal_tex = makeTexWH(
                    in_w, in_h, MTLPixelFormatRGBA16Float,
                    MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite | fx_denoised_scaler.normalTextureUsage
                );
                fx_rough_tex = makeTexWH(
                    in_w, in_h, MTLPixelFormatR16Float,
                    MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite | fx_denoised_scaler.roughnessTextureUsage
                );
            }
        }
#endif
        if (!fx_using_denoised_scaler && fx_scaler != nil) {
            u_color  |= fx_scaler.colorTextureUsage;
            u_depth  |= fx_scaler.depthTextureUsage;
            u_motion |= fx_scaler.motionTextureUsage;
            u_out    |= fx_scaler.outputTextureUsage;
        }

        fx_color_tex = makeTexWH(in_w, in_h, MTLPixelFormatRGBA16Float, u_color | MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite);
        fx_neural_tex = makeTexWH(in_w, in_h, MTLPixelFormatRGBA16Float, u_color | MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite);
        fx_depth_tex = makeTexWH(in_w, in_h, MTLPixelFormatDepth32Float, u_depth);
        fx_motion_tex = makeTexWH(in_w, in_h, MTLPixelFormatRG16Float, u_motion | MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite);
        if (fx_use_spatial_cascade) {
            fx_mid_tex = makeTexWH(
                fx_mid_w, fx_mid_h, MTLPixelFormatRGBA16Float,
                u_out | fx_spatial_scaler.colorTextureUsage
            );
            fx_output_tex = makeTexWH(
                width, height, MTLPixelFormatRGBA16Float,
                MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite | fx_spatial_scaler.outputTextureUsage
            );
        } else {
            fx_output_tex = makeTexWH(
                width, height, MTLPixelFormatRGBA16Float,
                u_out
            );
        }
        fx_needs_reset = true;
    }

    void encodeHudOverlay(id<MTLComputeCommandEncoder> henc, id<MTLTexture> target_tex) {
        GPUHudUniforms hud_u = hud_state;
        hud_u.dims_flags.x = static_cast<uint32_t>(width);
        hud_u.dims_flags.y = static_cast<uint32_t>(height);
        [henc setComputePipelineState:hud_overlay_pipeline];
        [henc setTexture:target_tex atIndex:0];
        [henc setBytes:&hud_u length:sizeof(GPUHudUniforms) atIndex:0];
        [henc dispatchThreads:MTLSizeMake(static_cast<NSUInteger>(width), static_cast<NSUInteger>(height), 1)
         threadsPerThreadgroup:MTLSizeMake(16, 8, 1)];
    }

    bool encodeFrame(id<MTLCommandBuffer> cmd,
                     const CameraState& cam,
                     const RenderSettings& settings,
                     uint32_t frame_index,
                     bool req_metalfx,
                     float active_scale,
                     id<MTLTexture> present_target_tex = nil) {
        if (has_dynamic_override && dyn_dirty_for_next_frame && has_tlas_meshes && blas_ns_array != nil) {
            const int slot = dyn_ring_slot;
            if (dyn_tlas[slot] != nil && dyn_inst_buf[slot] != nil && dyn_tlas_scratch[slot] != nil) {
                MTLInstanceAccelerationStructureDescriptor* tlasDesc =
                    [MTLInstanceAccelerationStructureDescriptor descriptor];
                tlasDesc.instancedAccelerationStructures = blas_ns_array;
                tlasDesc.instanceDescriptorBuffer = dyn_inst_buf[slot];
                tlasDesc.instanceCount = static_cast<NSUInteger>(dyn_inst_count);
                tlasDesc.instanceDescriptorType = MTLAccelerationStructureInstanceDescriptorTypeDefault;
                id<MTLAccelerationStructureCommandEncoder> accEnc = [cmd accelerationStructureCommandEncoder];
                [accEnc buildAccelerationStructure:dyn_tlas[slot]
                                          descriptor:tlasDesc
                                       scratchBuffer:dyn_tlas_scratch[slot]
                                 scratchBufferOffset:0];
                [accEnc endEncoding];
            }
            dyn_dirty_for_next_frame = false;
        }

        const bool want_hud = (hud_state.dims_flags.z != 0u) && (hud_overlay_pipeline != nil);
        const MTLTextureUsage req_usage = want_hud
            ? (MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite)
            : MTLTextureUsageShaderWrite;
        const bool can_direct_present =
            (present_target_tex != nil) &&
            (static_cast<int>(present_target_tex.width) == width) &&
            (static_cast<int>(present_target_tex.height) == height) &&
            ((present_target_tex.usage & req_usage) == req_usage);
        id<MTLTexture> effective_present_tex = can_direct_present ? present_target_tex : out_tex;

        bool want_metalfx_denoised = false;
        bool want_neural_rr = false;
        resolveDenoiserFlags(settings, req_metalfx, want_metalfx_denoised, want_neural_rr);

        const bool want_metalfx_stage = req_metalfx || want_metalfx_denoised;
        const bool can_try_metalfx = want_metalfx_stage && supports_metalfx && (settings.restir_mode != ReSTIRMode::OFF);
        const float clamped_scale = (can_try_metalfx && req_metalfx) ? std::clamp(active_scale, 0.25f, 1.0f) : 1.0f;
        const int render_w = can_try_metalfx
            ? std::max(64, static_cast<int>(std::lround(static_cast<double>(width) * clamped_scale)))
            : width;
        const int render_h = can_try_metalfx
            ? std::max(64, static_cast<int>(std::lround(static_cast<double>(height) * clamped_scale)))
            : height;

        if (can_try_metalfx) {
            ensureMetalFXForInputSize(render_w, render_h, want_metalfx_denoised);
        }
        const bool has_any_scaler = (fx_scaler != nil)
#if defined(__MAC_26_0)
            || (fx_using_denoised_scaler && fx_denoised_scaler != nil)
#endif
            ;
        const bool use_metalfx = can_try_metalfx && has_any_scaler;

        // If internal resolution changed in ReSTIR, drop stale ReSTIR history to avoid mismatched coordinates
        if (has_prev_frame && (prev_render_w != static_cast<uint32_t>(render_w) ||
                               prev_render_h != static_cast<uint32_t>(render_h))) {
            has_prev_frame = false;
        }

        const MTLSize renderGrid = MTLSizeMake(static_cast<NSUInteger>(render_w), static_cast<NSUInteger>(render_h), 1);
        const MTLSize outGrid = MTLSizeMake(static_cast<NSUInteger>(width), static_cast<NSUInteger>(height), 1);
        const MTLSize tg2D = MTLSizeMake(16, 8, 1);

        if (settings.restir_mode == ReSTIRMode::OFF) {
            const uint32_t accum_idx = settings.enable_accumulation ? frame_index : 0u;
            const GPUUniforms uniforms = buildUniforms(
                cam, settings, width, height, accum_idx,
                static_cast<uint32_t>(std::max(1, settings.spp_per_frame)),
                rng_frame_counter++, 0.0f, 0.0f, false, false, false
            );

            id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
            [enc setComputePipelineState:brute_force_pipeline];
            [enc setTexture:raw_hdr_tex atIndex:0];
            [enc setTexture:scene_tex_array atIndex:1];
            [enc setTexture:env_tex atIndex:2];
            [enc setTexture:caustic_tex atIndex:3];
            bindRaytracingScene(enc, uniforms, ift_brute_force);
            [enc dispatchThreads:outGrid threadsPerThreadgroup:tg2D];
            [enc endEncoding];

            id<MTLComputeCommandEncoder> penc = [cmd computeCommandEncoder];
            [penc setComputePipelineState:present_accum_pipeline];
            [penc setTexture:raw_hdr_tex atIndex:0];
            [penc setTexture:accum_tex atIndex:1];
            [penc setTexture:effective_present_tex atIndex:2];
            [penc setBytes:&uniforms length:sizeof(GPUUniforms) atIndex:0];
            [penc dispatchThreads:outGrid threadsPerThreadgroup:tg2D];
            [penc endEncoding];

            if (want_hud) {
                id<MTLComputeCommandEncoder> henc = [cmd computeCommandEncoder];
                encodeHudOverlay(henc, effective_present_tex);
                [henc endEncoding];
            }

            has_prev_frame = false;
            fx_needs_reset = true;
            out_tex_dirty = can_direct_present;
            last_used_metalfx = false;
            last_presented_uniforms = uniforms;
            return can_direct_present;
        }

        const uint32_t spp = use_metalfx ? 1u : static_cast<uint32_t>(std::max(1, settings.spp_per_frame));

        float jx = 0.0f;
        float jy = 0.0f;
        if (use_metalfx) {
            const uint32_t halton_period = (!fx_use_spatial_cascade && (width > render_w * 2 || height > render_h * 2)) ? 64u : 32u;
            const uint32_t phase = (jitter_counter++ % halton_period) + 1u;
            jx = haltonSeq(phase, 2u) - 0.5f;
            jy = haltonSeq(phase, 3u) - 0.5f;
        }

        GPUUniforms last_uniforms{};
        id<MTLBuffer> last_gbuf_curr = gbuffer_buf[gbuf_curr_idx];

        id<MTLTexture> active_color_tex = use_metalfx ? fx_color_tex : raw_hdr_tex;
        id<MTLTexture> dst_neural_tex = use_metalfx ? fx_neural_tex : raw_neural_tex;
        id<MTLTexture> resolved_color_tex = (want_neural_rr && dst_neural_tex != nil && neural_reconstruct_pipeline != nil)
            ? dst_neural_tex
            : active_color_tex;
        id<MTLTexture> active_motion_tex = (use_metalfx && fx_motion_tex != nil) ? fx_motion_tex : raw_hdr_tex;

        for (uint32_t sub = 0u; sub < spp; ++sub) {
            const uint32_t accum_idx = settings.enable_accumulation ? (frame_index * spp + sub) : sub;
            const GPUUniforms uniforms = buildUniforms(
                cam, settings, render_w, render_h, accum_idx, 1u,
                rng_frame_counter++, jx, jy, use_metalfx, use_metalfx, want_neural_rr
            );
            last_uniforms = uniforms;

            id<MTLBuffer> gbuf_curr = gbuffer_buf[gbuf_curr_idx];
            id<MTLBuffer> gbuf_prev = gbuffer_buf[1 - gbuf_curr_idx];
            last_gbuf_curr = gbuf_curr;

            // Pass 1: G-Buffer + Motion Vectors + Alias RIS + Initial Visibility (+ wf_counters zero in (0,0))
            {
                id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
                [enc setComputePipelineState:restir_init_pipeline];
                [enc setTexture:scene_tex_array atIndex:1];
                [enc setTexture:env_tex atIndex:2];
                [enc setTexture:active_motion_tex atIndex:4];
                bindRaytracingScene(enc, uniforms, ift_restir_init);
                [enc setBuffer:gbuf_curr offset:0 atIndex:15];
                [enc setBuffer:gbuf_prev offset:0 atIndex:16];
                [enc setBuffer:init_reservoir_buf offset:0 atIndex:17];
                [enc setBuffer:wf_counters_buf offset:0 atIndex:21];
                [enc dispatchThreads:renderGrid threadsPerThreadgroup:tg2D];
                [enc endEncoding];
            }

            // Pass 2: Motion-Vector Temporal Reuse
            if (settings.restir_mode >= ReSTIRMode::TEMPORAL) {
                id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
                [enc setComputePipelineState:restir_temp_pipeline];
                [enc setBytes:&uniforms length:sizeof(GPUUniforms) atIndex:0];
                [enc setBuffer:activeObjectsBuf() offset:0 atIndex:3];
                [enc setBuffer:activeLightsBuf() offset:0 atIndex:8];
                [enc setBuffer:gbuf_curr offset:0 atIndex:15];
                [enc setBuffer:gbuf_prev offset:0 atIndex:16];
                [enc setBuffer:init_reservoir_buf offset:0 atIndex:17];
                [enc setBuffer:prev_reservoir_buf offset:0 atIndex:18];
                [enc setBuffer:temp_reservoir_buf offset:0 atIndex:19];
                [enc dispatchThreads:renderGrid threadsPerThreadgroup:tg2D];
                [enc endEncoding];
            }

            // Pass 3: Spatial Reuse (Exact HPG 2021 Pairwise MIS)
            if (settings.restir_mode == ReSTIRMode::FULL) {
                id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
                [enc setComputePipelineState:restir_spatial_pipeline];
                [enc setBytes:&uniforms length:sizeof(GPUUniforms) atIndex:0];
                [enc setBuffer:activeLightsBuf() offset:0 atIndex:8];
                [enc setBuffer:gbuf_curr offset:0 atIndex:15];
                [enc setBuffer:temp_reservoir_buf offset:0 atIndex:19];
                [enc setBuffer:spatial_reservoir_buf offset:0 atIndex:20];
                [enc dispatchThreads:renderGrid threadsPerThreadgroup:tg2D];
                [enc endEncoding];
            }

            // Pass 4A: Direct Shading + 2-Queue Glossy / Glass Wavefront Append
            {
                id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
                [enc setComputePipelineState:restir_direct_shade_pipeline];
                [enc setTexture:active_color_tex atIndex:0];
                [enc setTexture:caustic_tex atIndex:3];
                bindRaytracingScene(enc, uniforms, ift_restir_direct);
                [enc setBuffer:gbuf_curr offset:0 atIndex:15];
                [enc setBuffer:init_reservoir_buf offset:0 atIndex:17];
                [enc setBuffer:temp_reservoir_buf offset:0 atIndex:19];
                [enc setBuffer:spatial_reservoir_buf offset:0 atIndex:20];
                [enc setBuffer:wf_counters_buf offset:0 atIndex:21];
                [enc setBuffer:glossy_queue_buf offset:0 atIndex:22];
                [enc setBuffer:glass_pixel_list_buf offset:0 atIndex:23];
                [enc setBuffer:wf_pixel_rgb_buf offset:0 atIndex:24];
                [enc setBuffer:glass_ray_queue_buf offset:0 atIndex:25];
                [enc dispatchThreads:renderGrid threadsPerThreadgroup:tg2D];
                [enc endEncoding];
            }

            // Pass 4B + 4C + 4D: 2-Queue Material-Physics Wavefront Split (Glossy || Glass Rays -> Resolve Glass)
            if (settings.max_depth >= 1) {
                const MTLSize wfTg = MTLSizeMake(64, 1, 1);

                {
                    id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
                    [enc setComputePipelineState:wf_build_indirect_args_pipeline];
                    [enc setBytes:&uniforms length:sizeof(GPUUniforms) atIndex:0];
                    [enc setBuffer:wf_counters_buf offset:0 atIndex:21];
                    [enc setBuffer:wf_indirect_args_buf offset:0 atIndex:26];
                    [enc dispatchThreads:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
                    [enc endEncoding];
                }

                {
                    id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
                    [enc setTexture:active_color_tex atIndex:0];
                    [enc setTexture:scene_tex_array atIndex:1];
                    [enc setTexture:env_tex atIndex:2];
                    [enc setTexture:caustic_tex atIndex:3];
                    bindRaytracingScene(enc, uniforms, ift_wf_glossy);
                    [enc setBuffer:gbuf_curr offset:0 atIndex:15];
                    [enc setBuffer:wf_counters_buf offset:0 atIndex:21];
                    [enc setBuffer:glossy_queue_buf offset:0 atIndex:22];
                    [enc setBuffer:wf_pixel_rgb_buf offset:0 atIndex:24];
                    [enc setBuffer:glass_ray_queue_buf offset:0 atIndex:25];

                    // Disjoint outputs (raw_hdr_tex vs wf_pixel_rgb) run concurrently with zero barriers
                    [enc setComputePipelineState:wf_glossy_pipeline];
                    [enc dispatchThreadgroupsWithIndirectBuffer:wf_indirect_args_buf
                                           indirectBufferOffset:0
                                          threadsPerThreadgroup:wfTg];

                    [enc setIntersectionFunctionTable:ift_wf_glass atBufferIndex:27];
                    [enc setComputePipelineState:wf_glass_pipeline];
                    [enc dispatchThreadgroupsWithIndirectBuffer:wf_indirect_args_buf
                                           indirectBufferOffset:16
                                          threadsPerThreadgroup:wfTg];
                    [enc endEncoding];
                }

                {
                    id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
                    [enc setComputePipelineState:wf_resolve_glass_pipeline];
                    [enc setTexture:active_color_tex atIndex:0];
                    [enc setBytes:&uniforms length:sizeof(GPUUniforms) atIndex:0];
                    [enc setBuffer:wf_counters_buf offset:0 atIndex:21];
                    [enc setBuffer:glass_pixel_list_buf offset:0 atIndex:23];
                    [enc setBuffer:wf_pixel_rgb_buf offset:0 atIndex:24];
                    [enc dispatchThreadgroupsWithIndirectBuffer:wf_indirect_args_buf
                                           indirectBufferOffset:32
                                          threadsPerThreadgroup:wfTg];
                    [enc endEncoding];
                }
            }

            // Optional Shader Tensor Neural Ray-Reconstruction pass (distinct src -> dst texture)
            if (want_neural_rr && resolved_color_tex != active_color_tex) {
                id<MTLComputeCommandEncoder> nenc = [cmd computeCommandEncoder];
                [nenc setComputePipelineState:neural_reconstruct_pipeline];
                [nenc setTexture:active_color_tex atIndex:0];
                [nenc setTexture:resolved_color_tex atIndex:1];
                [nenc setBytes:&uniforms length:sizeof(GPUUniforms) atIndex:0];
                [nenc setBuffer:gbuf_curr offset:0 atIndex:15];
                const MTLSize nGroups = MTLSizeMake(
                    static_cast<NSUInteger>((render_w + 7) / 8),
                    static_cast<NSUInteger>((render_h + 3) / 4),
                    1
                );
                [nenc dispatchThreadgroups:nGroups threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                [nenc endEncoding];
            }

            // If not using MetalFX, accumulate & display each subframe
            if (!use_metalfx) {
                id<MTLTexture> sub_present_tex = (sub + 1u == spp) ? effective_present_tex : out_tex;
                id<MTLComputeCommandEncoder> penc = [cmd computeCommandEncoder];
                [penc setComputePipelineState:present_accum_pipeline];
                [penc setTexture:resolved_color_tex atIndex:0];
                [penc setTexture:accum_tex atIndex:1];
                [penc setTexture:sub_present_tex atIndex:2];
                [penc setBytes:&uniforms length:sizeof(GPUUniforms) atIndex:0];
                [penc dispatchThreads:outGrid threadsPerThreadgroup:tg2D];
                [penc endEncoding];
            }

            // Ping-pong ReSTIR history (kept alive during WASD motion!)
            if (settings.restir_mode == ReSTIRMode::FULL) {
                std::swap(prev_reservoir_buf, spatial_reservoir_buf);
                gbuf_curr_idx = 1 - gbuf_curr_idx;
                prev_cam = cam;
                prev_render_w = static_cast<uint32_t>(render_w);
                prev_render_h = static_cast<uint32_t>(render_h);
                has_prev_frame = true;
            } else if (settings.restir_mode == ReSTIRMode::TEMPORAL) {
                std::swap(prev_reservoir_buf, temp_reservoir_buf);
                gbuf_curr_idx = 1 - gbuf_curr_idx;
                prev_cam = cam;
                prev_render_w = static_cast<uint32_t>(render_w);
                prev_render_h = static_cast<uint32_t>(render_h);
                has_prev_frame = true;
            } else {
                has_prev_frame = false;
            }
        }

        if (use_metalfx) {
            // Render Depth32Float via fullscreen triangle pass
            MTLRenderPassDescriptor* rpd = [MTLRenderPassDescriptor renderPassDescriptor];
            rpd.depthAttachment.texture = fx_depth_tex;
            rpd.depthAttachment.loadAction = MTLLoadActionDontCare;
            rpd.depthAttachment.storeAction = MTLStoreActionStore;

            id<MTLRenderCommandEncoder> renc = [cmd renderCommandEncoderWithDescriptor:rpd];
            MTLViewport vp = {0.0, 0.0, static_cast<double>(render_w), static_cast<double>(render_h), 0.0, 1.0};
            [renc setViewport:vp];
            [renc setRenderPipelineState:depth_pipeline];
            [renc setDepthStencilState:depth_state];
            [renc setFragmentBytes:&last_uniforms length:sizeof(GPUUniforms) atIndex:0];
            [renc setFragmentBuffer:last_gbuf_curr offset:0 atIndex:1];
            [renc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
            [renc endEncoding];

            // Configure & encode Apple MTLFXTemporalDenoisedScaler (or fallback MTLFXTemporalScaler) (+ optional Spatial cascade)
            id<MTLTexture> scaler_out = fx_use_spatial_cascade ? fx_mid_tex : fx_output_tex;
            if (fx_using_denoised_scaler) {
#if defined(__MAC_26_0)
                if (@available(macOS 26.0, *)) {
                    if (fx_denoised_scaler != nil && extract_denoiser_guides_pipeline != nil) {
                        id<MTLComputeCommandEncoder> genc = [cmd computeCommandEncoder];
                        [genc setComputePipelineState:extract_denoiser_guides_pipeline];
                        [genc setTexture:fx_diff_alb_tex atIndex:0];
                        [genc setTexture:fx_spec_alb_tex atIndex:1];
                        [genc setTexture:fx_normal_tex atIndex:2];
                        [genc setTexture:fx_rough_tex atIndex:3];
                        [genc setBytes:&last_uniforms length:sizeof(GPUUniforms) atIndex:0];
                        [genc setBuffer:last_gbuf_curr offset:0 atIndex:15];
                        [genc dispatchThreads:renderGrid threadsPerThreadgroup:tg2D];
                        [genc endEncoding];

                        const glm::vec3 R = cam.right;
                        const glm::vec3 U = cam.up;
                        const glm::vec3 B = -cam.forward;
                        const glm::vec3 E = cam.eye;
                        simd_float4x4 worldToView;
                        worldToView.columns[0] = simd_make_float4(R.x, U.x, B.x, 0.0f);
                        worldToView.columns[1] = simd_make_float4(R.y, U.y, B.y, 0.0f);
                        worldToView.columns[2] = simd_make_float4(R.z, U.z, B.z, 0.0f);
                        worldToView.columns[3] = simd_make_float4(-glm::dot(R, E), -glm::dot(U, E), -glm::dot(B, E), 1.0f);

                        constexpr float z_near = 0.05f;
                        constexpr float z_far = 500.0f;
                        const float fx = 1.0f / std::max(1e-5f, cam.half_width);
                        const float fy = 1.0f / std::max(1e-5f, cam.half_height);
                        const float m22 = -z_far / (z_far - z_near);
                        const float m32 = -(z_far * z_near) / (z_far - z_near);
                        simd_float4x4 viewToClip;
                        viewToClip.columns[0] = simd_make_float4(fx,   0.0f, 0.0f,  0.0f);
                        viewToClip.columns[1] = simd_make_float4(0.0f, fy,   0.0f,  0.0f);
                        viewToClip.columns[2] = simd_make_float4(0.0f, 0.0f, m22,  -1.0f);
                        viewToClip.columns[3] = simd_make_float4(0.0f, 0.0f, m32,   0.0f);

                        fx_denoised_scaler.colorTexture = resolved_color_tex;
                        fx_denoised_scaler.depthTexture = fx_depth_tex;
                        fx_denoised_scaler.motionTexture = fx_motion_tex;
                        fx_denoised_scaler.diffuseAlbedoTexture = fx_diff_alb_tex;
                        fx_denoised_scaler.specularAlbedoTexture = fx_spec_alb_tex;
                        fx_denoised_scaler.normalTexture = fx_normal_tex;
                        fx_denoised_scaler.roughnessTexture = fx_rough_tex;
                        fx_denoised_scaler.exposureTexture = fx_exposure_tex;
                        fx_denoised_scaler.preExposure = 1.0f;
                        fx_denoised_scaler.outputTexture = scaler_out;
                        fx_denoised_scaler.jitterOffsetX = -jx;
                        fx_denoised_scaler.jitterOffsetY = -jy;
                        fx_denoised_scaler.motionVectorScaleX = 1.0f;
                        fx_denoised_scaler.motionVectorScaleY = 1.0f;
                        fx_denoised_scaler.depthReversed = NO;
                        fx_denoised_scaler.shouldResetHistory = fx_needs_reset ? YES : NO;
                        fx_denoised_scaler.worldToViewMatrix = worldToView;
                        fx_denoised_scaler.viewToClipMatrix = viewToClip;
                        [fx_denoised_scaler encodeToCommandBuffer:cmd];
                    }
                }
#endif
            } else if (fx_scaler != nil) {
                fx_scaler.colorTexture = resolved_color_tex;
                fx_scaler.depthTexture = fx_depth_tex;
                fx_scaler.motionTexture = fx_motion_tex;
                fx_scaler.outputTexture = scaler_out;
                fx_scaler.inputContentWidth = static_cast<NSUInteger>(render_w);
                fx_scaler.inputContentHeight = static_cast<NSUInteger>(render_h);
                fx_scaler.jitterOffsetX = -jx;
                fx_scaler.jitterOffsetY = -jy;
                fx_scaler.motionVectorScaleX = 1.0f;
                fx_scaler.motionVectorScaleY = 1.0f;
                fx_scaler.depthReversed = NO;
                fx_scaler.reset = fx_needs_reset ? YES : NO;
                [fx_scaler encodeToCommandBuffer:cmd];
            }
            fx_needs_reset = false;

            if (fx_use_spatial_cascade && fx_spatial_scaler != nil) {
                fx_spatial_scaler.colorTexture = fx_mid_tex;
                fx_spatial_scaler.outputTexture = fx_output_tex;
                fx_spatial_scaler.inputContentWidth = static_cast<NSUInteger>(fx_mid_w);
                fx_spatial_scaler.inputContentHeight = static_cast<NSUInteger>(fx_mid_h);
                [fx_spatial_scaler encodeToCommandBuffer:cmd];
            }

            // Tonemap & sRGB encode directly into effective_present_tex
            id<MTLComputeCommandEncoder> tenc = [cmd computeCommandEncoder];
            [tenc setComputePipelineState:present_tonemap_pipeline];
            [tenc setTexture:fx_output_tex atIndex:0];
            [tenc setTexture:effective_present_tex atIndex:1];
            [tenc setBytes:&last_uniforms length:sizeof(GPUUniforms) atIndex:0];
            [tenc dispatchThreads:outGrid threadsPerThreadgroup:tg2D];
            [tenc endEncoding];
        } else {
            fx_needs_reset = true;
        }
        if (want_hud) {
            id<MTLComputeCommandEncoder> henc = [cmd computeCommandEncoder];
            encodeHudOverlay(henc, effective_present_tex);
            [henc endEncoding];
        }
        out_tex_dirty = can_direct_present;
        last_used_metalfx = use_metalfx;
        last_presented_uniforms = last_uniforms;
        return can_direct_present;
    }
};

MetalRenderer::MetalRenderer() : impl_(std::make_unique<Impl>()) {}
MetalRenderer::~MetalRenderer() = default;

bool MetalRenderer::initialize(std::string& out_error) {
    @autoreleasepool {
        impl_->device = MTLCreateSystemDefaultDevice();
        if (!impl_->device) {
            NSArray<id<MTLDevice>>* devs = MTLCopyAllDevices();
            for (id<MTLDevice> d in devs) {
                if (!d.isLowPower && !d.isRemovable) {
                    impl_->device = d;
                    break;
                }
            }
            if (!impl_->device && devs.count > 0) {
                impl_->device = devs[0];
            }
        }
        if (!impl_->device) {
            out_error = "No Metal GPU device available.";
            return false;
        }
        if (!impl_->device.supportsRaytracing) {
            out_error = "Metal hardware raytracing is not supported on this GPU.";
            return false;
        }

        impl_->caps = GpuHardwareCaps{};
        for (uint32_t f = 11u; f >= 7u; --f) {
            if ([impl_->device supportsFamily:static_cast<MTLGPUFamily>(1000u + f)]) {
                impl_->caps.apple_family = f;
                break;
            }
        }
        impl_->caps.supports_metal3 = [impl_->device supportsFamily:MTLGPUFamilyMetal3];
#if defined(__MAC_26_0)
        if (@available(macOS 26.0, *)) {
            impl_->caps.supports_metal4 = [impl_->device supportsFamily:MTLGPUFamilyMetal4];
        }
#endif
        impl_->caps.has_hw_raytracing = (impl_->caps.apple_family >= 9u);
        impl_->caps.has_neural_accelerators = (impl_->caps.apple_family >= 10u);
        impl_->supports_metalfx = [MTLFXTemporalScalerDescriptor supportsDevice:impl_->device];
        impl_->caps.supports_metalfx = impl_->supports_metalfx;
#if defined(__MAC_26_0)
        if (@available(macOS 26.0, *)) {
            impl_->caps.supports_metalfx_denoiser = [MTLFXTemporalDenoisedScalerDescriptor supportsDevice:impl_->device];
        }
#endif
        impl_->queue = [impl_->device newCommandQueue];
        if (!impl_->queue) {
            out_error = "Failed to create MTLCommandQueue.";
            return false;
        }

        std::string types_path, types_src;
        if (!locateShaderFile("GpuTypes.h", types_path, types_src)) {
            out_error = "Could not locate code/gpu/GpuTypes.h";
            return false;
        }

        std::string metal_path, metal_src;
        if (!locateShaderFile("Raytracer.metal", metal_path, metal_src)) {
            out_error = "Could not locate code/gpu/Raytracer.metal";
            return false;
        }

        const std::string inc_token = "#include \"GpuTypes.h\"";
        const size_t pos = metal_src.find(inc_token);
        if (pos != std::string::npos) {
            metal_src.replace(pos, inc_token.size(), types_src);
        } else {
            metal_src = types_src + "\n" + metal_src;
        }

        NSString* nsSource = [NSString stringWithUTF8String:metal_src.c_str()];
        if (!nsSource) {
            out_error = "Failed to convert Metal source to NSString.";
            return false;
        }

        struct MslCandidate {
            MTLLanguageVersion ver;
            uint32_t code;
            const char* label;
        };
        std::vector<MslCandidate> candidates;
#if defined(__MAC_27_0)
        if (@available(macOS 27.0, *)) {
            candidates.push_back({MTLLanguageVersion4_1, 410u, "4.1"});
        }
#endif
#if defined(__MAC_26_0)
        if (@available(macOS 26.0, *)) {
            candidates.push_back({MTLLanguageVersion4_0, 400u, "4.0"});
        }
#endif
#if defined(__MAC_15_0)
        if (@available(macOS 15.0, *)) {
            candidates.push_back({MTLLanguageVersion3_2, 320u, "3.2"});
        }
#endif
#if defined(__MAC_14_0)
        if (@available(macOS 14.0, *)) {
            candidates.push_back({MTLLanguageVersion3_1, 310u, "3.1"});
        }
#endif
#if defined(__MAC_13_0)
        candidates.push_back({MTLLanguageVersion3_0, 300u, "3.0"});
#endif
        candidates.push_back({MTLLanguageVersion2_4, 240u, "2.4"});

        NSError* err = nil;
        double compile_ms = 0.0;
        for (const MslCandidate& cand : candidates) {
            MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
            opts.languageVersion = cand.ver;
            if (@available(macOS 15.0, *)) {
                opts.mathMode = MTLMathModeFast;
            }
            opts.preprocessorMacros = @{
                @"GPU_APPLE_FAMILY": @(impl_->caps.apple_family),
                @"GPU_HAS_METAL4": @(impl_->caps.supports_metal4 ? 1 : 0),
                @"GPU_HAS_HW_RT": @(impl_->caps.has_hw_raytracing ? 1 : 0),
                @"GPU_HAS_NEURAL_ACCEL": @(impl_->caps.has_neural_accelerators ? 1 : 0),
                @"GPU_MSL_VERSION": @(cand.code)
            };

            NSError* tryErr = nil;
            const auto t0 = std::chrono::steady_clock::now();
            id<MTLLibrary> lib = [impl_->device newLibraryWithSource:nsSource options:opts error:&tryErr];
            const auto t1 = std::chrono::steady_clock::now();
            if (lib) {
                impl_->library = lib;
                impl_->caps.msl_version_code = cand.code;
                impl_->caps.msl_version_str = cand.label;
                compile_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
                err = tryErr;
                break;
            }
            err = tryErr;
        }

        if (!impl_->library) {
            out_error = std::string("Metal shader compile failed: ") +
                        (err ? [[err localizedDescription] UTF8String] : "unknown error");
            return false;
        }
        if (err) {
            std::cerr << "[MetalRenderer] Shader compile warnings: "
                      << [[err localizedDescription] UTF8String] << "\n";
        }

        impl_->isect_sphere_fn = [impl_->library newFunctionWithName:@"unitSphereIsect"];
        impl_->isect_box_fn = [impl_->library newFunctionWithName:@"unitBoxIsect"];
        impl_->isect_quad_fn = [impl_->library newFunctionWithName:@"unitQuadIsect"];
        if (!impl_->isect_sphere_fn || !impl_->isect_box_fn || !impl_->isect_quad_fn) {
            out_error = "Missing canonical BBox intersection function(s) in Metal library.";
            return false;
        }

        auto buildPSO = [&](NSString* fnName,
                            __strong id<MTLComputePipelineState>& outPSO,
                            __strong id<MTLIntersectionFunctionTable>* outIFT) -> bool {
            id<MTLFunction> fn = [impl_->library newFunctionWithName:fnName];
            if (!fn) {
                out_error = std::string("Missing Metal kernel: ") + [fnName UTF8String];
                return false;
            }
            NSError* psoErr = nil;
            if (outIFT != nullptr) {
                MTLComputePipelineDescriptor* desc = [[MTLComputePipelineDescriptor alloc] init];
                desc.computeFunction = fn;
                MTLLinkedFunctions* lf = [MTLLinkedFunctions linkedFunctions];
                lf.functions = @[impl_->isect_sphere_fn, impl_->isect_box_fn, impl_->isect_quad_fn];
                desc.linkedFunctions = lf;
                outPSO = [impl_->device newComputePipelineStateWithDescriptor:desc
                                                                      options:MTLPipelineOptionNone
                                                                   reflection:nil
                                                                        error:&psoErr];
            } else {
                outPSO = [impl_->device newComputePipelineStateWithFunction:fn error:&psoErr];
            }
            if (!outPSO) {
                out_error = std::string("Pipeline creation failed for ") + [fnName UTF8String] + ": " +
                            (psoErr ? [[psoErr localizedDescription] UTF8String] : "unknown");
                return false;
            }
            if (outIFT != nullptr) {
                MTLIntersectionFunctionTableDescriptor* iftDesc =
                    [MTLIntersectionFunctionTableDescriptor intersectionFunctionTableDescriptor];
                iftDesc.functionCount = 3;
                id<MTLIntersectionFunctionTable> ift = [outPSO newIntersectionFunctionTableWithDescriptor:iftDesc];
                [ift setFunction:[outPSO functionHandleWithFunction:impl_->isect_sphere_fn] atIndex:0];
                [ift setFunction:[outPSO functionHandleWithFunction:impl_->isect_box_fn] atIndex:1];
                [ift setFunction:[outPSO functionHandleWithFunction:impl_->isect_quad_fn] atIndex:2];
                *outIFT = ift;
            }
            return true;
        };

        if (!buildPSO(@"raytraceKernel", impl_->brute_force_pipeline, &impl_->ift_brute_force) ||
            !buildPSO(@"restirInitKernel", impl_->restir_init_pipeline, &impl_->ift_restir_init) ||
            !buildPSO(@"restirTemporalKernel", impl_->restir_temp_pipeline, nullptr) ||
            !buildPSO(@"restirSpatialKernel", impl_->restir_spatial_pipeline, nullptr) ||
            !buildPSO(@"restirDirectShadeKernel", impl_->restir_direct_shade_pipeline, &impl_->ift_restir_direct) ||
            !buildPSO(@"wfBuildIndirectArgsKernel", impl_->wf_build_indirect_args_pipeline, nullptr) ||
            !buildPSO(@"wavefrontGlossyKernel", impl_->wf_glossy_pipeline, &impl_->ift_wf_glossy) ||
            !buildPSO(@"wavefrontGlassKernel", impl_->wf_glass_pipeline, &impl_->ift_wf_glass) ||
            !buildPSO(@"wfResolveGlassKernel", impl_->wf_resolve_glass_pipeline, nullptr) ||
            !buildPSO(@"extractDenoiseGuidesKernel", impl_->extract_denoiser_guides_pipeline, nullptr) ||
            !buildPSO(@"neuralRayReconstructKernel", impl_->neural_reconstruct_pipeline, nullptr) ||
            !buildPSO(@"presentAccumKernel", impl_->present_accum_pipeline, nullptr) ||
            !buildPSO(@"presentTonemapKernel", impl_->present_tonemap_pipeline, nullptr) ||
            !buildPSO(@"hudOverlayKernel", impl_->hud_overlay_pipeline, nullptr)) {
            return false;
        }

        // Depth32Float render pipeline for MetalFX
        id<MTLFunction> depthVertFn = [impl_->library newFunctionWithName:@"depthVert"];
        id<MTLFunction> depthFragFn = [impl_->library newFunctionWithName:@"depthFrag"];
        if (!depthVertFn || !depthFragFn) {
            out_error = "Missing depthVert or depthFrag function in Metal library.";
            return false;
        }
        MTLRenderPipelineDescriptor* rpd = [[MTLRenderPipelineDescriptor alloc] init];
        rpd.vertexFunction = depthVertFn;
        rpd.fragmentFunction = depthFragFn;
        rpd.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float;
        impl_->depth_pipeline = [impl_->device newRenderPipelineStateWithDescriptor:rpd error:&err];
        if (!impl_->depth_pipeline) {
            out_error = std::string("Depth render pipeline failed: ") +
                        (err ? [[err localizedDescription] UTF8String] : "unknown");
            return false;
        }

        MTLDepthStencilDescriptor* dsd = [[MTLDepthStencilDescriptor alloc] init];
        dsd.depthCompareFunction = MTLCompareFunctionAlways;
        dsd.depthWriteEnabled = YES;
        impl_->depth_state = [impl_->device newDepthStencilStateWithDescriptor:dsd];

        std::cout << "[MetalRenderer] Device: " << deviceName()
                  << " (Apple" << impl_->caps.apple_family << ")"
                  << " | Metal4=" << (impl_->caps.supports_metal4 ? "ON" : "OFF")
                  << " HW-RT=" << (impl_->caps.has_hw_raytracing ? "ON" : "OFF")
                  << " NeuralAccel=" << (impl_->caps.has_neural_accelerators ? "ON" : "OFF")
                  << " MetalFX=" << (impl_->supports_metalfx ? "ON" : "OFF")
                  << " MetalFX-Denoiser=" << (impl_->caps.supports_metalfx_denoiser ? "ON" : "OFF")
                  << " | MSL " << impl_->caps.msl_version_str << " (" << metal_path << ") in " << compile_ms
                  << " ms | maxThreadsPerGroup(init=" << impl_->restir_init_pipeline.maxTotalThreadsPerThreadgroup
                  << ", direct=" << impl_->restir_direct_shade_pipeline.maxTotalThreadsPerThreadgroup
                  << ", wfGlossy=" << impl_->wf_glossy_pipeline.maxTotalThreadsPerThreadgroup
                  << ", wfGlass=" << impl_->wf_glass_pipeline.maxTotalThreadsPerThreadgroup
                  << ")\n";
        return true;
    }
}

void MetalRenderer::uploadScene(const Scene& scene) {
    @autoreleasepool {
        const auto t0 = std::chrono::steady_clock::now();
        GPUSceneData packed = GpuSceneUploader::packScene(scene);

        size_t total_bytes = 0;
        std::vector<id<MTLBuffer>> staging_keepalive;

        id<MTLCommandBuffer> uploadCmd = [impl_->queue commandBuffer];
        id<MTLBlitCommandEncoder> blit = [uploadCmd blitCommandEncoder];

        // 1. Private scene buffers
        impl_->objects_buf = makePrivateBuffer(impl_->device, blit, staging_keepalive, packed.objects, total_bytes);
        impl_->analytic_obj_indices_buf = makePrivateBuffer(impl_->device, blit, staging_keepalive, packed.analytic_object_indices, total_bytes);
        impl_->analytic_emitter_indices_buf = makePrivateBuffer(impl_->device, blit, staging_keepalive, packed.analytic_emitter_indices, total_bytes);
        impl_->analytic_glass_indices_buf = makePrivateBuffer(impl_->device, blit, staging_keepalive, packed.analytic_glass_indices, total_bytes);
        impl_->instance_to_obj_buf = makePrivateBuffer(impl_->device, blit, staging_keepalive, packed.instance_to_obj, total_bytes);
        impl_->tri_shading_buf = makePrivateBuffer(impl_->device, blit, staging_keepalive, packed.tri_shading, total_bytes);
        impl_->vertices_buf = makePrivateBuffer(impl_->device, blit, staging_keepalive, packed.vertices, total_bytes);
        impl_->tri_indices_buf = makePrivateBuffer(impl_->device, blit, staging_keepalive, packed.tri_indices, total_bytes);
        impl_->materials_buf = makePrivateBuffer(impl_->device, blit, staging_keepalive, packed.materials, total_bytes);
        impl_->lights_buf = makePrivateBuffer(impl_->device, blit, staging_keepalive, packed.lights, total_bytes);
        impl_->alias_table_buf = makePrivateBuffer(impl_->device, blit, staging_keepalive, packed.alias_table, total_bytes);
        impl_->mesh_media_buf = makePrivateBuffer(impl_->device, blit, staging_keepalive, packed.mesh_media, total_bytes);
        impl_->blob_media_buf = makePrivateBuffer(impl_->device, blit, staging_keepalive, packed.blob_media, total_bytes);
        impl_->blobs_buf = makePrivateBuffer(impl_->device, blit, staging_keepalive, packed.blobs, total_bytes);
        impl_->perlin_tables_buf = makePrivateBuffer(impl_->device, blit, staging_keepalive, packed.perlin_tables, total_bytes);

        // 2. Hardware MTLTexture uploads (RGBA16Float, MTLStorageModePrivate)
        {
            int max_w = 1;
            int max_h = 1;
            for (const auto& t : packed.image_textures) {
                max_w = std::max(max_w, t->width());
                max_h = std::max(max_h, t->height());
            }
            const NSUInteger arr_len = std::max<NSUInteger>(1u, packed.image_textures.size());
            MTLTextureDescriptor* texDesc = [[MTLTextureDescriptor alloc] init];
            texDesc.textureType = MTLTextureType2DArray;
            texDesc.pixelFormat = MTLPixelFormatRGBA16Float;
            texDesc.width = static_cast<NSUInteger>(max_w);
            texDesc.height = static_cast<NSUInteger>(max_h);
            texDesc.arrayLength = arr_len;
            texDesc.usage = MTLTextureUsageShaderRead;
            texDesc.storageMode = MTLStorageModePrivate;
            impl_->scene_tex_array = [impl_->device newTextureWithDescriptor:texDesc];

            const size_t slice_bytes = static_cast<size_t>(max_w) * static_cast<size_t>(max_h) * 4u * sizeof(uint16_t);
            const size_t bpr = static_cast<size_t>(max_w) * 4u * sizeof(uint16_t);
            const uint16_t one_h = floatToHalf(1.0f);

            if (packed.image_textures.empty()) {
                uint16_t zero4[4] = {one_h, one_h, one_h, one_h};
                id<MTLBuffer> stg = [impl_->device newBufferWithBytes:zero4 length:16 options:MTLResourceStorageModeShared];
                [blit copyFromBuffer:stg
                        sourceOffset:0
                   sourceBytesPerRow:8
                 sourceBytesPerImage:8
                          sourceSize:MTLSizeMake(1, 1, 1)
                           toTexture:impl_->scene_tex_array
                    destinationSlice:0
                    destinationLevel:0
                   destinationOrigin:MTLOriginMake(0, 0, 0)];
                staging_keepalive.push_back(stg);
            } else {
                std::vector<uint16_t> half_buf(static_cast<size_t>(max_w) * static_cast<size_t>(max_h) * 4u);
                for (size_t s = 0; s < packed.image_textures.size(); ++s) {
                    const auto& tex = packed.image_textures[s];
                    const int tw = tex->width();
                    const int th = tex->height();
                    const auto& px = tex->pixels();

                    if (tw == max_w && th == max_h) {
                        for (size_t i = 0; i < px.size(); ++i) {
                            half_buf[4 * i + 0] = floatToHalf(px[i].r);
                            half_buf[4 * i + 1] = floatToHalf(px[i].g);
                            half_buf[4 * i + 2] = floatToHalf(px[i].b);
                            half_buf[4 * i + 3] = one_h;
                        }
                    } else {
                        for (int y = 0; y < max_h; ++y) {
                            const float fy = (static_cast<float>(y) + 0.5f) / static_cast<float>(max_h) * static_cast<float>(th - 1);
                            const int y0 = std::clamp(static_cast<int>(std::floor(fy)), 0, th - 1);
                            const int y1 = std::min(y0 + 1, th - 1);
                            const float ty = fy - static_cast<float>(y0);
                            for (int x = 0; x < max_w; ++x) {
                                const float fx = (static_cast<float>(x) + 0.5f) / static_cast<float>(max_w) * static_cast<float>(tw - 1);
                                const int x0 = std::clamp(static_cast<int>(std::floor(fx)), 0, tw - 1);
                                const int x1 = std::min(x0 + 1, tw - 1);
                                const float tx = fx - static_cast<float>(x0);
                                const glm::vec3 c0 = glm::mix(px[y0 * tw + x0], px[y0 * tw + x1], tx);
                                const glm::vec3 c1 = glm::mix(px[y1 * tw + x0], px[y1 * tw + x1], tx);
                                const glm::vec3 c = glm::mix(c0, c1, ty);
                                const size_t idx = static_cast<size_t>(y) * static_cast<size_t>(max_w) + static_cast<size_t>(x);
                                half_buf[4 * idx + 0] = floatToHalf(c.r);
                                half_buf[4 * idx + 1] = floatToHalf(c.g);
                                half_buf[4 * idx + 2] = floatToHalf(c.b);
                                half_buf[4 * idx + 3] = one_h;
                            }
                        }
                    }

                    id<MTLBuffer> stg = [impl_->device newBufferWithBytes:half_buf.data()
                                                                  length:slice_bytes
                                                                 options:MTLResourceStorageModeShared];
                    [blit copyFromBuffer:stg
                            sourceOffset:0
                       sourceBytesPerRow:bpr
                     sourceBytesPerImage:slice_bytes
                              sourceSize:MTLSizeMake(static_cast<NSUInteger>(max_w), static_cast<NSUInteger>(max_h), 1)
                               toTexture:impl_->scene_tex_array
                        destinationSlice:static_cast<NSUInteger>(s)
                        destinationLevel:0
                       destinationOrigin:MTLOriginMake(0, 0, 0)];
                    staging_keepalive.push_back(stg);
                    total_bytes += slice_bytes;
                }
            }
        }

        auto uploadTexture2D = [&](int tw, int th, const std::vector<glm::vec3>* pixels, bool valid) -> id<MTLTexture> {
            const int w = valid ? std::max(1, tw) : 1;
            const int h = valid ? std::max(1, th) : 1;
            MTLTextureDescriptor* desc =
                [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA16Float
                                                                   width:static_cast<NSUInteger>(w)
                                                                  height:static_cast<NSUInteger>(h)
                                                               mipmapped:NO];
            desc.usage = MTLTextureUsageShaderRead;
            desc.storageMode = MTLStorageModePrivate;
            id<MTLTexture> tex = [impl_->device newTextureWithDescriptor:desc];

            const size_t n = static_cast<size_t>(w) * static_cast<size_t>(h);
            const size_t bytes = n * 4u * sizeof(uint16_t);
            std::vector<uint16_t> half_buf(n * 4u, 0u);
            const uint16_t one_h = floatToHalf(1.0f);
            if (valid && pixels && pixels->size() == n) {
                for (size_t i = 0; i < n; ++i) {
                    const glm::vec3 c = glm::clamp((*pixels)[i], glm::vec3(0.0f), glm::vec3(65500.0f));
                    half_buf[4 * i + 0] = floatToHalf(c.r);
                    half_buf[4 * i + 1] = floatToHalf(c.g);
                    half_buf[4 * i + 2] = floatToHalf(c.b);
                    half_buf[4 * i + 3] = one_h;
                }
            }
            id<MTLBuffer> stg = [impl_->device newBufferWithBytes:half_buf.data()
                                                          length:std::max<size_t>(bytes, 16u)
                                                         options:MTLResourceStorageModeShared];
            [blit copyFromBuffer:stg
                    sourceOffset:0
               sourceBytesPerRow:static_cast<NSUInteger>(w * 8)
             sourceBytesPerImage:static_cast<NSUInteger>(bytes)
                      sourceSize:MTLSizeMake(static_cast<NSUInteger>(w), static_cast<NSUInteger>(h), 1)
                       toTexture:tex
                destinationSlice:0
                destinationLevel:0
               destinationOrigin:MTLOriginMake(0, 0, 0)];
            staging_keepalive.push_back(stg);
            total_bytes += bytes;
            return tex;
        };

        impl_->has_env_tex = (packed.env_map && packed.env_map->valid());
        impl_->env_tex = uploadTexture2D(
            impl_->has_env_tex ? packed.env_map->width() : 1,
            impl_->has_env_tex ? packed.env_map->height() : 1,
            impl_->has_env_tex ? &packed.env_map->pixels() : nullptr,
            impl_->has_env_tex
        );

        impl_->has_caustic_tex = packed.has_caustic_map;
        impl_->caustic_tex = uploadTexture2D(
            packed.caustic_w,
            packed.caustic_h,
            packed.has_caustic_map ? &packed.caustic_irradiance : nullptr,
            packed.has_caustic_map
        );

        [blit endEncoding];
        [uploadCmd commit];
        [uploadCmd waitUntilCompleted];
        staging_keepalive.clear();

        // 3. Build Native Metal BLASes & TLAS
        impl_->blas_list.clear();
        impl_->blas_ns_array = nil;
        impl_->dyn_inst_count = 0;
        impl_->tlas = nil;
        impl_->has_tlas_meshes = !packed.mesh_instances.empty();
        impl_->has_dynamic_override = false;
        impl_->dyn_dirty_for_next_frame = false;
        impl_->dyn_ring_slot = 0;
        for (int r = 0; r < Impl::kDynRing; ++r) {
            impl_->dyn_objects_buf[r] = nil;
            impl_->dyn_materials_buf[r] = nil;
            impl_->dyn_lights_buf[r] = nil;
            impl_->dyn_alias_buf[r] = nil;
            impl_->dyn_inst_buf[r] = nil;
            impl_->dyn_tlas[r] = nil;
            impl_->dyn_tlas_scratch[r] = nil;
        }

        id<MTLCommandBuffer> rtCmd = [impl_->queue commandBuffer];
        id<MTLAccelerationStructureCommandEncoder> accEnc = [rtCmd accelerationStructureCommandEncoder];
        std::vector<id<MTLBuffer>> rt_keepalive;

        if (impl_->has_tlas_meshes) {
            NSMutableArray<id<MTLAccelerationStructure>>* blasArray =
                [NSMutableArray arrayWithCapacity:packed.unique_meshes.size() + 3u];

            for (const GPUMeshUploadRange& um : packed.unique_meshes) {
                MTLAccelerationStructureTriangleGeometryDescriptor* geom =
                    [MTLAccelerationStructureTriangleGeometryDescriptor descriptor];
                geom.vertexBuffer = impl_->vertices_buf;
                geom.vertexBufferOffset = static_cast<NSUInteger>(um.vertex_offset) * sizeof(GPUVertex);
                geom.vertexStride = sizeof(GPUVertex);
                geom.vertexFormat = MTLAttributeFormatFloat3;
                geom.indexBuffer = impl_->tri_indices_buf;
                geom.indexBufferOffset = static_cast<NSUInteger>(um.tri_offset) * 3u * sizeof(uint32_t);
                geom.indexType = MTLIndexTypeUInt32;
                geom.triangleCount = static_cast<NSUInteger>(um.tri_count);
                geom.opaque = YES;

                MTLPrimitiveAccelerationStructureDescriptor* blasDesc =
                    [MTLPrimitiveAccelerationStructureDescriptor descriptor];
                blasDesc.geometryDescriptors = @[geom];

                MTLAccelerationStructureSizes sizes = [impl_->device accelerationStructureSizesWithDescriptor:blasDesc];
                id<MTLAccelerationStructure> blas =
                    [impl_->device newAccelerationStructureWithSize:sizes.accelerationStructureSize];
                id<MTLBuffer> scratch =
                    [impl_->device newBufferWithLength:std::max<NSUInteger>(sizes.buildScratchBufferSize, 16u)
                                               options:MTLResourceStorageModePrivate];
                [accEnc buildAccelerationStructure:blas descriptor:blasDesc scratchBuffer:scratch scratchBufferOffset:0];
                rt_keepalive.push_back(scratch);
                [blasArray addObject:blas];
                impl_->blas_list.push_back(blas);
                total_bytes += sizes.accelerationStructureSize;
            }

            auto appendCanonicalBBoxBLAS = [&](const MTLPackedFloat3& bmin, const MTLPackedFloat3& bmax) {
                MTLAxisAlignedBoundingBox aabb;
                aabb.min = bmin;
                aabb.max = bmax;
                id<MTLBuffer> bbBuf = [impl_->device newBufferWithBytes:&aabb length:sizeof(aabb) options:MTLResourceStorageModeShared];
                rt_keepalive.push_back(bbBuf);

                MTLAccelerationStructureBoundingBoxGeometryDescriptor* bbGeom =
                    [MTLAccelerationStructureBoundingBoxGeometryDescriptor descriptor];
                bbGeom.boundingBoxBuffer = bbBuf;
                bbGeom.boundingBoxBufferOffset = 0;
                bbGeom.boundingBoxStride = sizeof(MTLAxisAlignedBoundingBox);
                bbGeom.boundingBoxCount = 1;
                bbGeom.opaque = NO;

                MTLPrimitiveAccelerationStructureDescriptor* blasDesc =
                    [MTLPrimitiveAccelerationStructureDescriptor descriptor];
                blasDesc.geometryDescriptors = @[bbGeom];

                MTLAccelerationStructureSizes sizes = [impl_->device accelerationStructureSizesWithDescriptor:blasDesc];
                id<MTLAccelerationStructure> blas =
                    [impl_->device newAccelerationStructureWithSize:sizes.accelerationStructureSize];
                id<MTLBuffer> scratch =
                    [impl_->device newBufferWithLength:std::max<NSUInteger>(sizes.buildScratchBufferSize, 16u)
                                               options:MTLResourceStorageModePrivate];
                [accEnc buildAccelerationStructure:blas descriptor:blasDesc scratchBuffer:scratch scratchBufferOffset:0];
                rt_keepalive.push_back(scratch);
                [blasArray addObject:blas];
                impl_->blas_list.push_back(blas);
                total_bytes += sizes.accelerationStructureSize;
            };
            appendCanonicalBBoxBLAS(MTLPackedFloat3Make(-1.001f, -1.001f, -1.001f),
                                    MTLPackedFloat3Make( 1.001f,  1.001f,  1.001f)); // 0: Unit Sphere
            appendCanonicalBBoxBLAS(MTLPackedFloat3Make(-1.001f, -1.001f, -1.001f),
                                    MTLPackedFloat3Make( 1.001f,  1.001f,  1.001f)); // 1: Unit Box
            appendCanonicalBBoxBLAS(MTLPackedFloat3Make(-0.002f, -0.002f, -0.002f),
                                    MTLPackedFloat3Make( 1.002f,  1.002f,  0.002f)); // 2: Unit Quad

            const size_t inst_count = packed.mesh_instances.size();
            id<MTLBuffer> instBuf = [impl_->device newBufferWithLength:inst_count * sizeof(MTLAccelerationStructureInstanceDescriptor)
                                                              options:MTLResourceStorageModeShared];
            auto* instPtr = static_cast<MTLAccelerationStructureInstanceDescriptor*>([instBuf contents]);
            for (size_t i = 0; i < inst_count; ++i) {
                const GPUMeshInstanceDesc& src = packed.mesh_instances[i];
                MTLAccelerationStructureInstanceDescriptor& dst = instPtr[i];
                dst.transformationMatrix.columns[0] = MTLPackedFloat3Make(src.transform[0][0], src.transform[0][1], src.transform[0][2]);
                dst.transformationMatrix.columns[1] = MTLPackedFloat3Make(src.transform[1][0], src.transform[1][1], src.transform[1][2]);
                dst.transformationMatrix.columns[2] = MTLPackedFloat3Make(src.transform[2][0], src.transform[2][1], src.transform[2][2]);
                dst.transformationMatrix.columns[3] = MTLPackedFloat3Make(src.transform[3][0], src.transform[3][1], src.transform[3][2]);
                dst.options = (src.is_analytic_bbox != 0u)
                    ? MTLAccelerationStructureInstanceOptionNone
                    : (MTLAccelerationStructureInstanceOptionDisableTriangleCulling |
                       MTLAccelerationStructureInstanceOptionOpaque);
                dst.mask = src.rt_mask;
                dst.intersectionFunctionTableOffset = src.ift_offset;
                dst.accelerationStructureIndex = src.mesh_idx;
            }
            rt_keepalive.push_back(instBuf);
            impl_->blas_ns_array = blasArray;
            impl_->dyn_inst_count = inst_count;

            MTLInstanceAccelerationStructureDescriptor* tlasDesc =
                [MTLInstanceAccelerationStructureDescriptor descriptor];
            tlasDesc.instancedAccelerationStructures = blasArray;
            tlasDesc.instanceDescriptorBuffer = instBuf;
            tlasDesc.instanceCount = static_cast<NSUInteger>(inst_count);
            tlasDesc.instanceDescriptorType = MTLAccelerationStructureInstanceDescriptorTypeDefault;

            MTLAccelerationStructureSizes tlasSizes = [impl_->device accelerationStructureSizesWithDescriptor:tlasDesc];
            impl_->tlas = [impl_->device newAccelerationStructureWithSize:tlasSizes.accelerationStructureSize];
            id<MTLBuffer> tlasScratch =
                [impl_->device newBufferWithLength:std::max<NSUInteger>(tlasSizes.buildScratchBufferSize, 16u)
                                           options:MTLResourceStorageModePrivate];
            [accEnc buildAccelerationStructure:impl_->tlas descriptor:tlasDesc scratchBuffer:tlasScratch scratchBufferOffset:0];
            rt_keepalive.push_back(tlasScratch);
            total_bytes += tlasSizes.accelerationStructureSize;
        } else {
            // Minimal dummy TLAS so binding index 1 is always valid on mesh-free scenes
            const float dummy_verts[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};
            const uint32_t dummy_idx[3] = {0, 1, 2};
            id<MTLBuffer> dv = [impl_->device newBufferWithBytes:dummy_verts length:sizeof(dummy_verts) options:MTLResourceStorageModeShared];
            id<MTLBuffer> di = [impl_->device newBufferWithBytes:dummy_idx length:sizeof(dummy_idx) options:MTLResourceStorageModeShared];
            rt_keepalive.push_back(dv);
            rt_keepalive.push_back(di);

            MTLAccelerationStructureTriangleGeometryDescriptor* geom =
                [MTLAccelerationStructureTriangleGeometryDescriptor descriptor];
            geom.vertexBuffer = dv;
            geom.vertexStride = 12;
            geom.vertexFormat = MTLAttributeFormatFloat3;
            geom.indexBuffer = di;
            geom.indexType = MTLIndexTypeUInt32;
            geom.triangleCount = 1;
            geom.opaque = YES;

            MTLPrimitiveAccelerationStructureDescriptor* blasDesc =
                [MTLPrimitiveAccelerationStructureDescriptor descriptor];
            blasDesc.geometryDescriptors = @[geom];
            MTLAccelerationStructureSizes bSizes = [impl_->device accelerationStructureSizesWithDescriptor:blasDesc];
            id<MTLAccelerationStructure> dummyBlas = [impl_->device newAccelerationStructureWithSize:bSizes.accelerationStructureSize];
            id<MTLBuffer> bScratch = [impl_->device newBufferWithLength:std::max<NSUInteger>(bSizes.buildScratchBufferSize, 16u) options:MTLResourceStorageModePrivate];
            [accEnc buildAccelerationStructure:dummyBlas descriptor:blasDesc scratchBuffer:bScratch scratchBufferOffset:0];
            rt_keepalive.push_back(bScratch);
            impl_->blas_list.push_back(dummyBlas);

            MTLAccelerationStructureInstanceDescriptor inst{};
            inst.transformationMatrix.columns[0] = MTLPackedFloat3Make(1, 0, 0);
            inst.transformationMatrix.columns[1] = MTLPackedFloat3Make(0, 1, 0);
            inst.transformationMatrix.columns[2] = MTLPackedFloat3Make(0, 0, 1);
            inst.transformationMatrix.columns[3] = MTLPackedFloat3Make(0, 0, 0);
            inst.mask = 0u;
            id<MTLBuffer> instBuf = [impl_->device newBufferWithBytes:&inst length:sizeof(inst) options:MTLResourceStorageModeShared];
            rt_keepalive.push_back(instBuf);

            MTLInstanceAccelerationStructureDescriptor* tlasDesc = [MTLInstanceAccelerationStructureDescriptor descriptor];
            tlasDesc.instancedAccelerationStructures = @[dummyBlas];
            tlasDesc.instanceDescriptorBuffer = instBuf;
            tlasDesc.instanceCount = 1;
            tlasDesc.instanceDescriptorType = MTLAccelerationStructureInstanceDescriptorTypeDefault;
            MTLAccelerationStructureSizes tSizes = [impl_->device accelerationStructureSizesWithDescriptor:tlasDesc];
            impl_->tlas = [impl_->device newAccelerationStructureWithSize:tSizes.accelerationStructureSize];
            id<MTLBuffer> tScratch = [impl_->device newBufferWithLength:std::max<NSUInteger>(tSizes.buildScratchBufferSize, 16u) options:MTLResourceStorageModePrivate];
            [accEnc buildAccelerationStructure:impl_->tlas descriptor:tlasDesc scratchBuffer:tScratch scratchBufferOffset:0];
            rt_keepalive.push_back(tScratch);
        }

        [accEnc endEncoding];
        [rtCmd commit];
        [rtCmd waitUntilCompleted];
        rt_keepalive.clear();

        impl_->scene_gpu_bytes = total_bytes;
        impl_->num_analytic_bounded = packed.num_analytic_bounded;
        impl_->num_analytic_infinite = packed.num_analytic_infinite;
        impl_->num_analytic_emitters = static_cast<uint32_t>(packed.analytic_emitter_indices.size());
        impl_->num_lights = static_cast<uint32_t>(packed.lights.size());
        impl_->num_mesh_media = static_cast<uint32_t>(packed.mesh_media.size());
        impl_->num_blob_media = static_cast<uint32_t>(packed.blob_media.size());
        impl_->num_analytic_glass = static_cast<uint32_t>(packed.analytic_glass_indices.size());
        impl_->has_mesh_glass = packed.has_mesh_glass;
        impl_->has_any_volumes = packed.has_any_volumes;
        impl_->vol_union_bmin = packed.vol_union_bmin;
        impl_->vol_union_bmax = packed.vol_union_bmax;
        impl_->mesh_glass_bmin = packed.mesh_glass_bmin;
        impl_->mesh_glass_bmax = packed.mesh_glass_bmax;

        impl_->ambient_light = scene.ambient_light;
        impl_->background_color = scene.background_color;
        if (impl_->has_env_tex) {
            impl_->env_intensity = packed.env_map->intensity();
            impl_->env_rotation_rad = packed.env_map->rotationRad();
            impl_->env_max_radiance = packed.env_map->maxRadiance();
        } else {
            impl_->env_intensity = 1.0f;
            impl_->env_rotation_rad = 0.0f;
            impl_->env_max_radiance = 25.0f;
        }
        impl_->enable_photons = scene.enable_photons && impl_->has_caustic_tex;
        impl_->floor_y = scene.floor_y;
        impl_->floor_min_xz = scene.floor_min_xz;
        impl_->floor_max_xz = scene.floor_max_xz;

        impl_->out_tex_dirty = false;
        impl_->out_tex_dirty = false;
        resetTemporalHistory();
        resetMetalFXHistory();

        const auto t1 = std::chrono::steady_clock::now();
        const double upload_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        std::cout << "[MetalRenderer] Uploaded Native RT scene: " << packed.objects.size() << " objects ("
                  << packed.mesh_instances.size() << " RT instances, " << packed.tri_shading.size() << " tris), "
                  << packed.lights.size() << " lights (Alias Table), "
                  << packed.image_textures.size() << " HW textures, "
                  << (static_cast<double>(total_bytes) / (1024.0 * 1024.0)) << " MB in "
                  << upload_ms << " ms\n";
    }
}

void MetalRenderer::updateDynamicScene(const GPUSceneData& dyn_packed) {
    @autoreleasepool {
        if (!impl_->device) return;

        auto ensureSharedBuf = [&](__strong id<MTLBuffer>& buf, size_t min_bytes, const void* src_ptr, size_t copy_bytes) {
            const size_t alloc = std::max<size_t>(min_bytes, 16u);
            if (!buf || [buf length] < alloc) {
                buf = [impl_->device newBufferWithLength:alloc options:MTLResourceStorageModeShared];
            }
            if (copy_bytes > 0 && src_ptr) {
                std::memcpy([buf contents], src_ptr, copy_bytes);
            } else {
                std::memset([buf contents], 0, alloc);
            }
        };

        const int slot = (impl_->dyn_ring_slot + 1) % Impl::kDynRing;
        impl_->dyn_ring_slot = slot;

        ensureSharedBuf(impl_->dyn_objects_buf[slot], dyn_packed.objects.size() * sizeof(GPUObject),
                        dyn_packed.objects.data(), dyn_packed.objects.size() * sizeof(GPUObject));
        ensureSharedBuf(impl_->dyn_materials_buf[slot], dyn_packed.materials.size() * sizeof(GPUMaterial),
                        dyn_packed.materials.data(), dyn_packed.materials.size() * sizeof(GPUMaterial));
        ensureSharedBuf(impl_->dyn_lights_buf[slot], dyn_packed.lights.size() * sizeof(GPULight),
                        dyn_packed.lights.data(), dyn_packed.lights.size() * sizeof(GPULight));
        ensureSharedBuf(impl_->dyn_alias_buf[slot], dyn_packed.alias_table.size() * sizeof(GPUAliasEntry),
                        dyn_packed.alias_table.data(), dyn_packed.alias_table.size() * sizeof(GPUAliasEntry));

        if (impl_->has_tlas_meshes && !dyn_packed.mesh_instances.empty() && impl_->blas_ns_array != nil) {
            const size_t ic = dyn_packed.mesh_instances.size();
            const size_t ibytes = ic * sizeof(MTLAccelerationStructureInstanceDescriptor);
                if (!impl_->dyn_inst_buf[slot] || [impl_->dyn_inst_buf[slot] length] < ibytes) {
                impl_->dyn_inst_buf[slot] = [impl_->device newBufferWithLength:ibytes options:MTLResourceStorageModeShared];
            }
            auto* instPtr = static_cast<MTLAccelerationStructureInstanceDescriptor*>([impl_->dyn_inst_buf[slot] contents]);
            for (size_t i = 0; i < ic; ++i) {
                const GPUMeshInstanceDesc& src = dyn_packed.mesh_instances[i];
                MTLAccelerationStructureInstanceDescriptor& dst = instPtr[i];
                dst.transformationMatrix.columns[0] = MTLPackedFloat3Make(src.transform[0][0], src.transform[0][1], src.transform[0][2]);
                dst.transformationMatrix.columns[1] = MTLPackedFloat3Make(src.transform[1][0], src.transform[1][1], src.transform[1][2]);
                dst.transformationMatrix.columns[2] = MTLPackedFloat3Make(src.transform[2][0], src.transform[2][1], src.transform[2][2]);
                dst.transformationMatrix.columns[3] = MTLPackedFloat3Make(src.transform[3][0], src.transform[3][1], src.transform[3][2]);
                dst.options = (src.is_analytic_bbox != 0u)
                    ? MTLAccelerationStructureInstanceOptionNone
                    : (MTLAccelerationStructureInstanceOptionDisableTriangleCulling |
                       MTLAccelerationStructureInstanceOptionOpaque);
                dst.mask = src.rt_mask;
                dst.intersectionFunctionTableOffset = src.ift_offset;
                dst.accelerationStructureIndex = src.mesh_idx;
            }

            if (!impl_->dyn_tlas[slot] || !impl_->dyn_tlas_scratch[slot]) {
                MTLInstanceAccelerationStructureDescriptor* tlasDesc =
                    [MTLInstanceAccelerationStructureDescriptor descriptor];
                tlasDesc.instancedAccelerationStructures = impl_->blas_ns_array;
                tlasDesc.instanceDescriptorBuffer = impl_->dyn_inst_buf[slot];
                tlasDesc.instanceCount = static_cast<NSUInteger>(ic);
                tlasDesc.instanceDescriptorType = MTLAccelerationStructureInstanceDescriptorTypeDefault;
                MTLAccelerationStructureSizes sizes = [impl_->device accelerationStructureSizesWithDescriptor:tlasDesc];
                impl_->dyn_tlas[slot] = [impl_->device newAccelerationStructureWithSize:sizes.accelerationStructureSize];
                impl_->dyn_tlas_scratch[slot] = [impl_->device newBufferWithLength:std::max<NSUInteger>(sizes.buildScratchBufferSize, 16u)
                                                                          options:MTLResourceStorageModePrivate];
            }
        }

        impl_->num_lights = static_cast<uint32_t>(dyn_packed.lights.size());
        impl_->has_mesh_glass = dyn_packed.has_mesh_glass;
        impl_->mesh_glass_bmin = dyn_packed.mesh_glass_bmin;
        impl_->mesh_glass_bmax = dyn_packed.mesh_glass_bmax;
        impl_->has_dynamic_override = true;
        impl_->dyn_dirty_for_next_frame = true;
    }
}

void MetalRenderer::setHudState(const GPUHudUniforms& hud) {
    impl_->hud_state = hud;
}

void MetalRenderer::resetTemporalHistory() {
    impl_->has_prev_frame = false;
    impl_->gbuf_curr_idx = 0;
    impl_->prev_render_w = 0u;
    impl_->prev_render_h = 0u;
}

void MetalRenderer::resetMetalFXHistory() {
    impl_->fx_needs_reset = true;
}

void MetalRenderer::resize(int width, int height) {
    const int w = std::max(64, width);
    const int h = std::max(64, height);
    if (impl_->width == w && impl_->height == h && impl_->raw_hdr_tex && impl_->out_tex) {
        return;
    }

    @autoreleasepool {
        impl_->width = w;
        impl_->height = h;
        impl_->fx_scaler = nil;
#if defined(__MAC_26_0)
        if (@available(macOS 26.0, *)) {
            impl_->fx_denoised_scaler = nil;
        }
#endif
        impl_->fx_spatial_scaler = nil;
        impl_->fx_use_spatial_cascade = false;
        impl_->fx_using_denoised_scaler = false;
        impl_->fx_in_w = 0;
        impl_->fx_in_h = 0;
        impl_->fx_mid_w = 0;
        impl_->fx_mid_h = 0;
        impl_->fx_color_tex = nil;
        impl_->fx_neural_tex = nil;
        impl_->fx_depth_tex = nil;
        impl_->fx_motion_tex = nil;
        impl_->fx_diff_alb_tex = nil;
        impl_->fx_spec_alb_tex = nil;
        impl_->fx_normal_tex = nil;
        impl_->fx_rough_tex = nil;
        impl_->fx_mid_tex = nil;
        impl_->fx_output_tex = nil;

        auto makeTex = [&](MTLPixelFormat fmt, MTLTextureUsage usage, MTLStorageMode sm) -> id<MTLTexture> {
            MTLTextureDescriptor* d =
                [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:fmt
                                                                   width:static_cast<NSUInteger>(w)
                                                                  height:static_cast<NSUInteger>(h)
                                                               mipmapped:NO];
            d.usage = usage;
            d.storageMode = sm;
            return [impl_->device newTextureWithDescriptor:d];
        };

        impl_->raw_hdr_tex = makeTex(MTLPixelFormatRGBA16Float, MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite, MTLStorageModePrivate);
        impl_->raw_neural_tex = makeTex(MTLPixelFormatRGBA16Float, MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite, MTLStorageModePrivate);
        impl_->accum_tex = makeTex(MTLPixelFormatRGBA32Float, MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite, MTLStorageModePrivate);
        impl_->out_tex = makeTex(MTLPixelFormatBGRA8Unorm, MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite, MTLStorageModeShared);

        const size_t num_pixels = static_cast<size_t>(w) * static_cast<size_t>(h);
        const size_t gbuf_bytes = std::max<size_t>(num_pixels * sizeof(GPUGBufferPixel), 16u);
        const size_t res_bytes = std::max<size_t>(num_pixels * sizeof(GPUReservoir), 16u);
        const size_t idx_queue_bytes = std::max<size_t>(num_pixels * sizeof(uint32_t), 16u);
        const size_t glass_ray_bytes = std::max<size_t>(num_pixels * 2u * sizeof(GPUWavefrontRay), 16u);
        const size_t wf_rgb_bytes = std::max<size_t>(num_pixels * 4u * sizeof(uint32_t), 16u);

        impl_->gbuffer_buf[0] = [impl_->device newBufferWithLength:gbuf_bytes options:MTLResourceStorageModePrivate];
        impl_->gbuffer_buf[1] = [impl_->device newBufferWithLength:gbuf_bytes options:MTLResourceStorageModePrivate];
        impl_->init_reservoir_buf = [impl_->device newBufferWithLength:res_bytes options:MTLResourceStorageModePrivate];
        impl_->prev_reservoir_buf = [impl_->device newBufferWithLength:res_bytes options:MTLResourceStorageModePrivate];
        impl_->temp_reservoir_buf = [impl_->device newBufferWithLength:res_bytes options:MTLResourceStorageModePrivate];
        impl_->spatial_reservoir_buf = [impl_->device newBufferWithLength:res_bytes options:MTLResourceStorageModePrivate];

        impl_->glossy_queue_buf = [impl_->device newBufferWithLength:idx_queue_bytes options:MTLResourceStorageModePrivate];
        impl_->glass_pixel_list_buf = [impl_->device newBufferWithLength:idx_queue_bytes options:MTLResourceStorageModePrivate];
        impl_->glass_ray_queue_buf = [impl_->device newBufferWithLength:glass_ray_bytes options:MTLResourceStorageModePrivate];
        impl_->wf_pixel_rgb_buf = [impl_->device newBufferWithLength:wf_rgb_bytes options:MTLResourceStorageModePrivate];
        impl_->wf_counters_buf = [impl_->device newBufferWithLength:16u options:MTLResourceStorageModePrivate];
        impl_->wf_indirect_args_buf = [impl_->device newBufferWithLength:48u options:MTLResourceStorageModePrivate];

        impl_->out_tex_dirty = false;
        impl_->out_tex_dirty = false;
        resetTemporalHistory();
        resetMetalFXHistory();
    }
}

int MetalRenderer::width() const { return impl_->width; }
int MetalRenderer::height() const { return impl_->height; }
bool MetalRenderer::supportsMetalFX() const { return impl_->supports_metalfx; }
bool MetalRenderer::isUsingSpatialCascade() const { return impl_->fx_use_spatial_cascade; }
GpuHardwareCaps MetalRenderer::hardwareCaps() const { return impl_->caps; }

std::string MetalRenderer::deviceName() const {
    if (!impl_->device) return "Unknown";
    return std::string([[impl_->device name] UTF8String]);
}

size_t MetalRenderer::sceneGPUMemoryBytes() const {
    return impl_->scene_gpu_bytes;
}

void MetalRenderer::encodeFrameToDrawable(id<MTLTexture> drawable_tex,
                                          id<CAMetalDrawable> drawable,
                                          const CameraState& cam,
                                          const RenderSettings& settings,
                                          uint32_t frame_index,
                                          bool use_metalfx,
                                          float active_scale,
                                          void (^completion_handler)(double gpu_ms)) {
    @autoreleasepool {
        if (!impl_->brute_force_pipeline || !drawable_tex || !drawable) return;

        const int dw = static_cast<int>(drawable_tex.width);
        const int dh = static_cast<int>(drawable_tex.height);
        if (dw <= 0 || dh <= 0) return;
        if (impl_->width != dw || impl_->height != dh) {
            resize(dw, dh);
        }

        id<MTLCommandBuffer> cmd = [impl_->queue commandBuffer];
        const bool direct_present = impl_->encodeFrame(
            cmd, cam, settings, frame_index, use_metalfx, active_scale, drawable_tex
        );

        if (!direct_present) {
            id<MTLBlitCommandEncoder> blit = [cmd blitCommandEncoder];
            const NSUInteger cw = static_cast<NSUInteger>(std::min(impl_->width, dw));
            const NSUInteger ch = static_cast<NSUInteger>(std::min(impl_->height, dh));
            [blit copyFromTexture:impl_->out_tex
                      sourceSlice:0
                      sourceLevel:0
                     sourceOrigin:MTLOriginMake(0, 0, 0)
                       sourceSize:MTLSizeMake(cw, ch, 1)
                        toTexture:drawable_tex
                 destinationSlice:0
                 destinationLevel:0
                destinationOrigin:MTLOriginMake(0, 0, 0)];
            [blit endEncoding];
        }

        [cmd presentDrawable:drawable];
        if (completion_handler) {
            [cmd addCompletedHandler:^(id<MTLCommandBuffer> cb) {
                const double gpu_ms = (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
                completion_handler(gpu_ms);
            }];
        }
        [cmd commit];
    }
}

double MetalRenderer::renderHeadless(int num_frames,
                                     const CameraState& cam,
                                     const RenderSettings& settings,
                                     double& out_avg_gpu_ms,
                                     double* out_avg_latency_ms,
                                     const std::function<void(uint32_t frame_idx, double dt, CameraState&, RenderSettings&)>& step_cb) {
    @autoreleasepool {
        out_avg_gpu_ms = 0.0;
        if (out_avg_latency_ms) *out_avg_latency_ms = 0.0;
        if (!impl_->brute_force_pipeline || impl_->width <= 0 || impl_->height <= 0 || num_frames <= 0) {
            return 0.0;
        }

        CameraState sim_cam = cam;
        RenderSettings sim_settings = settings;
        if (sim_settings.in_motion && sim_settings.enable_low_latency_motion) {
            if (sim_settings.restir_mode == ReSTIRMode::OFF) {
                sim_settings.restir_mode = ReSTIRMode::FULL;
            }
            sim_settings.spp_per_frame = 1;
            sim_settings.restir_m_init = std::min(sim_settings.restir_m_init, 6u);
            sim_settings.restir_spatial_neighbors = std::min(sim_settings.restir_spatial_neighbors, 2u);
            sim_settings.max_depth = std::min(sim_settings.max_depth, 3);
        }

        const int max_inflight = (sim_settings.in_motion && sim_settings.enable_low_latency_motion) ? 1 : (step_cb ? 3 : 4);
        dispatch_semaphore_t inflight_sem = dispatch_semaphore_create(max_inflight);
        std::atomic<uint64_t> total_gpu_ns{0};
        std::atomic<uint64_t> total_lat_ns{0};
        std::atomic<uint64_t>* p_total_gpu_ns = &total_gpu_ns;
        std::atomic<uint64_t>* p_total_lat_ns = &total_lat_ns;

        const auto wall_t0 = std::chrono::steady_clock::now();
        id<MTLCommandBuffer> last_cmd = nil;

        for (int f = 0; f < num_frames; ++f) {
            dispatch_semaphore_wait(inflight_sem, DISPATCH_TIME_FOREVER);

            if (step_cb) {
                step_cb(static_cast<uint32_t>(f), 1.0 / 60.0, sim_cam, sim_settings);
            } else if (sim_settings.in_motion) {
                sim_cam.yaw_rad += 0.012f;
                const float phase = static_cast<float>(f) * 0.1f;
                sim_cam.eye += 0.015f * std::sin(phase) * sim_cam.right +
                               0.010f * std::cos(phase) * sim_cam.forward;
                sim_cam.updateBasisFromYawPitch();
            }

            const bool use_metalfx = impl_->supports_metalfx &&
                                     (sim_settings.restir_mode != ReSTIRMode::OFF) &&
                                     ((sim_settings.upscale_mode == UpscaleMode::METALFX) ||
                                      (sim_settings.in_motion && sim_settings.upscale_mode == UpscaleMode::DYNAMIC));
            const float active_scale = use_metalfx ? sim_settings.render_scale : 1.0f;

            const uint32_t dispatch_frame =
                (sim_settings.enable_accumulation && !use_metalfx && !sim_settings.in_motion)
                    ? static_cast<uint32_t>(f)
                    : 0u;

            id<MTLCommandBuffer> cmd = [impl_->queue commandBuffer];
            impl_->encodeFrame(cmd, sim_cam, sim_settings, dispatch_frame, use_metalfx, active_scale);

            const auto t_submit = std::chrono::steady_clock::now();
            [cmd addCompletedHandler:^(id<MTLCommandBuffer> cb) {
                const auto t_complete = std::chrono::steady_clock::now();
                const uint64_t lat_ns = static_cast<uint64_t>(std::max<int64_t>(
                    0, std::chrono::duration_cast<std::chrono::nanoseconds>(t_complete - t_submit).count()));
                p_total_lat_ns->fetch_add(lat_ns, std::memory_order_relaxed);

                const double gpu_sec = std::max(0.0, cb.GPUEndTime - cb.GPUStartTime);
                const uint64_t ns = static_cast<uint64_t>(gpu_sec * 1e9);
                p_total_gpu_ns->fetch_add(ns, std::memory_order_relaxed);
                dispatch_semaphore_signal(inflight_sem);
            }];
            [cmd commit];
            last_cmd = cmd;
        }

        if (last_cmd) {
            [last_cmd waitUntilCompleted];
        }
        for (int i = 0; i < max_inflight; ++i) {
            dispatch_semaphore_wait(inflight_sem, DISPATCH_TIME_FOREVER);
        }
        for (int i = 0; i < max_inflight; ++i) {
            dispatch_semaphore_signal(inflight_sem);
        }

        const auto wall_t1 = std::chrono::steady_clock::now();
        const double wall_sec = std::chrono::duration<double>(wall_t1 - wall_t0).count();
        out_avg_gpu_ms = (static_cast<double>(total_gpu_ns.load(std::memory_order_relaxed)) * 1e-6) /
                         static_cast<double>(num_frames);
        if (out_avg_latency_ms) {
            *out_avg_latency_ms = (static_cast<double>(total_lat_ns.load(std::memory_order_relaxed)) * 1e-6) /
                                  static_cast<double>(num_frames);
        }
        return wall_sec;
    }
}

bool MetalRenderer::savePNG(const std::string& path) {
    @autoreleasepool {
        if (!impl_->out_tex || impl_->width <= 0 || impl_->height <= 0) {
            return false;
        }

        if (impl_->out_tex_dirty && impl_->present_tonemap_pipeline != nil) {
            id<MTLTexture> src_tex = impl_->last_used_metalfx ? impl_->fx_output_tex : impl_->accum_tex;
            if (src_tex != nil) {
                id<MTLCommandBuffer> pcmd = [impl_->queue commandBuffer];
                id<MTLComputeCommandEncoder> tenc = [pcmd computeCommandEncoder];
                [tenc setComputePipelineState:impl_->present_tonemap_pipeline];
                [tenc setTexture:src_tex atIndex:0];
                [tenc setTexture:impl_->out_tex atIndex:1];
                [tenc setBytes:&impl_->last_presented_uniforms length:sizeof(GPUUniforms) atIndex:0];
                [tenc dispatchThreads:MTLSizeMake(static_cast<NSUInteger>(impl_->width),
                                                  static_cast<NSUInteger>(impl_->height), 1)
                 threadsPerThreadgroup:MTLSizeMake(16, 8, 1)];
                [tenc endEncoding];
                if (impl_->hud_state.dims_flags.z != 0u && impl_->hud_overlay_pipeline != nil) {
                    id<MTLComputeCommandEncoder> henc = [pcmd computeCommandEncoder];
                    impl_->encodeHudOverlay(henc, impl_->out_tex);
                    [henc endEncoding];
                }
                [pcmd commit];
                [pcmd waitUntilCompleted];
                impl_->out_tex_dirty = false;
            }
        }

        id<MTLCommandBuffer> sync_cmd = [impl_->queue commandBuffer];
        [sync_cmd commit];
        [sync_cmd waitUntilCompleted];

        const int w = impl_->width;
        const int h = impl_->height;
        std::vector<uint8_t> bgra(static_cast<size_t>(w) * static_cast<size_t>(h) * 4u);
        [impl_->out_tex getBytes:bgra.data()
                     bytesPerRow:static_cast<NSUInteger>(w * 4)
                      fromRegion:MTLRegionMake2D(0, 0, static_cast<NSUInteger>(w), static_cast<NSUInteger>(h))
                     mipmapLevel:0];

        std::vector<uint8_t> rgb(static_cast<size_t>(w) * static_cast<size_t>(h) * 3u);
        const size_t total = static_cast<size_t>(w) * static_cast<size_t>(h);
        for (size_t i = 0; i < total; ++i) {
            rgb[3 * i + 0] = bgra[4 * i + 2]; // R
            rgb[3 * i + 1] = bgra[4 * i + 1]; // G
            rgb[3 * i + 2] = bgra[4 * i + 0]; // B
        }

        const std::filesystem::path p(path);
        if (p.has_parent_path()) {
            std::error_code ec;
            std::filesystem::create_directories(p.parent_path(), ec);
        }

        return stbi_write_png(path.c_str(), w, h, 3, rgb.data(), w * 3) != 0;
    }
}
