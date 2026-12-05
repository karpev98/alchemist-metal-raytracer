#ifndef GPU_TYPES_H
#define GPU_TYPES_H

#ifdef __METAL_VERSION__
#include <metal_stdlib>
using namespace metal;
#define GPU_ALIGN16
#define GPU_FLOAT4 float4
#define GPU_INT4 int4
#define GPU_UINT4 uint4
#define GPU_MAT4 float4x4
#define GPU_INT32 int
#define GPU_UINT32 uint
#else
#include "Core.h"
#include <cstdint>
#define GPU_ALIGN16 alignas(16)
#define GPU_FLOAT4 glm::vec4
#define GPU_INT4 glm::ivec4
#define GPU_UINT4 glm::uvec4
#define GPU_MAT4 glm::mat4
#define GPU_INT32 int32_t
#define GPU_UINT32 uint32_t
#endif

// Shape, light, procedural, tone-map, and ReSTIR constants shared between C++ and MSL
#ifdef __METAL_VERSION__
constant uint GPU_SHAPE_SPHERE = 0u;
constant uint GPU_SHAPE_PLANE  = 1u;
constant uint GPU_SHAPE_QUAD   = 2u;
constant uint GPU_SHAPE_BOX    = 3u;
constant uint GPU_SHAPE_MESH   = 4u;

constant uint GPU_LIGHT_POINT  = 0u;
constant uint GPU_LIGHT_QUAD   = 1u;
constant uint GPU_LIGHT_SPHERE = 2u;

constant uint GPU_PROC_NONE       = 0u;
constant uint GPU_PROC_MARBLE     = 1u;
constant uint GPU_PROC_WOOD       = 2u;
constant uint GPU_PROC_TERRAIN    = 3u;
constant uint GPU_PROC_BUMP_ONLY  = 4u;

constant int GPU_TONEMAP_NONE     = 0;
constant int GPU_TONEMAP_REINHARD = 1;
constant int GPU_TONEMAP_ACES     = 2;

constant uint GPU_RESTIR_OFF      = 0u;
constant uint GPU_RESTIR_NAIVE1   = 1u;
constant uint GPU_RESTIR_RIS      = 2u;
constant uint GPU_RESTIR_TEMPORAL = 3u;
constant uint GPU_RESTIR_FULL     = 4u;

constant uint GPU_GBUF_FLAG_HIT           = 1u << 0;
constant uint GPU_GBUF_FLAG_VALID_OPAQUE  = 1u << 1;
constant uint GPU_GBUF_FLAG_DIELECTRIC    = 1u << 2;
constant uint GPU_GBUF_FLAG_PURE_EMISSIVE = 1u << 3;
constant uint GPU_GBUF_FLAG_FRONT_FACE    = 1u << 4;
constant uint GPU_GBUF_FLAG_CUSTOM_AMB    = 1u << 5;

constant uint GPU_RT_MASK_OPAQUE_CAUSTIC   = 0x01u;
constant uint GPU_RT_MASK_TRANS_GLASS      = 0x02u;
constant uint GPU_RT_MASK_MESH_MEDIUM      = 0x04u;
constant uint GPU_RT_MASK_ANALYTIC_OPAQUE  = 0x08u;
constant uint GPU_RT_MASK_ANALYTIC_GLASS   = 0x10u;
constant uint GPU_RT_MASK_ANALYTIC_EMITTER = 0x20u;
#else
constexpr uint32_t GPU_SHAPE_SPHERE = 0u;
constexpr uint32_t GPU_SHAPE_PLANE  = 1u;
constexpr uint32_t GPU_SHAPE_QUAD   = 2u;
constexpr uint32_t GPU_SHAPE_BOX    = 3u;
constexpr uint32_t GPU_SHAPE_MESH   = 4u;

constexpr uint32_t GPU_LIGHT_POINT  = 0u;
constexpr uint32_t GPU_LIGHT_QUAD   = 1u;
constexpr uint32_t GPU_LIGHT_SPHERE = 2u;

constexpr uint32_t GPU_PROC_NONE       = 0u;
constexpr uint32_t GPU_PROC_MARBLE     = 1u;
constexpr uint32_t GPU_PROC_WOOD       = 2u;
constexpr uint32_t GPU_PROC_TERRAIN    = 3u;
constexpr uint32_t GPU_PROC_BUMP_ONLY  = 4u;

constexpr int32_t GPU_TONEMAP_NONE     = 0;
constexpr int32_t GPU_TONEMAP_REINHARD = 1;
constexpr int32_t GPU_TONEMAP_ACES     = 2;

constexpr uint32_t GPU_RESTIR_OFF      = 0u;
constexpr uint32_t GPU_RESTIR_NAIVE1   = 1u;
constexpr uint32_t GPU_RESTIR_RIS      = 2u;
constexpr uint32_t GPU_RESTIR_TEMPORAL = 3u;
constexpr uint32_t GPU_RESTIR_FULL     = 4u;

constexpr uint32_t GPU_GBUF_FLAG_HIT           = 1u << 0;
constexpr uint32_t GPU_GBUF_FLAG_VALID_OPAQUE  = 1u << 1;
constexpr uint32_t GPU_GBUF_FLAG_DIELECTRIC    = 1u << 2;
constexpr uint32_t GPU_GBUF_FLAG_PURE_EMISSIVE = 1u << 3;
constexpr uint32_t GPU_GBUF_FLAG_FRONT_FACE    = 1u << 4;
constexpr uint32_t GPU_GBUF_FLAG_CUSTOM_AMB    = 1u << 5;

constexpr uint32_t GPU_RT_MASK_OPAQUE_CAUSTIC   = 0x01u;
constexpr uint32_t GPU_RT_MASK_TRANS_GLASS      = 0x02u;
constexpr uint32_t GPU_RT_MASK_MESH_MEDIUM      = 0x04u;
constexpr uint32_t GPU_RT_MASK_ANALYTIC_OPAQUE  = 0x08u;
constexpr uint32_t GPU_RT_MASK_ANALYTIC_GLASS   = 0x10u;
constexpr uint32_t GPU_RT_MASK_ANALYTIC_EMITTER = 0x20u;
#endif

struct GPU_ALIGN16 GPUVertex {
    GPU_FLOAT4 pos_u;     // xyz = pos, w = uv.x
    GPU_FLOAT4 normal_v;  // xyz = normal, w = uv.y
    GPU_FLOAT4 tangent_h; // xyz = tangent, w = handedness
    GPU_FLOAT4 bitangent; // xyz = bitangent
};

struct GPU_ALIGN16 GPUTriShading {
    GPU_UINT4 indices_mat; // x = i0, y = i1, z = i2, w = (uint)mat_idx (0xFFFFFFFF if -1)
    GPU_FLOAT4 geo_normal; // xyz = geo_normal
};

struct GPU_ALIGN16 GPUObject {
    GPU_MAT4 transform;
    GPU_MAT4 inv_transform;
    GPU_MAT4 normal_matrix;
    GPU_MAT4 prev_world_from_curr; // M_prev * M_curr^{-1} for per-object motion vectors
    GPU_UINT4 meta;      // x = shape_type, y = has_transform, z = material_id, w = flags (bit0: use_mtl_materials)
    GPU_FLOAT4 data0;    // Sphere: center+radius; Plane: point; Quad: corner; Box: bmin
    GPU_FLOAT4 data1;    // Plane: normal; Quad: u_vec; Box: bmax
    GPU_FLOAT4 data2;    // Plane: tangent; Quad: v_vec
    GPU_FLOAT4 data3;    // Plane: bitangent; Quad: normal
    GPU_FLOAT4 data4;    // Quad: w_vec
    GPU_FLOAT4 data5;    // Quad: tangent
    GPU_FLOAT4 data6;    // Quad: bitangent
    GPU_FLOAT4 aabb_min; // world AABB min
    GPU_FLOAT4 aabb_max; // world AABB max
    GPU_UINT4 mesh_info; // x = vertex_offset, y = tri_offset, z = sub_mat_offset, w = rt_mask
};

struct GPU_ALIGN16 GPUMaterial {
    GPU_FLOAT4 ambient_shininess; // xyz = ambient, w = shininess
    GPU_FLOAT4 diffuse_refl;      // xyz = diffuse, w = reflectivity
    GPU_FLOAT4 specular_rough;    // xyz = specular, w = roughness
    GPU_FLOAT4 absorption_ior;    // xyz = absorption_sigma, w = ior
    GPU_FLOAT4 emission_nstr;     // xyz = emission, w = normal_strength
    GPU_FLOAT4 color_a_nscale;    // xyz = color_a, w = noise_scale
    GPU_FLOAT4 color_b_turb;      // xyz = color_b, w = turbulence_strength
    GPU_FLOAT4 vein_bump;         // xyz = vein_color, w = bump_strength
    GPU_FLOAT4 uv_scale_pad;      // xy = uv_scale
    GPU_INT4 tex_ids;             // x = albedo_tex_id (-1 none), y = normal_tex_id (-1 none), z = is_dielectric, w = cast_caustic
    GPU_UINT4 proc_params;        // x = procedural_type, y = perlin_table_idx, z = flags, w = 0
};

struct GPU_ALIGN16 GPULight {
    GPU_FLOAT4 pos_or_corner;     // Point: pos; Quad: corner; Sphere: center, w = radius
    GPU_FLOAT4 color_or_radiance; // xyz = color/radiance, w = falloff
    GPU_FLOAT4 u_vec;             // Quad: u_vec, w = area (or hemi_area for sphere)
    GPU_FLOAT4 v_vec;             // Quad: v_vec
    GPU_FLOAT4 normal;            // Quad: normal
    GPU_UINT4 meta;               // x = light_type, y = emitter_obj_idx (0xFFFFFFFF if none), z = two_sided, w = 0
};

struct GPU_ALIGN16 GPUAliasEntry {
    float prob;
    GPU_UINT32 alias_idx;
    float pmf;
    GPU_UINT32 pad;
};

struct GPU_ALIGN16 GPUMeshMedium {
    GPU_FLOAT4 sigma_a; // xyz = sigma_a
    GPU_UINT4 meta;     // x = mesh_obj_idx (into objects buffer), y = instance_idx
};

struct GPU_ALIGN16 GPUBlob {
    GPU_FLOAT4 center_r2;     // xyz = center, w = r2
    GPU_FLOAT4 inv_r2_weight; // x = inv_r2, y = weight
};

struct GPU_ALIGN16 GPUBlobMedium {
    GPU_FLOAT4 sigma_iso;  // xyz = sigma_a, w = iso_threshold
    GPU_FLOAT4 bmin_step;  // xyz = bounds.min_pt, w = step_size
    GPU_FLOAT4 bmax_dens;  // xyz = bounds.max_pt, w = density_modulated (1.0 or 0.0)
    GPU_UINT4 blob_range;  // x = first_blob, y = blob_count
};

struct GPU_ALIGN16 GPUPerlinTable {
    GPU_FLOAT4 grads[256]; // normalized 3D gradient vectors in xyz
    GPU_INT32 perm[512];   // 512-entry permutation table
};

struct GPU_ALIGN16 GPUReservoir {
    GPU_FLOAT4 sample_pos_wsum; // xyz = 3D emitter sample point y, w = w_sum
    GPU_FLOAT4 sample_norm_W;   // xyz = emitter normal n_y (or 0 for point light), w = final weight W
    GPU_UINT4 meta;             // x = light_idx (0xFFFFFFFF invalid), y = M, z = as_type<uint>(target_pdf), w = is_point_light
};

struct GPU_ALIGN16 GPUGBufferPixel {
    GPU_FLOAT4 pos_dist;          // xyz = hit position, w = distance (-1.0f on miss)
    GPU_FLOAT4 normal_shininess;  // xyz = shading normal, w = shininess
    GPU_FLOAT4 geo_norm_refl;     // xyz = geo normal, w = reflectivity
    GPU_FLOAT4 kd_rough;          // xyz = diffuse kd, w = roughness
    GPU_FLOAT4 ks_ior;            // xyz = specular ks, w = ior
    GPU_FLOAT4 emission_flags;    // xyz = emission or sky radiance, w = hit_mat_id
    GPU_FLOAT4 ray_dir_vol;       // xyz = primary ray direction, w = 0
    GPU_FLOAT4 vol_transmittance; // xyz = primary segment vol_transmittance, w = 0
    GPU_UINT4 meta;               // x = GPU_GBUF_FLAG_* bitmask, y = mat_id, z = object_id, w = 0
};

struct GPU_ALIGN16 GPUWavefrontRay {
    GPU_FLOAT4 origin_px; // xyz = origin, w = as_type<float>(pixel_idx)
    GPU_FLOAT4 dir_tag;   // xyz = direction, w = as_type<float>(branch_tag)
    GPU_FLOAT4 tp_pad;    // xyz = RGB throughput, w = 0.0f
};

struct GPU_ALIGN16 GPUUniforms {
    GPU_FLOAT4 camera_eye;          // xyz = eye, w = aperture_radius
    GPU_FLOAT4 camera_forward;      // xyz = forward, w = focal_distance
    GPU_FLOAT4 camera_right;        // xyz = right, w = half_width
    GPU_FLOAT4 camera_up;           // xyz = up, w = half_height
    GPU_FLOAT4 prev_camera_eye;     // xyz = prev eye, w = 0
    GPU_FLOAT4 prev_camera_forward; // xyz = prev forward, w = 0
    GPU_FLOAT4 prev_camera_right;   // xyz = prev right, w = prev_half_width
    GPU_FLOAT4 prev_camera_up;      // xyz = prev up, w = prev_half_height
    GPU_FLOAT4 ambient_env;         // xyz = ambient_light, w = env_intensity
    GPU_FLOAT4 background_env;      // xyz = background_color, w = env_rotation_rad
    GPU_FLOAT4 caustic_bounds;      // xy = floor_min_xz, zw = floor_max_xz
    GPU_FLOAT4 caustic_params;      // x = floor_y, y = env_max_radiance, z = exposure, w = gamma
    GPU_FLOAT4 jitter_scale;        // x = jx, y = jy, z = use_jitter (0/1), w = use_metalfx (0/1)
    GPU_UINT4 dims;                 // x = render_width, y = render_height, z = spp_per_frame, w = accum_frame_index
    GPU_UINT4 out_dims;             // x = out_width, y = out_height, z = prev_render_width, w = prev_render_height
    GPU_UINT4 counts;               // x = num_analytic_bounded, y = num_analytic_infinite, z = num_lights, w = max_depth
    GPU_UINT4 vol_counts;           // x = num_mesh_media, y = num_blob_media, z = num_analytic_glass, w = enable_volumes
    GPU_INT4 tex_flags;             // x = has_env_tex (0/1), y = has_caustic_tex (0/1), z = tone_map_mode, w = enable_dof
    GPU_UINT4 misc_flags;           // x = enable_photons, y = enable_accumulation, z = has_tlas_meshes (0/1), w = rng_frame_index
    GPU_UINT4 restir_params;        // x = restir_mode, y = M_init, z = M_temporal_cap, w = spatial_neighbors
    GPU_FLOAT4 restir_extra;        // x = spatial_radius, y = has_prev_frame (0/1), z = enable_restir_vis (0/1), w = has_mesh_glass (0/1)
    GPU_FLOAT4 vol_union_bmin;      // xyz = union world AABB min of all media
    GPU_FLOAT4 vol_union_bmax;      // xyz = union world AABB max of all media
    GPU_FLOAT4 mesh_glass_bmin;     // xyz = union world AABB min of GPU_RT_MASK_TRANS_GLASS meshes
    GPU_FLOAT4 mesh_glass_bmax;     // xyz = union world AABB max of GPU_RT_MASK_TRANS_GLASS meshes
    GPU_FLOAT4 gaze_fovea;          // xy = gaze_uv, z = perceptual_strength, w = motion_mode_flag
    GPU_UINT4 hw_denoise_flags;     // x = use_hw_bbox_rt, y = active_neural_rr, z = num_analytic_emitters, w = apple_gpu_family
};

struct GPU_ALIGN16 GPUHudUniforms {
    GPU_UINT4 dims_flags; // x=w, y=h, z=enabled(0/1), w=crosshair_mode(0=default,1=target,2=grabbable,3=holding)
    GPU_FLOAT4 stats0;    // x=health_01, y=wave_progress_01, z=combo_01, w=hit_marker_alpha
    GPU_FLOAT4 stats1;    // x=damage_flash_alpha, y=pickup_flash_alpha, z=blaster_ready_01, w=time_sec
    GPU_UINT4 counters;   // x=score, y=wave, z=combo_mult, w=targets_left
};

#ifndef __METAL_VERSION__
static_assert(sizeof(GPUVertex) == 64 && sizeof(GPUVertex) % 16 == 0, "GPUVertex layout mismatch");
static_assert(sizeof(GPUTriShading) == 32 && sizeof(GPUTriShading) % 16 == 0, "GPUTriShading layout mismatch");
static_assert(sizeof(GPUObject) == 432 && sizeof(GPUObject) % 16 == 0, "GPUObject layout mismatch");
static_assert(sizeof(GPUMaterial) == 176 && sizeof(GPUMaterial) % 16 == 0, "GPUMaterial layout mismatch");
static_assert(sizeof(GPULight) == 96 && sizeof(GPULight) % 16 == 0, "GPULight layout mismatch");
static_assert(sizeof(GPUAliasEntry) == 16 && sizeof(GPUAliasEntry) % 16 == 0, "GPUAliasEntry layout mismatch");
static_assert(sizeof(GPUMeshMedium) == 32 && sizeof(GPUMeshMedium) % 16 == 0, "GPUMeshMedium layout mismatch");
static_assert(sizeof(GPUBlob) == 32 && sizeof(GPUBlob) % 16 == 0, "GPUBlob layout mismatch");
static_assert(sizeof(GPUBlobMedium) == 64 && sizeof(GPUBlobMedium) % 16 == 0, "GPUBlobMedium layout mismatch");
static_assert(sizeof(GPUPerlinTable) == 6144 && sizeof(GPUPerlinTable) % 16 == 0, "GPUPerlinTable layout mismatch");
static_assert(sizeof(GPUReservoir) == 48 && sizeof(GPUReservoir) % 16 == 0, "GPUReservoir layout mismatch");
static_assert(sizeof(GPUGBufferPixel) == 144 && sizeof(GPUGBufferPixel) % 16 == 0, "GPUGBufferPixel layout mismatch");
static_assert(sizeof(GPUWavefrontRay) == 48 && sizeof(GPUWavefrontRay) % 16 == 0, "GPUWavefrontRay layout mismatch");
static_assert(sizeof(GPUUniforms) == 432 && sizeof(GPUUniforms) % 16 == 0, "GPUUniforms layout mismatch");
static_assert(sizeof(GPUHudUniforms) == 64 && sizeof(GPUHudUniforms) % 16 == 0, "GPUHudUniforms layout mismatch");
#endif

#endif // GPU_TYPES_H
