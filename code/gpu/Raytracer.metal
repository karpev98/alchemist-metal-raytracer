#include <metal_stdlib>
#include <metal_raytracing>
using namespace metal;
using namespace metal::raytracing;

#if defined(GPU_MSL_VERSION) && (GPU_MSL_VERSION >= 400) && defined(__HAVE_TENSOR__) && __has_include(<MetalPerformancePrimitives/MetalPerformancePrimitives.h>)
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;
#define GPU_USE_MPP_TENSOR 1
#else
#define GPU_USE_MPP_TENSOR 0
#endif

#include "GpuTypes.h"

constant float GPU_EPSILON = 1e-4f;
constant float GPU_PI      = 3.14159265358979323846f;
constant float GPU_INF     = 1e30f;

constexpr sampler repeat_samp(coord::normalized, address::repeat, filter::linear);
constexpr sampler env_samp(coord::normalized, s_address::repeat, t_address::clamp_to_edge, filter::linear);
constexpr sampler clamp_samp(coord::normalized, address::clamp_to_edge, filter::linear);

// ============================================================================
// Fast 32-bit PCG RNG
// ============================================================================
struct GpuRNG {
    uint state;
};

inline uint pcgHash(uint v) {
    uint state = v * 747796405u + 2891336453u;
    uint word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

inline GpuRNG makeRNG(uint pixel_idx, uint sample_idx, uint frame_idx) {
    GpuRNG rng;
    uint h = pcgHash(pixel_idx + 1u);
    h = pcgHash(h ^ (sample_idx * 1664525u + 1013904223u));
    h = pcgHash(h ^ (frame_idx * 2246822519u + 3266489917u));
    rng.state = h | 1u;
    return rng;
}

inline float rand01(thread GpuRNG& rng) {
    rng.state = rng.state * 747796405u + 2891336453u;
    uint word = ((rng.state >> ((rng.state >> 28u) + 4u)) ^ rng.state) * 277803737u;
    uint r = (word >> 22u) ^ word;
    return float(r) * (1.0f / 4294967296.0f);
}

inline float randRange(thread GpuRNG& rng, float a, float b) {
    return a + (b - a) * rand01(rng);
}

inline float2 randomInUnitDisk(thread GpuRNG& rng) {
    for (int i = 0; i < 8; ++i) {
        float x = randRange(rng, -1.0f, 1.0f);
        float y = randRange(rng, -1.0f, 1.0f);
        if (x * x + y * y <= 1.0f) {
            return float2(x, y);
        }
    }
    float r = sqrt(rand01(rng));
    float a = rand01(rng) * (2.0f * GPU_PI);
    return float2(r * cos(a), r * sin(a));
}

inline float3 randomUnitVector(thread GpuRNG& rng) {
    float z = randRange(rng, -1.0f, 1.0f);
    float a = rand01(rng) * (2.0f * GPU_PI);
    float r = sqrt(max(0.0f, 1.0f - z * z));
    return float3(r * cos(a), r * sin(a), z);
}

inline void buildONB(float3 unit_n, thread float3& u, thread float3& v, thread float3& w) {
    w = normalize(unit_n);
    if (w.z < -0.9999999f) {
        u = float3(0.0f, -1.0f, 0.0f);
        v = float3(-1.0f, 0.0f, 0.0f);
    } else {
        float a = 1.0f / (1.0f + w.z);
        float b = -w.x * w.y * a;
        u = float3(1.0f - w.x * w.x * a, b, -w.x);
        v = float3(b, 1.0f - w.y * w.y * a, -w.y);
    }
}

inline float3 randomInCone(float3 unit_dir, float cone_width, thread GpuRNG& rng) {
    float3 w = normalize(unit_dir);
    if (cone_width <= 0.0f) return w;
    float3 u, v, ww;
    buildONB(w, u, v, ww);
    float2 disk = randomInUnitDisk(rng) * cone_width;
    return normalize(disk.x * u + disk.y * v + ww);
}

inline float3 safeNormalize(float3 v, float3 fallback) {
    float l2 = dot(v, v);
    return (l2 > 1e-12f) ? (v * rsqrt(l2)) : fallback;
}

inline float safePow(float x, float y) {
    return (x > 0.0f) ? pow(x, y) : 0.0f;
}

inline float3 safePow3(float3 x, float3 y) {
    return select(float3(0.0f), pow(max(x, float3(1e-20f)), y), x > float3(0.0f));
}

inline float luminance3(float3 c) {
    return dot(c, float3(0.2126f, 0.7152f, 0.0722f));
}

// ============================================================================
// Ray & AABB Helpers
// ============================================================================
struct GpuRay {
    float3 origin;
    float3 direction;
    float3 inv_direction;
};

inline GpuRay makeRay(float3 o, float3 d) {
    GpuRay r;
    r.origin = o;
    r.direction = d;
    r.inv_direction = float3(
        abs(d.x) > 1e-12f ? (1.0f / d.x) : (d.x < 0.0f ? -GPU_INF : GPU_INF),
        abs(d.y) > 1e-12f ? (1.0f / d.y) : (d.y < 0.0f ? -GPU_INF : GPU_INF),
        abs(d.z) > 1e-12f ? (1.0f / d.z) : (d.z < 0.0f ? -GPU_INF : GPU_INF)
    );
    return r;
}

inline bool aabbIntersectSimple(float3 bmin, float3 bmax, thread const GpuRay& ray, float t_min, float t_max) {
    if (bmin.x > bmax.x || bmin.y > bmax.y || bmin.z > bmax.z) return false;
    float tx1 = (bmin.x - ray.origin.x) * ray.inv_direction.x;
    float tx2 = (bmax.x - ray.origin.x) * ray.inv_direction.x;
    float tmin = max(t_min, min(tx1, tx2));
    float tmax = min(t_max, max(tx1, tx2));

    float ty1 = (bmin.y - ray.origin.y) * ray.inv_direction.y;
    float ty2 = (bmax.y - ray.origin.y) * ray.inv_direction.y;
    tmin = max(tmin, min(ty1, ty2));
    tmax = min(tmax, max(ty1, ty2));

    float tz1 = (bmin.z - ray.origin.z) * ray.inv_direction.z;
    float tz2 = (bmax.z - ray.origin.z) * ray.inv_direction.z;
    tmin = max(tmin, min(tz1, tz2));
    tmax = min(tmax, max(tz1, tz2));
    return tmin <= tmax;
}

struct LocalRayInfo {
    GpuRay ray;
    float scale_len;
    float t_min;
    float t_max;
};

inline LocalRayInfo toLocalRay(device const GPUObject& obj, thread const GpuRay& r, float t_min, float t_max) {
    LocalRayInfo info;
    if (obj.meta.y == 0u) {
        info.ray = r;
        info.scale_len = 1.0f;
        info.t_min = t_min;
        info.t_max = t_max;
        return info;
    }
    float3 o_local = (obj.inv_transform * float4(r.origin, 1.0f)).xyz;
    float3 d_local_raw = (obj.inv_transform * float4(r.direction, 0.0f)).xyz;
    float scale_len = max(length(d_local_raw), 1e-12f);
    float3 d_local = d_local_raw / scale_len;
    info.ray = makeRay(o_local, d_local);
    info.scale_len = scale_len;
    info.t_min = t_min * scale_len;
    info.t_max = (t_max >= GPU_INF * 0.5f) ? GPU_INF : (t_max * scale_len);
    return info;
}

// ============================================================================
// Hit Record & Hardware Texture Sampling
// ============================================================================
struct GpuHit {
    bool hit;
    bool front_face;
    float distance;
    float3 intersection;
    float3 local_point;
    float3 geo_normal;
    float3 shading_normal;
    float2 uv;
    uint material_id;
    uint object_id;
};

inline float3 sampleImageTextureHW(int tex_id,
                                   float2 uv,
                                   texture2d_array<float, access::sample> scene_tex_array) {
    if (tex_id < 0) return float3(1.0f);
    return scene_tex_array.sample(repeat_samp, float2(uv.x, 1.0f - uv.y), uint(tex_id)).xyz;
}

inline float3 sampleEnvironmentMapHW(float3 ray_dir,
                                     constant GPUUniforms& uniforms,
                                     texture2d<float, access::sample> env_tex) {
    if (uniforms.tex_flags.x == 0) return uniforms.background_env.xyz;
    float len = length(ray_dir);
    if (len <= 1e-8f) return float3(0.0f);
    float3 d = ray_dir / len;

    float theta = acos(clamp(d.y, -1.0f, 1.0f));
    float phi = atan2(d.z, d.x) + uniforms.background_env.w;
    float u = (phi / (2.0f * GPU_PI)) + 0.5f;
    float v = theta / GPU_PI;

    float3 rad = env_tex.sample(env_samp, float2(u, v)).xyz * uniforms.ambient_env.w;
    return clamp(rad, float3(0.0f), float3(uniforms.caustic_params.y));
}

inline float3 estimateCausticIrradianceHW(float3 hit_pos,
                                          float3 geo_normal,
                                          constant GPUUniforms& uniforms,
                                          texture2d<float, access::sample> caustic_tex) {
    if (uniforms.misc_flags.x == 0u || uniforms.tex_flags.y == 0) return float3(0.0f);
    if (abs(hit_pos.y - uniforms.caustic_params.x) > 0.03f || geo_normal.y < 0.5f) {
        return float3(0.0f);
    }

    float2 min_xz = uniforms.caustic_bounds.xy;
    float2 max_xz = uniforms.caustic_bounds.zw;
    if (hit_pos.x < min_xz.x || hit_pos.x > max_xz.x ||
        hit_pos.z < min_xz.y || hit_pos.z > max_xz.y) {
        return float3(0.0f);
    }

    float span_x = max(max_xz.x - min_xz.x, 1e-5f);
    float span_z = max(max_xz.y - min_xz.y, 1e-5f);
    float u = clamp((hit_pos.x - min_xz.x) / span_x, 0.0f, 1.0f);
    float v = clamp((hit_pos.z - min_xz.y) / span_z, 0.0f, 1.0f);
    return caustic_tex.sample(clamp_samp, float2(u, v)).xyz;
}

// ============================================================================
// 3D Perlin Noise & Procedural Materials
// ============================================================================
inline float perlinFade(float t) {
    return t * t * t * (t * (t * 6.0f - 15.0f) + 10.0f);
}

inline float perlinGradDot(device const GPUPerlinTable& tbl, int hash_idx, float dx, float dy, float dz) {
    int gi = tbl.perm[hash_idx] & 255;
    float3 g = tbl.grads[gi].xyz;
    return g.x * dx + g.y * dy + g.z * dz;
}

inline float perlinNoise3D(device const GPUPerlinTable& tbl, float3 p) {
    float fx = floor(p.x);
    float fy = floor(p.y);
    float fz = floor(p.z);

    int X = int(fx) & 255;
    int Y = int(fy) & 255;
    int Z = int(fz) & 255;

    float x = p.x - fx;
    float y = p.y - fy;
    float z = p.z - fz;

    float u = perlinFade(x);
    float v = perlinFade(y);
    float w = perlinFade(z);

    int A  = tbl.perm[X] + Y;
    int AA = tbl.perm[A] + Z;
    int AB = tbl.perm[A + 1] + Z;
    int B  = tbl.perm[X + 1] + Y;
    int BA = tbl.perm[B] + Z;
    int BB = tbl.perm[B + 1] + Z;

    float n000 = perlinGradDot(tbl, AA,     x,        y,        z);
    float n100 = perlinGradDot(tbl, BA,     x - 1.0f, y,        z);
    float n010 = perlinGradDot(tbl, AB,     x,        y - 1.0f, z);
    float n110 = perlinGradDot(tbl, BB,     x - 1.0f, y - 1.0f, z);
    float n001 = perlinGradDot(tbl, AA + 1, x,        y,        z - 1.0f);
    float n101 = perlinGradDot(tbl, BA + 1, x - 1.0f, y,        z - 1.0f);
    float n011 = perlinGradDot(tbl, AB + 1, x,        y - 1.0f, z - 1.0f);
    float n111 = perlinGradDot(tbl, BB + 1, x - 1.0f, y - 1.0f, z - 1.0f);

    float nx00 = mix(n000, n100, u);
    float nx10 = mix(n010, n110, u);
    float nx01 = mix(n001, n101, u);
    float nx11 = mix(n011, n111, u);

    float nxy0 = mix(nx00, nx10, v);
    float nxy1 = mix(nx01, nx11, v);

    return mix(nxy0, nxy1, w);
}

inline float perlinFbm(device const GPUPerlinTable& tbl, float3 p, int octaves) {
    float sum = 0.0f;
    float amp = 0.5f;
    float freq = 1.0f;
    for (int i = 0; i < octaves; ++i) {
        sum += amp * perlinNoise3D(tbl, p * freq);
        freq *= 2.0f;
        amp *= 0.5f;
    }
    return sum;
}

inline float perlinTurbulence(device const GPUPerlinTable& tbl, float3 p, int octaves) {
    float sum = 0.0f;
    float amp = 0.5f;
    float freq = 1.0f;
    for (int i = 0; i < octaves; ++i) {
        sum += abs(perlinNoise3D(tbl, p * freq)) * amp;
        freq *= 2.0f;
        amp *= 0.5f;
    }
    return sum;
}

inline float evalProceduralHeight(device const GPUPerlinTable& tbl,
                                  uint proc_type,
                                  float noise_scale,
                                  float turb_str,
                                  float3 local_pt) {
    float3 q = local_pt * noise_scale;
    if (proc_type == GPU_PROC_MARBLE) {
        float turb = perlinTurbulence(tbl, q, 5);
        float v = 0.5f + 0.5f * sin(q.x * 3.5f + q.y * 1.2f + turb_str * turb);
        float vein_groove = safePow(clamp(1.0f - v, 0.0f, 1.0f), 3.0f);
        return -0.55f * vein_groove + 0.25f * perlinFbm(tbl, q * 2.5f, 3);
    } else if (proc_type == GPU_PROC_WOOD) {
        float turb = perlinFbm(tbl, float3(q.x, q.y * 0.25f, q.z), 4);
        float r = sqrt(q.x * q.x + q.z * q.z) * 5.0f + 0.35f * turb_str * turb;
        float ring_f = r - floor(r);
        float ring_band = 0.5f - 0.5f * cos(ring_f * 2.0f * GPU_PI);
        float ring_groove = safePow(ring_band, 2.2f);
        float fiber = perlinFbm(tbl, float3(q.x * 12.0f, q.y * 0.8f, q.z * 12.0f), 3);
        return -0.60f * ring_groove + 0.40f * fiber;
    } else if (proc_type == GPU_PROC_TERRAIN) {
        float turb = perlinTurbulence(tbl, q * 1.4f, 5);
        float strata = 0.5f + 0.5f * sin(q.y * 7.0f + 2.2f * perlinFbm(tbl, q * 0.9f, 4) + 1.5f * turb);
        return 0.55f * safePow(strata, 1.6f) + 0.50f * perlinTurbulence(tbl, q * 1.8f, 5);
    } else if (proc_type == GPU_PROC_BUMP_ONLY) {
        return perlinFbm(tbl, q, 5);
    }
    return 0.0f;
}

inline void evaluateProceduralMaterial(device const GPUMaterial& mat,
                                       device const GPUPerlinTable* perlin_tables,
                                       float3 local_point,
                                       float3 world_geo_n,
                                       float4x4 normal_matrix,
                                       thread float3& inout_diffuse,
                                       thread float3& inout_specular,
                                       thread float& inout_shininess,
                                       thread float3& inout_shading_n) {
    uint proc_type = mat.proc_params.x;
    if (proc_type == GPU_PROC_NONE) return;

    device const GPUPerlinTable& tbl = perlin_tables[mat.proc_params.y];
    float noise_scale = mat.color_a_nscale.w;
    float turb_str = mat.color_b_turb.w;
    float bump_str = mat.vein_bump.w;
    float3 color_a = mat.color_a_nscale.xyz;
    float3 color_b = mat.color_b_turb.xyz;
    float3 vein_color = mat.vein_bump.xyz;

    float3 p = local_point * noise_scale;

    if (proc_type == GPU_PROC_MARBLE) {
        float turb = perlinTurbulence(tbl, p, 6);
        float v = 0.5f + 0.5f * sin(p.x * 3.5f + p.y * 1.2f + turb_str * turb);
        float vein_mask = safePow(clamp(1.0f - v, 0.0f, 1.0f), 4.0f);
        float matrix_mix = safePow(clamp(v, 0.0f, 1.0f), 0.75f);
        float cloud = 0.5f + 0.5f * perlinFbm(tbl, p * 0.8f + float3(3.1f, 7.4f, 1.9f), 4);
        float base_t = clamp(0.65f * matrix_mix + 0.35f * cloud, 0.0f, 1.0f);
        float3 base_col = mix(color_b, color_a, base_t);
        inout_diffuse = mix(base_col, vein_color, vein_mask * 0.92f);

        float polish = 1.0f - vein_mask;
        inout_specular = inout_specular * (0.35f + 0.75f * polish);
        inout_shininess = max(inout_shininess, 16.0f) * (0.4f + 0.85f * polish);
    } else if (proc_type == GPU_PROC_WOOD) {
        float turb = perlinFbm(tbl, float3(p.x, p.y * 0.25f, p.z), 4);
        float r = sqrt(p.x * p.x + p.z * p.z) * 5.0f + 0.35f * turb_str * turb;
        float ring_f = r - floor(r);
        float ring_band = 0.5f - 0.5f * cos(ring_f * 2.0f * GPU_PI);
        float ring_sharp = safePow(ring_band, 2.2f);
        float fiber = 0.5f + 0.5f * perlinFbm(tbl, float3(p.x * 12.0f, p.y * 0.8f, p.z * 12.0f), 4);

        float grain_mix = clamp(0.75f * ring_sharp + 0.25f * (1.0f - fiber), 0.0f, 1.0f);
        float3 wood_col = mix(color_a, color_b, grain_mix);
        float dark_ring = safePow(ring_sharp, 3.0f) * 0.45f;
        inout_diffuse = mix(wood_col, vein_color, dark_ring);

        float grain_gloss = clamp(1.0f - 0.55f * ring_sharp - 0.25f * (1.0f - fiber), 0.25f, 1.0f);
        inout_specular = inout_specular * (0.5f + 0.6f * grain_gloss);
        inout_shininess = max(inout_shininess, 8.0f) * (0.6f + 0.6f * grain_gloss);
    } else if (proc_type == GPU_PROC_TERRAIN) {
        float turb = perlinTurbulence(tbl, p * 1.4f, 6);
        float strata = 0.5f + 0.5f * sin(p.y * 7.0f + 2.2f * perlinFbm(tbl, p * 0.9f, 4) + 1.5f * turb);
        float detail = 0.5f + 0.5f * perlinFbm(tbl, p * 3.5f, 5);
        float strata_sharp = safePow(strata, 1.6f);

        float3 rock_col = mix(color_b, color_a, clamp(0.6f * strata_sharp + 0.4f * detail, 0.0f, 1.0f));
        float crevice = safePow(clamp(1.0f - strata, 0.0f, 1.0f), 2.5f) * 0.55f
                      + safePow(clamp(1.0f - turb, 0.0f, 1.0f), 2.0f) * 0.25f;
        inout_diffuse = mix(rock_col, vein_color, clamp(crevice, 0.0f, 0.85f));

        float fleck = clamp((detail - 0.55f) * 2.5f, 0.0f, 1.0f);
        inout_specular = inout_specular * (0.4f + 0.8f * fleck);
        inout_shininess = max(inout_shininess, 6.0f) * (0.6f + 0.8f * fleck);
    }

    if (bump_str > 0.0f) {
        const float eps = 1e-3f;
        const float inv2Eps = 1.0f / (2.0f * eps);
        float hx_p = evalProceduralHeight(tbl, proc_type, noise_scale, turb_str, local_point + float3(eps, 0.0f, 0.0f));
        float hx_m = evalProceduralHeight(tbl, proc_type, noise_scale, turb_str, local_point - float3(eps, 0.0f, 0.0f));
        float hy_p = evalProceduralHeight(tbl, proc_type, noise_scale, turb_str, local_point + float3(0.0f, eps, 0.0f));
        float hy_m = evalProceduralHeight(tbl, proc_type, noise_scale, turb_str, local_point - float3(0.0f, eps, 0.0f));
        float hz_p = evalProceduralHeight(tbl, proc_type, noise_scale, turb_str, local_point + float3(0.0f, 0.0f, eps));
        float hz_m = evalProceduralHeight(tbl, proc_type, noise_scale, turb_str, local_point - float3(0.0f, 0.0f, eps));

        float3 grad_local = float3(
            (hx_p - hx_m) * inv2Eps,
            (hy_p - hy_m) * inv2Eps,
            (hz_p - hz_m) * inv2Eps
        );
        float3 grad_world = (normal_matrix * float4(grad_local, 0.0f)).xyz;
        float3 n = normalize(inout_shading_n);
        float3 tangent_grad = grad_world - n * dot(grad_world, n);
        float3 perturbed = safeNormalize(n - bump_str * tangent_grad, n);

        float ndotg = dot(perturbed, world_geo_n);
        if (ndotg <= 0.05f) {
            float3 tang = perturbed - world_geo_n * ndotg;
            float tlen = length(tang);
            if (tlen > 1e-6f) {
                const float target_cos = 0.06f;
                const float target_sin = sqrt(1.0f - target_cos * target_cos);
                perturbed = normalize(world_geo_n * target_cos + (tang / tlen) * target_sin);
            } else {
                perturbed = normalize(world_geo_n);
            }
        }
        inout_shading_n = perturbed;
    }
}

// ============================================================================
// Hit Finalization & Analytic Primitives + Hardware RT Mesh Traversal
// ============================================================================
inline void finalizeGpuHit(thread GpuHit& hit,
                           device const GPUObject& obj,
                           uint obj_id,
                           uint mat_id,
                           thread const GpuRay& world_ray,
                           float dist_world,
                           float3 p_local,
                           float3 geo_n_local,
                           float3 shade_n_local,
                           float3 T_local,
                           float3 B_local,
                           float2 uv,
                           device const GPUMaterial* materials,
                           texture2d_array<float, access::sample> scene_tex_array) {
    hit.hit = true;
    hit.distance = dist_world;
    hit.intersection = world_ray.origin + dist_world * world_ray.direction;
    hit.local_point = p_local;
    hit.uv = uv;
    hit.material_id = mat_id;
    hit.object_id = obj_id;

    bool has_xform = (obj.meta.y != 0u);
    float3 N_geo_w = has_xform
        ? safeNormalize((obj.normal_matrix * float4(geo_n_local, 0.0f)).xyz, float3(0.0f, 1.0f, 0.0f))
        : safeNormalize(geo_n_local, float3(0.0f, 1.0f, 0.0f));
    float3 N_w = has_xform
        ? safeNormalize((obj.normal_matrix * float4(shade_n_local, 0.0f)).xyz, N_geo_w)
        : safeNormalize(shade_n_local, N_geo_w);
    float3 T_w_raw = has_xform ? (obj.transform * float4(T_local, 0.0f)).xyz : T_local;
    float3 B_w_raw = has_xform ? (obj.transform * float4(B_local, 0.0f)).xyz : B_local;

    float3 T_w = T_w_raw - N_w * dot(N_w, T_w_raw);
    if (dot(T_w, T_w) < 1e-10f) {
        float3 u_onb, v_onb, w_onb;
        buildONB(N_w, u_onb, v_onb, w_onb);
        T_w = u_onb;
    } else {
        T_w = normalize(T_w);
    }
    float w_sign = (dot(cross(N_w, T_w), B_w_raw) < 0.0f) ? -1.0f : 1.0f;
    float3 B_w = w_sign * cross(N_w, T_w);

    float3 mapped_N_w = N_w;
    device const GPUMaterial& mat = materials[mat_id];
    int normal_tex_id = mat.tex_ids.y;
    if (normal_tex_id >= 0) {
        float3 c = sampleImageTextureHW(normal_tex_id, uv * mat.uv_scale_pad.xy, scene_tex_array);
        float3 n_ts = 2.0f * c - 1.0f;
        n_ts.x *= mat.emission_nstr.w;
        n_ts.y *= mat.emission_nstr.w;
        float len2 = dot(n_ts, n_ts);
        if (len2 >= 1e-12f) {
            n_ts *= rsqrt(len2);
            float3 wn = T_w * n_ts.x + B_w * n_ts.y + N_w * n_ts.z;
            mapped_N_w = safeNormalize(wn, N_w);
        }
    }

    float3 gn = safeNormalize(N_geo_w, float3(0.0f, 1.0f, 0.0f));
    float3 sn = safeNormalize(mapped_N_w, gn);
    hit.front_face = dot(world_ray.direction, gn) < 0.0f;
    hit.geo_normal = hit.front_face ? gn : -gn;
    hit.shading_normal = hit.front_face ? sn : -sn;
    if (dot(hit.geo_normal, hit.shading_normal) < 0.0f) {
        hit.shading_normal = -hit.shading_normal;
    }
}

inline bool intersectAnalyticRaw(device const GPUObject& obj,
                                 thread const GpuRay& ray,
                                 float t_min,
                                 float t_max,
                                 thread float& out_t_world,
                                 thread float3& out_p_local,
                                 thread float3& out_N_local,
                                 thread float3& out_T_local,
                                 thread float3& out_B_local,
                                 thread float2& out_uv) {
    uint shape = obj.meta.x;
    if (shape != GPU_SHAPE_PLANE && !aabbIntersectSimple(obj.aabb_min.xyz, obj.aabb_max.xyz, ray, t_min, t_max)) {
        return false;
    }

    LocalRayInfo info = toLocalRay(obj, ray, t_min, t_max);

    if (shape == GPU_SHAPE_SPHERE) {
        float3 center = obj.data0.xyz;
        float radius = obj.data0.w;
        float3 oc = info.ray.origin - center;
        float a = dot(info.ray.direction, info.ray.direction);
        float half_b = dot(oc, info.ray.direction);
        float c = dot(oc, oc) - radius * radius;
        float disc = half_b * half_b - a * c;
        if (disc < 0.0f) return false;

        float sqrt_d = sqrt(disc);
        float inv_a = 1.0f / a;
        float t0 = (-half_b - sqrt_d) * inv_a;
        float t1 = (-half_b + sqrt_d) * inv_a;

        float t_local = -1.0f;
        if (t0 >= info.t_min && t0 <= info.t_max) {
            t_local = t0;
        } else if (t1 >= info.t_min && t1 <= info.t_max) {
            t_local = t1;
        } else {
            return false;
        }

        float3 p_local = info.ray.origin + t_local * info.ray.direction;
        float3 n_local = safeNormalize(p_local - center, float3(0.0f, 1.0f, 0.0f));
        float theta = acos(clamp(n_local.y, -1.0f, 1.0f));
        float phi = atan2(-n_local.z, n_local.x);
        float2 uv = float2((phi + GPU_PI) / (2.0f * GPU_PI), 1.0f - theta / GPU_PI);

        float3 T_local = float3(n_local.z, 0.0f, -n_local.x);
        if (dot(T_local, T_local) < 1e-10f) {
            T_local = float3(1.0f, 0.0f, 0.0f);
        } else {
            T_local = normalize(T_local);
        }
        float3 B_local = cross(n_local, T_local);

        out_t_world = t_local / info.scale_len;
        out_p_local = p_local;
        out_N_local = n_local;
        out_T_local = T_local;
        out_B_local = B_local;
        out_uv = uv;
        return true;
    } else if (shape == GPU_SHAPE_PLANE) {
        float3 pt = obj.data0.xyz;
        float3 normal = obj.data1.xyz;
        float3 tangent = obj.data2.xyz;
        float3 bitangent = obj.data3.xyz;

        float denom = dot(info.ray.direction, normal);
        if (abs(denom) < 1e-7f) return false;
        float t_local = dot(pt - info.ray.origin, normal) / denom;
        if (t_local < info.t_min || t_local > info.t_max) return false;

        float3 p_local = info.ray.origin + t_local * info.ray.direction;
        float3 rel = p_local - pt;

        out_t_world = t_local / info.scale_len;
        out_p_local = p_local;
        out_N_local = normal;
        out_T_local = tangent;
        out_B_local = bitangent;
        out_uv = float2(dot(rel, tangent), dot(rel, bitangent));
        return true;
    } else if (shape == GPU_SHAPE_QUAD) {
        float3 corner = obj.data0.xyz;
        float3 u_vec = obj.data1.xyz;
        float3 v_vec = obj.data2.xyz;
        float3 normal = obj.data3.xyz;
        float3 w_vec = obj.data4.xyz;
        float3 tangent = obj.data5.xyz;
        float3 bitangent = obj.data6.xyz;

        float denom = dot(info.ray.direction, normal);
        if (abs(denom) < 1e-7f) return false;
        float t_local = dot(corner - info.ray.origin, normal) / denom;
        if (t_local < info.t_min || t_local > info.t_max) return false;

        float3 p_local = info.ray.origin + t_local * info.ray.direction;
        float3 planar = p_local - corner;
        float alpha = dot(w_vec, cross(planar, v_vec));
        float beta = dot(w_vec, cross(u_vec, planar));
        if (alpha < 0.0f || alpha > 1.0f || beta < 0.0f || beta > 1.0f) return false;

        out_t_world = t_local / info.scale_len;
        out_p_local = p_local;
        out_N_local = normal;
        out_T_local = tangent;
        out_B_local = bitangent;
        out_uv = float2(alpha, beta);
        return true;
    } else if (shape == GPU_SHAPE_BOX) {
        float3 bmin = obj.data0.xyz;
        float3 bmax = obj.data1.xyz;

        float t_enter = -GPU_INF;
        float t_exit = GPU_INF;
        int enter_axis = 0;
        int enter_side = -1;
        int exit_axis = 0;
        int exit_side = 1;

        for (int axis = 0; axis < 3; ++axis) {
            float inv_d = info.ray.inv_direction[axis];
            float t0 = (bmin[axis] - info.ray.origin[axis]) * inv_d;
            float t1 = (bmax[axis] - info.ray.origin[axis]) * inv_d;
            int s0 = -1;
            int s1 = 1;
            if (t0 > t1) {
                float tmp = t0; t0 = t1; t1 = tmp;
                int stmp = s0; s0 = s1; s1 = stmp;
            }
            if (t0 > t_enter) { t_enter = t0; enter_axis = axis; enter_side = s0; }
            if (t1 < t_exit)  { t_exit = t1;  exit_axis = axis;  exit_side = s1; }
            if (t_enter > t_exit) return false;
        }

        float t_local = -1.0f;
        int face_axis = 0;
        int face_side = 1;
        if (t_enter >= info.t_min && t_enter <= info.t_max) {
            t_local = t_enter; face_axis = enter_axis; face_side = enter_side;
        } else if (t_exit >= info.t_min && t_exit <= info.t_max) {
            t_local = t_exit; face_axis = exit_axis; face_side = exit_side;
        } else {
            return false;
        }

        float3 p_local = info.ray.origin + t_local * info.ray.direction;
        float3 ext = max(bmax - bmin, float3(1e-6f));
        float3 rel = clamp((p_local - bmin) / ext, float3(0.0f), float3(1.0f));

        float3 N_local = float3(0.0f);
        float3 T_local = float3(1.0f, 0.0f, 0.0f);
        float3 B_local = float3(0.0f, 1.0f, 0.0f);
        float2 uv = float2(0.0f);

        if (face_axis == 0) {
            N_local = float3(float(face_side), 0.0f, 0.0f);
            T_local = float3(0.0f, 0.0f, float(-face_side));
            B_local = float3(0.0f, 1.0f, 0.0f);
            uv = (face_side > 0) ? float2(1.0f - rel.z, rel.y) : float2(rel.z, rel.y);
        } else if (face_axis == 1) {
            N_local = float3(0.0f, float(face_side), 0.0f);
            T_local = float3(1.0f, 0.0f, 0.0f);
            B_local = float3(0.0f, 0.0f, float(-face_side));
            uv = (face_side > 0) ? float2(rel.x, 1.0f - rel.z) : float2(rel.x, rel.z);
        } else {
            N_local = float3(0.0f, 0.0f, float(face_side));
            T_local = float3(float(face_side), 0.0f, 0.0f);
            B_local = float3(0.0f, 1.0f, 0.0f);
            uv = (face_side > 0) ? float2(rel.x, rel.y) : float2(1.0f - rel.x, rel.y);
        }

        out_t_world = t_local / info.scale_len;
        out_p_local = p_local;
        out_N_local = N_local;
        out_T_local = T_local;
        out_B_local = B_local;
        out_uv = uv;
        return true;
    }

    return false;
}

inline bool intersectAnalyticAny(device const GPUObject& obj,
                                 thread const GpuRay& ray,
                                 float t_min,
                                 float t_max) {
    uint shape = obj.meta.x;
    if (shape != GPU_SHAPE_PLANE && !aabbIntersectSimple(obj.aabb_min.xyz, obj.aabb_max.xyz, ray, t_min, t_max)) {
        return false;
    }

    LocalRayInfo info = toLocalRay(obj, ray, t_min, t_max);

    if (shape == GPU_SHAPE_SPHERE) {
        float3 center = obj.data0.xyz;
        float radius = obj.data0.w;
        float3 oc = info.ray.origin - center;
        float a = dot(info.ray.direction, info.ray.direction);
        float half_b = dot(oc, info.ray.direction);
        float c = dot(oc, oc) - radius * radius;
        float disc = half_b * half_b - a * c;
        if (disc < 0.0f) return false;
        float sqrt_d = sqrt(disc);
        float inv_a = 1.0f / a;
        float t0 = (-half_b - sqrt_d) * inv_a;
        if (t0 >= info.t_min && t0 <= info.t_max) return true;
        float t1 = (-half_b + sqrt_d) * inv_a;
        return (t1 >= info.t_min && t1 <= info.t_max);
    } else if (shape == GPU_SHAPE_PLANE) {
        float3 pt = obj.data0.xyz;
        float3 normal = obj.data1.xyz;
        float denom = dot(info.ray.direction, normal);
        if (abs(denom) < 1e-7f) return false;
        float t_local = dot(pt - info.ray.origin, normal) / denom;
        return (t_local >= info.t_min && t_local <= info.t_max);
    } else if (shape == GPU_SHAPE_QUAD) {
        float3 corner = obj.data0.xyz;
        float3 u_vec = obj.data1.xyz;
        float3 v_vec = obj.data2.xyz;
        float3 normal = obj.data3.xyz;
        float3 w_vec = obj.data4.xyz;
        float denom = dot(info.ray.direction, normal);
        if (abs(denom) < 1e-7f) return false;
        float t_local = dot(corner - info.ray.origin, normal) / denom;
        if (t_local < info.t_min || t_local > info.t_max) return false;
        float3 planar = (info.ray.origin + t_local * info.ray.direction) - corner;
        float alpha = dot(w_vec, cross(planar, v_vec));
        float beta = dot(w_vec, cross(u_vec, planar));
        return (alpha >= 0.0f && alpha <= 1.0f && beta >= 0.0f && beta <= 1.0f);
    } else if (shape == GPU_SHAPE_BOX) {
        float3 bmin = obj.data0.xyz;
        float3 bmax = obj.data1.xyz;
        float te = info.t_min;
        float tx = info.t_max;
        for (int axis = 0; axis < 3; ++axis) {
            float inv_d = info.ray.inv_direction[axis];
            float t0 = (bmin[axis] - info.ray.origin[axis]) * inv_d;
            float t1 = (bmax[axis] - info.ray.origin[axis]) * inv_d;
            if (t0 > t1) { float tmp = t0; t0 = t1; t1 = tmp; }
            te = max(te, t0);
            tx = min(tx, t1);
            if (te > tx) return false;
        }
        return true;
    }
    return false;
}

inline int collectAnalyticIntervals(device const GPUObject& obj,
                                    thread const GpuRay& ray,
                                    float t_max,
                                    thread float* out_t,
                                    int max_hits) {
    uint shape = obj.meta.x;
    int count = 0;
    LocalRayInfo info = toLocalRay(obj, ray, 0.0f, t_max);

    if (shape == GPU_SHAPE_SPHERE) {
        float3 center = obj.data0.xyz;
        float radius = obj.data0.w;
        float3 oc = info.ray.origin - center;
        float a = dot(info.ray.direction, info.ray.direction);
        float half_b = dot(oc, info.ray.direction);
        float c = dot(oc, oc) - radius * radius;
        float disc = half_b * half_b - a * c;
        if (disc < 0.0f) return 0;
        float sqrt_d = sqrt(disc);
        float inv_a = 1.0f / a;
        float t0 = (-half_b - sqrt_d) * inv_a;
        float t1 = (-half_b + sqrt_d) * inv_a;
        if (t0 >= 0.0f && t0 <= info.t_max && count < max_hits) out_t[count++] = t0 / info.scale_len;
        if (t1 >= 0.0f && t1 <= info.t_max && t1 > t0 + 1e-6f && count < max_hits) out_t[count++] = t1 / info.scale_len;
        return count;
    } else if (shape == GPU_SHAPE_BOX) {
        float3 bmin = obj.data0.xyz;
        float3 bmax = obj.data1.xyz;
        float te = -GPU_INF;
        float tx = GPU_INF;
        for (int axis = 0; axis < 3; ++axis) {
            float inv_d = info.ray.inv_direction[axis];
            float t0 = (bmin[axis] - info.ray.origin[axis]) * inv_d;
            float t1 = (bmax[axis] - info.ray.origin[axis]) * inv_d;
            if (t0 > t1) { float tmp = t0; t0 = t1; t1 = tmp; }
            te = max(te, t0);
            tx = min(tx, t1);
            if (te > tx) return 0;
        }
        if (te >= 0.0f && te <= info.t_max && count < max_hits) out_t[count++] = te / info.scale_len;
        if (tx >= 0.0f && tx <= info.t_max && tx > te + 1e-6f && count < max_hits) out_t[count++] = tx / info.scale_len;
        return count;
    }
    return 0;
}

inline float computeDistanceInsideIntervals(thread float* t_hits, int raw_count, float t_min_filter, float limit) {
    if (raw_count <= 0) return 0.0f;
    for (int i = 1; i < raw_count; ++i) {
        float key = t_hits[i];
        int j = i - 1;
        while (j >= 0 && t_hits[j] > key) {
            t_hits[j + 1] = t_hits[j];
            --j;
        }
        t_hits[j + 1] = key;
    }
    int clean_count = 0;
    for (int i = 0; i < raw_count; ++i) {
        float t = t_hits[i];
        if (t <= t_min_filter) continue;
        if (clean_count == 0 || abs(t - t_hits[clean_count - 1]) >= 1e-4f) {
            t_hits[clean_count++] = t;
        }
    }
    if (clean_count == 0) return 0.0f;

    float d_inside = 0.0f;
    int k = 0;
    if ((clean_count & 1) == 1) {
        float t_exit = min(t_hits[0], limit);
        if (t_exit > t_min_filter) d_inside += t_exit;
        k = 1;
    }
    for (; k + 1 < clean_count; k += 2) {
        float t0 = max(t_min_filter, t_hits[k]);
        float t1 = min(limit, t_hits[k + 1]);
        if (t1 > t0) d_inside += (t1 - t0);
    }
    return d_inside;
}

// ============================================================================
// Canonical Bounding-Box BLAS Intersectors (Sphere, Box, Quad)
// ============================================================================
struct BBoxIsectResult {
    bool accept [[accept_intersection]];
    float distance [[distance]];
};

[[intersection(bounding_box, triangle_data, instancing)]]
BBoxIsectResult unitSphereIsect(float3 origin [[origin]],
                                float3 direction [[direction]],
                                float min_t [[min_distance]],
                                float max_t [[max_distance]]) {
    BBoxIsectResult r;
    r.accept = false;
    r.distance = max_t;
    float a = dot(direction, direction);
    if (a <= 1e-12f) return r;
    float half_b = dot(origin, direction);
    float c = dot(origin, origin) - 1.0f;
    float disc = half_b * half_b - a * c;
    if (disc < 0.0f) return r;
    float sd = sqrt(disc);
    float inv_a = 1.0f / a;
    float t0 = (-half_b - sd) * inv_a;
    if (t0 >= min_t && t0 <= max_t) {
        r.accept = true;
        r.distance = t0;
        return r;
    }
    float t1 = (-half_b + sd) * inv_a;
    if (t1 >= min_t && t1 <= max_t) {
        r.accept = true;
        r.distance = t1;
    }
    return r;
}

[[intersection(bounding_box, triangle_data, instancing)]]
BBoxIsectResult unitBoxIsect(float3 origin [[origin]],
                             float3 direction [[direction]],
                             float min_t [[min_distance]],
                             float max_t [[max_distance]]) {
    BBoxIsectResult r;
    r.accept = false;
    r.distance = max_t;
    float t_enter = -1e30f;
    float t_exit = 1e30f;
    for (int axis = 0; axis < 3; ++axis) {
        float d = direction[axis];
        if (abs(d) < 1e-12f) {
            if (origin[axis] < -1.0f || origin[axis] > 1.0f) return r;
        } else {
            float inv_d = 1.0f / d;
            float a = (-1.0f - origin[axis]) * inv_d;
            float b = ( 1.0f - origin[axis]) * inv_d;
            if (a > b) { float tmp = a; a = b; b = tmp; }
            t_enter = max(t_enter, a);
            t_exit = min(t_exit, b);
            if (t_enter > t_exit) return r;
        }
    }
    if (t_enter >= min_t && t_enter <= max_t) {
        r.accept = true;
        r.distance = t_enter;
    } else if (t_exit >= min_t && t_exit <= max_t) {
        r.accept = true;
        r.distance = t_exit;
    }
    return r;
}

[[intersection(bounding_box, triangle_data, instancing)]]
BBoxIsectResult unitQuadIsect(float3 origin [[origin]],
                              float3 direction [[direction]],
                              float min_t [[min_distance]],
                              float max_t [[max_distance]]) {
    BBoxIsectResult r;
    r.accept = false;
    r.distance = max_t;
    if (abs(direction.z) < 1e-8f) return r;
    float t = -origin.z / direction.z;
    if (t >= min_t && t <= max_t) {
        float2 p = origin.xy + t * direction.xy;
        if (p.x >= 0.0f && p.x <= 1.0f && p.y >= 0.0f && p.y <= 1.0f) {
            r.accept = true;
            r.distance = t;
        }
    }
    return r;
}

// ============================================================================
// Native Hardware Metal RT Scene Intersection + Volumes + Shadows
// ============================================================================
inline GpuHit sceneIntersect(thread const GpuRay& ray,
                             float t_min,
                             float t_max,
                             constant GPUUniforms& uniforms,
                             instance_acceleration_structure tlas,
                             intersection_function_table<triangle_data, instancing> ift,
                             device const uint* instance_to_obj,
                             device const GPUObject* objects,
                             device const uint* analytic_object_indices,
                             device const GPUTriShading* tri_shading,
                             device const GPUVertex* vertices,
                             device const GPUMaterial* materials,
                             texture2d_array<float, access::sample> scene_tex_array) {
    GpuHit closest;
    closest.hit = false;
    closest.distance = t_max;

    bool has_hit = false;
    float cur_t_max = t_max;
    uint best_obj_id = 0u;
    uint best_mat_id = 0u;
    float3 best_p_local = float3(0.0f);
    float3 best_geo_n_local = float3(0.0f, 1.0f, 0.0f);
    float3 best_N_local = float3(0.0f, 1.0f, 0.0f);
    float3 best_T_local = float3(1.0f, 0.0f, 0.0f);
    float3 best_B_local = float3(0.0f, 0.0f, 1.0f);
    float2 best_uv = float2(0.0f);

    if (uniforms.hw_denoise_flags.x != 0u) {
        // 1A. Infinite planes only (bounded spheres/boxes/quads reside in unified TLAS!)
        uint total_analytic = uniforms.counts.x + uniforms.counts.y;
        for (uint i = uniforms.counts.x; i < total_analytic; ++i) {
            uint obj_idx = analytic_object_indices[i];
            float t_w;
            float3 p_l, n_l, t_l, b_l;
            float2 uv;
            if (intersectAnalyticRaw(objects[obj_idx], ray, t_min, cur_t_max,
                                     t_w, p_l, n_l, t_l, b_l, uv)) {
                if (t_w < cur_t_max) {
                    cur_t_max = t_w;
                    has_hit = true;
                    best_obj_id = obj_idx;
                    best_mat_id = objects[obj_idx].meta.z;
                    best_p_local = p_l;
                    best_geo_n_local = n_l;
                    best_N_local = n_l;
                    best_T_local = t_l;
                    best_B_local = b_l;
                    best_uv = uv;
                }
            }
        }

        // 2A. Unified HW TLAS traversal across triangle meshes + canonical BBox primitives
        if (uniforms.misc_flags.z != 0u) {
            intersector<triangle_data, instancing> isect;
            metal::raytracing::ray mray(ray.origin, ray.direction, t_min, cur_t_max);
            uint mask = GPU_RT_MASK_OPAQUE_CAUSTIC | GPU_RT_MASK_TRANS_GLASS |
                        GPU_RT_MASK_ANALYTIC_OPAQUE | GPU_RT_MASK_ANALYTIC_GLASS |
                        GPU_RT_MASK_ANALYTIC_EMITTER;
            auto res = isect.intersect(mray, tlas, mask, ift);
            if (res.type == intersection_type::triangle && res.distance < cur_t_max) {
                cur_t_max = res.distance;
                has_hit = true;
                uint obj_id = instance_to_obj[res.instance_id];
                device const GPUObject& obj = objects[obj_id];
                uint vert_off = obj.mesh_info.x;
                uint tri_off = obj.mesh_info.y;
                uint sub_mat_off = obj.mesh_info.z;

                device const GPUTriShading& ts = tri_shading[tri_off + res.primitive_id];
                device const GPUVertex& v0 = vertices[vert_off + ts.indices_mat.x];
                device const GPUVertex& v1 = vertices[vert_off + ts.indices_mat.y];
                device const GPUVertex& v2 = vertices[vert_off + ts.indices_mat.z];

                float u = res.triangle_barycentric_coord.x;
                float v = res.triangle_barycentric_coord.y;
                float w0 = 1.0f - u - v;

                best_obj_id = obj_id;
                best_mat_id = obj.meta.z;
                if ((obj.meta.w & 1u) != 0u && ts.indices_mat.w != 0xFFFFFFFFu) {
                    best_mat_id = sub_mat_off + ts.indices_mat.w;
                }
                best_p_local = w0 * v0.pos_u.xyz + u * v1.pos_u.xyz + v * v2.pos_u.xyz;
                best_geo_n_local = ts.geo_normal.xyz;
                best_N_local = safeNormalize(
                    w0 * v0.normal_v.xyz + u * v1.normal_v.xyz + v * v2.normal_v.xyz,
                    ts.geo_normal.xyz
                );
                best_uv = w0 * float2(v0.pos_u.w, v0.normal_v.w)
                        + u * float2(v1.pos_u.w, v1.normal_v.w)
                        + v * float2(v2.pos_u.w, v2.normal_v.w);
                best_T_local = w0 * v0.tangent_h.xyz + u * v1.tangent_h.xyz + v * v2.tangent_h.xyz;
                best_B_local = w0 * v0.bitangent.xyz + u * v1.bitangent.xyz + v * v2.bitangent.xyz;
            } else if (res.type == intersection_type::bounding_box && res.distance < cur_t_max) {
                uint obj_id = instance_to_obj[res.instance_id];
                float t_w;
                float3 p_l, n_l, t_l, b_l;
                float2 uv;
                float t_upper = min(cur_t_max * 1.0005f + 1e-4f, res.distance * 1.001f + 1e-3f);
                if (intersectAnalyticRaw(objects[obj_id], ray, t_min, t_upper,
                                         t_w, p_l, n_l, t_l, b_l, uv)) {
                    if (!has_hit || t_w <= cur_t_max) {
                        cur_t_max = t_w;
                        has_hit = true;
                        best_obj_id = obj_id;
                        best_mat_id = objects[obj_id].meta.z;
                        best_p_local = p_l;
                        best_geo_n_local = n_l;
                        best_N_local = n_l;
                        best_T_local = t_l;
                        best_B_local = b_l;
                        best_uv = uv;
                    }
                }
            }
        }
    } else {
        // 1B. Analytic primitives FIRST (tightens cur_t_max before hardware TLAS traversal!)
        uint total_analytic = uniforms.counts.x + uniforms.counts.y;
        for (uint i = 0u; i < total_analytic; ++i) {
            uint obj_idx = analytic_object_indices[i];
            float t_w;
            float3 p_l, n_l, t_l, b_l;
            float2 uv;
            if (intersectAnalyticRaw(objects[obj_idx], ray, t_min, cur_t_max,
                                     t_w, p_l, n_l, t_l, b_l, uv)) {
                if (t_w < cur_t_max) {
                    cur_t_max = t_w;
                    has_hit = true;
                    best_obj_id = obj_idx;
                    best_mat_id = objects[obj_idx].meta.z;
                    best_p_local = p_l;
                    best_geo_n_local = n_l;
                    best_N_local = n_l;
                    best_T_local = t_l;
                    best_B_local = b_l;
                    best_uv = uv;
                }
            }
        }

        // 2B. Hardware RT TLAS + BLAS for all triangle Meshes using tightened cur_t_max
        if (uniforms.misc_flags.z != 0u) {
            intersector<triangle_data, instancing> isect;
            isect.assume_geometry_type(geometry_type::triangle);
            isect.force_opacity(forced_opacity::opaque);
            metal::raytracing::ray mray(ray.origin, ray.direction, t_min, cur_t_max);
            auto res = isect.intersect(mray, tlas, GPU_RT_MASK_OPAQUE_CAUSTIC | GPU_RT_MASK_TRANS_GLASS);
            if (res.type == intersection_type::triangle && res.distance < cur_t_max) {
                cur_t_max = res.distance;
                has_hit = true;
                uint obj_id = instance_to_obj[res.instance_id];
                device const GPUObject& obj = objects[obj_id];
                uint vert_off = obj.mesh_info.x;
                uint tri_off = obj.mesh_info.y;
                uint sub_mat_off = obj.mesh_info.z;

                device const GPUTriShading& ts = tri_shading[tri_off + res.primitive_id];
                device const GPUVertex& v0 = vertices[vert_off + ts.indices_mat.x];
                device const GPUVertex& v1 = vertices[vert_off + ts.indices_mat.y];
                device const GPUVertex& v2 = vertices[vert_off + ts.indices_mat.z];

                float u = res.triangle_barycentric_coord.x;
                float v = res.triangle_barycentric_coord.y;
                float w0 = 1.0f - u - v;

                best_obj_id = obj_id;
                best_mat_id = obj.meta.z;
                if ((obj.meta.w & 1u) != 0u && ts.indices_mat.w != 0xFFFFFFFFu) {
                    best_mat_id = sub_mat_off + ts.indices_mat.w;
                }
                best_p_local = w0 * v0.pos_u.xyz + u * v1.pos_u.xyz + v * v2.pos_u.xyz;
                best_geo_n_local = ts.geo_normal.xyz;
                best_N_local = safeNormalize(
                    w0 * v0.normal_v.xyz + u * v1.normal_v.xyz + v * v2.normal_v.xyz,
                    ts.geo_normal.xyz
                );
                best_uv = w0 * float2(v0.pos_u.w, v0.normal_v.w)
                        + u * float2(v1.pos_u.w, v1.normal_v.w)
                        + v * float2(v2.pos_u.w, v2.normal_v.w);
                best_T_local = w0 * v0.tangent_h.xyz + u * v1.tangent_h.xyz + v * v2.tangent_h.xyz;
                best_B_local = w0 * v0.bitangent.xyz + u * v1.bitangent.xyz + v * v2.bitangent.xyz;
            }
        }
    }

    // 3. Deferred single finalizeGpuHit call ONLY for the winning surface
    if (has_hit) {
        finalizeGpuHit(closest, objects[best_obj_id], best_obj_id, best_mat_id, ray, cur_t_max,
                       best_p_local, best_geo_n_local, best_N_local, best_T_local, best_B_local, best_uv,
                       materials, scene_tex_array);
    }

    return closest;
}

inline float3 evaluateVolumesTransmittance(thread const GpuRay& ray,
                                           float t_max,
                                           constant GPUUniforms& uniforms,
                                           instance_acceleration_structure tlas,
                                           device const uint* instance_to_obj,
                                           device const GPUObject* objects,
                                           device const GPUMeshMedium* mesh_media,
                                           device const GPUBlobMedium* blob_media,
                                           device const GPUBlob* blobs) {
    if (uniforms.vol_counts.w == 0u || t_max <= 0.0f) return float3(1.0f);
    if (!aabbIntersectSimple(uniforms.vol_union_bmin.xyz, uniforms.vol_union_bmax.xyz, ray, 0.0f, t_max)) {
        return float3(1.0f);
    }

    float3 vt = float3(1.0f);

    // 1. MeshMedium via hardware Metal RT ray-march intervals (zero stack!)
    uint n_mesh_vol = uniforms.vol_counts.x;
    if (n_mesh_vol > 0u && uniforms.misc_flags.z != 0u) {
        intersector<triangle_data, instancing> vol_isect;
        vol_isect.assume_geometry_type(geometry_type::triangle);
        vol_isect.force_opacity(forced_opacity::opaque);

        for (uint v = 0u; v < n_mesh_vol; ++v) {
            uint obj_idx = mesh_media[v].meta.x;
            device const GPUObject& obj = objects[obj_idx];
            if (!aabbIntersectSimple(obj.aabb_min.xyz, obj.aabb_max.xyz, ray, 0.0f, t_max)) {
                continue;
            }

            float hits[8];
            int cnt = 0;
            float cur_min = GPU_EPSILON;
            int max_steps = (uniforms.gaze_fovea.w > 0.5f) ? 4 : 8;
            for (int step = 0; step < max_steps; ++step) {
                metal::raytracing::ray mray(ray.origin, ray.direction, cur_min, GPU_INF);
                auto res = vol_isect.intersect(mray, tlas, GPU_RT_MASK_MESH_MEDIUM);
                if (res.type != intersection_type::triangle) break;
                if (instance_to_obj[res.instance_id] == obj_idx) {
                    hits[cnt++] = res.distance;
                }
                cur_min = res.distance + 2e-4f;
            }
            float d = computeDistanceInsideIntervals(hits, cnt, GPU_EPSILON, t_max);
            if (d > 0.0f) {
                vt *= exp(-mesh_media[v].sigma_a.xyz * d);
            }
        }
    }

    // 2. BlobMedium
    uint n_blob_vol = uniforms.vol_counts.y;
    for (uint v = 0u; v < n_blob_vol; ++v) {
        device const GPUBlobMedium& bm = blob_media[v];
        float3 bmin = bm.bmin_step.xyz;
        float3 bmax = bm.bmax_dens.xyz;

        float t0 = 0.0f;
        float t1 = t_max;
        bool miss = false;
        for (int axis = 0; axis < 3; ++axis) {
            float inv_d = ray.inv_direction[axis];
            float orig = ray.origin[axis];
            float t_near = (bmin[axis] - orig) * inv_d;
            float t_far  = (bmax[axis] - orig) * inv_d;
            if (t_near > t_far) { float tmp = t_near; t_near = t_far; t_far = tmp; }
            t0 = max(t0, t_near);
            t1 = min(t1, t_far);
            if (t0 >= t1) { miss = true; break; }
        }
        if (miss) continue;

        float seg_len = t1 - t0;
        float motion_step_mult = (uniforms.gaze_fovea.w > 0.5f) ? 1.75f : 1.0f;
        float safe_step = max(bm.bmin_step.w, 1e-4f) * (1.0f + 0.18f * t0) * motion_step_mult;
        int num_steps = max(1, int(ceil(seg_len / safe_step)));
        float dt = seg_len / float(num_steps);
        float iso = bm.sigma_iso.w;
        float inv_denom = 1.0f / max(1.0f - iso, 1e-4f);
        bool density_mod = (bm.bmax_dens.w > 0.5f);
        uint first_b = bm.blob_range.x;
        uint cnt_b = bm.blob_range.y;

        float optical_path = 0.0f;
        for (int i = 0; i < num_steps; ++i) {
            float t = t0 + (float(i) + 0.5f) * dt;
            float3 p = ray.origin + t * ray.direction;
            float field = 0.0f;
            for (uint bi = 0u; bi < cnt_b; ++bi) {
                device const GPUBlob& bl = blobs[first_b + bi];
                float3 diff = p - bl.center_r2.xyz;
                float d2 = dot(diff, diff);
                if (d2 < bl.center_r2.w) {
                    float u = 1.0f - d2 * bl.inv_r2_weight.x;
                    field += bl.inv_r2_weight.y * (u * u * u);
                }
            }
            if (field > iso) {
                if (density_mod) {
                    float density = clamp((field - iso) * inv_denom, 0.0f, 1.5f);
                    optical_path += density * dt;
                } else {
                    optical_path += dt;
                }
            }
        }
        if (optical_path > 0.0f) {
            vt *= exp(-bm.sigma_iso.xyz * optical_path);
        }
    }

    return vt;
}

inline bool isShadowHardBlocked(thread const GpuRay& shadow_ray,
                                float limit,
                                uint ignore_emitter_idx,
                                constant GPUUniforms& uniforms,
                                instance_acceleration_structure tlas,
                                intersection_function_table<triangle_data, instancing> ift,
                                device const GPUObject* objects,
                                device const uint* analytic_object_indices,
                                device const uint* analytic_emitter_indices,
                                device const GPUMaterial* materials) {
    if (limit <= GPU_EPSILON) return false;

    if (uniforms.hw_denoise_flags.x != 0u) {
        if (uniforms.misc_flags.z != 0u) {
            intersector<triangle_data, instancing> shadow_isect;
            shadow_isect.accept_any_intersection(true);
            metal::raytracing::ray sray(shadow_ray.origin, shadow_ray.direction, GPU_EPSILON, limit);
            auto res = shadow_isect.intersect(
                sray, tlas, GPU_RT_MASK_OPAQUE_CAUSTIC | GPU_RT_MASK_ANALYTIC_OPAQUE, ift
            );
            if (res.type != intersection_type::none) {
                return true;
            }
        }
        uint inf_end = uniforms.counts.x + uniforms.counts.y;
        for (uint i = uniforms.counts.x; i < inf_end; ++i) {
            uint obj_idx = analytic_object_indices[i];
            if (obj_idx == ignore_emitter_idx) continue;
            device const GPUMaterial& m = materials[objects[obj_idx].meta.z];
            if (m.tex_ids.z == 0 || m.tex_ids.w != 0) {
                if (intersectAnalyticAny(objects[obj_idx], shadow_ray, GPU_EPSILON, limit)) {
                    return true;
                }
            }
        }
        uint n_em = uniforms.hw_denoise_flags.z;
        for (uint i = 0u; i < n_em; ++i) {
            uint obj_idx = analytic_emitter_indices[i];
            if (obj_idx == ignore_emitter_idx) continue;
            if (intersectAnalyticAny(objects[obj_idx], shadow_ray, GPU_EPSILON, limit)) {
                return true;
            }
        }
        return false;
    }

    // 1. Hardware RT accept_any_intersection for opaque & caustic-casting meshes
    if (uniforms.misc_flags.z != 0u) {
        intersector<triangle_data, instancing> shadow_isect;
        shadow_isect.assume_geometry_type(geometry_type::triangle);
        shadow_isect.force_opacity(forced_opacity::opaque);
        shadow_isect.accept_any_intersection(true);
        metal::raytracing::ray sray(shadow_ray.origin, shadow_ray.direction, GPU_EPSILON, limit);
        auto res = shadow_isect.intersect(sray, tlas, GPU_RT_MASK_OPAQUE_CAUSTIC);
        if (res.type != intersection_type::none) {
            return true;
        }
    }

    // 2. Analytic blockers
    uint total_analytic = uniforms.counts.x + uniforms.counts.y;
    for (uint i = 0u; i < total_analytic; ++i) {
        uint obj_idx = analytic_object_indices[i];
        if (obj_idx == ignore_emitter_idx) continue;
        device const GPUMaterial& m = materials[objects[obj_idx].meta.z];
        if (m.tex_ids.z == 0 || m.tex_ids.w != 0) {
            if (intersectAnalyticAny(objects[obj_idx], shadow_ray, GPU_EPSILON, limit)) {
                return true;
            }
        }
    }

    return false;
}

inline float3 shadowTransmittance(thread const GpuRay& shadow_ray,
                                  float max_dist,
                                  uint ignore_emitter_idx,
                                  constant GPUUniforms& uniforms,
                                  instance_acceleration_structure tlas,
                                  intersection_function_table<triangle_data, instancing> ift,
                                  device const uint* instance_to_obj,
                                  device const GPUObject* objects,
                                  device const uint* analytic_object_indices,
                                  device const uint* analytic_emitter_indices,
                                  device const GPUMaterial* materials,
                                  device const uint* analytic_glass_indices,
                                  device const GPUMeshMedium* mesh_media,
                                  device const GPUBlobMedium* blob_media,
                                  device const GPUBlob* blobs) {
    float limit = max_dist - GPU_EPSILON;
    if (limit <= GPU_EPSILON) {
        return evaluateVolumesTransmittance(shadow_ray, max_dist, uniforms, tlas, instance_to_obj,
                                            objects, mesh_media, blob_media, blobs);
    }

    if (isShadowHardBlocked(shadow_ray, limit, ignore_emitter_idx, uniforms,
                            tlas, ift, objects, analytic_object_indices, analytic_emitter_indices, materials)) {
        return float3(0.0f);
    }

    float3 transmittance = float3(1.0f);

    // 3. Non-caustic transparent analytic glass
    uint n_glass = uniforms.vol_counts.z;
    for (uint g = 0u; g < n_glass; ++g) {
        uint obj_idx = analytic_glass_indices[g];
        if (obj_idx == ignore_emitter_idx) continue;
        device const GPUObject& obj = objects[obj_idx];
        if (!aabbIntersectSimple(obj.aabb_min.xyz, obj.aabb_max.xyz, shadow_ray, GPU_EPSILON, limit)) {
            continue;
        }
        float hits[8];
        int raw_cnt = collectAnalyticIntervals(obj, shadow_ray, GPU_INF, hits, 8);
        float d_inside = computeDistanceInsideIntervals(hits, raw_cnt, GPU_EPSILON, limit);
        if (d_inside > 0.0f) {
            device const GPUMaterial& m = materials[obj.meta.z];
            float ior = m.absorption_ior.w;
            float f0 = (ior - 1.0f) / (ior + 1.0f);
            f0 = f0 * f0;
            float fresnel_pass = (1.0f - f0) * (1.0f - f0);
            transmittance *= fresnel_pass * exp(-m.absorption_ior.xyz * d_inside);
        }
    }

    // 4. Non-caustic transparent glass meshes (mask 0x02) gated by constant-register union AABB
    if (uniforms.restir_extra.w > 0.5f &&
        uniforms.misc_flags.z != 0u &&
        aabbIntersectSimple(uniforms.mesh_glass_bmin.xyz, uniforms.mesh_glass_bmax.xyz, shadow_ray, GPU_EPSILON, limit)) {
        intersector<triangle_data, instancing> glass_isect;
        glass_isect.assume_geometry_type(geometry_type::triangle);
        glass_isect.force_opacity(forced_opacity::opaque);

        float hits[8];
        int cnt = 0;
        uint hit_obj = 0xFFFFFFFFu;
        float cur_min = GPU_EPSILON;
        for (int step = 0; step < 8; ++step) {
            metal::raytracing::ray mray(shadow_ray.origin, shadow_ray.direction, cur_min, GPU_INF);
            auto res = glass_isect.intersect(mray, tlas, GPU_RT_MASK_TRANS_GLASS);
            if (res.type != intersection_type::triangle) break;
            if (hit_obj == 0xFFFFFFFFu) hit_obj = instance_to_obj[res.instance_id];
            if (instance_to_obj[res.instance_id] == hit_obj) {
                hits[cnt++] = res.distance;
            }
            cur_min = res.distance + 2e-4f;
        }
        if (cnt > 0 && hit_obj != 0xFFFFFFFFu) {
            float d_inside = computeDistanceInsideIntervals(hits, cnt, GPU_EPSILON, limit);
            if (d_inside > 0.0f) {
                device const GPUMaterial& m = materials[objects[hit_obj].meta.z];
                float ior = m.absorption_ior.w;
                float f0 = (ior - 1.0f) / (ior + 1.0f);
                f0 = f0 * f0;
                float fresnel_pass = (1.0f - f0) * (1.0f - f0);
                transmittance *= fresnel_pass * exp(-m.absorption_ior.xyz * d_inside);
            }
        }
    }

    // 5. Participating media
    transmittance *= evaluateVolumesTransmittance(shadow_ray, max_dist, uniforms, tlas, instance_to_obj,
                                                  objects, mesh_media, blob_media, blobs);
    return transmittance;
}

// ============================================================================
// Flux-Weighted Alias Table Emitter Sampling & ReSTIR Helpers
// ============================================================================
inline GPUReservoir makeEmptyReservoir() {
    GPUReservoir r;
    r.sample_pos_wsum = float4(0.0f);
    r.sample_norm_W = float4(0.0f);
    r.meta = uint4(0xFFFFFFFFu, 0u, 0u, 0u);
    return r;
}

inline void sampleLightUniform(uint num_lights,
                               device const GPULight* lights,
                               thread GpuRNG& rng,
                               thread uint& out_light_idx,
                               thread float3& out_pos,
                               thread float3& out_norm,
                               thread uint& out_is_point,
                               thread float& out_p_source) {
    uint li = min(uint(rand01(rng) * float(num_lights)), num_lights - 1u);
    float p_light = 1.0f / float(num_lights);
    device const GPULight& l = lights[li];
    uint ltype = l.meta.x;

    out_light_idx = li;
    if (ltype == GPU_LIGHT_POINT) {
        out_pos = l.pos_or_corner.xyz;
        out_norm = float3(0.0f);
        out_is_point = 1u;
        out_p_source = p_light;
    } else if (ltype == GPU_LIGHT_QUAD) {
        float u = rand01(rng);
        float v = rand01(rng);
        out_pos = l.pos_or_corner.xyz + u * l.u_vec.xyz + v * l.v_vec.xyz;
        out_norm = l.normal.xyz;
        out_is_point = 0u;
        out_p_source = p_light / max(l.u_vec.w, 1e-8f);
    } else {
        float3 n_l = randomUnitVector(rng);
        out_pos = l.pos_or_corner.xyz + l.pos_or_corner.w * n_l;
        out_norm = n_l;
        out_is_point = 0u;
        out_p_source = p_light / max(2.0f * l.u_vec.w, 1e-8f);
    }
}

inline void sampleLightAlias(uint num_lights,
                             device const GPULight* lights,
                             device const GPUAliasEntry* alias_table,
                             thread GpuRNG& rng,
                             thread uint& out_light_idx,
                             thread float3& out_pos,
                             thread float3& out_norm,
                             thread uint& out_is_point,
                             thread float& out_p_source) {
    uint bin = min(uint(rand01(rng) * float(num_lights)), num_lights - 1u);
    device const GPUAliasEntry& e = alias_table[bin];
    uint li = (rand01(rng) < e.prob) ? bin : e.alias_idx;
    float p_light = max(alias_table[li].pmf, 1e-12f);

    device const GPULight& l = lights[li];
    uint ltype = l.meta.x;

    out_light_idx = li;
    if (ltype == GPU_LIGHT_POINT) {
        out_pos = l.pos_or_corner.xyz;
        out_norm = float3(0.0f);
        out_is_point = 1u;
        out_p_source = p_light;
    } else if (ltype == GPU_LIGHT_QUAD) {
        float u = rand01(rng);
        float v = rand01(rng);
        out_pos = l.pos_or_corner.xyz + u * l.u_vec.xyz + v * l.v_vec.xyz;
        out_norm = l.normal.xyz;
        out_is_point = 0u;
        out_p_source = p_light / max(l.u_vec.w, 1e-8f);
    } else {
        float3 n_l = randomUnitVector(rng);
        out_pos = l.pos_or_corner.xyz + l.pos_or_corner.w * n_l;
        out_norm = n_l;
        out_is_point = 0u;
        out_p_source = p_light / max(2.0f * l.u_vec.w, 1e-8f);
    }
}

inline float3 evalUnshadowedBrdfLeG(float3 hit_pos,
                                    float3 N,
                                    float3 geo_normal,
                                    float3 V,
                                    float3 kd,
                                    float3 ks,
                                    float shininess,
                                    uint light_idx,
                                    float3 sample_pos,
                                    float3 sample_norm,
                                    device const GPULight* lights) {
    if (light_idx == 0xFFFFFFFFu) return float3(0.0f);
    device const GPULight& l = lights[light_idx];

    float3 to_l = sample_pos - hit_pos;
    float dist2 = dot(to_l, to_l);
    float l_dist = sqrt(max(dist2, 1e-12f));
    float3 l_dir = to_l / l_dist;

    float NdotL = dot(N, l_dir);
    float geo_NdotL = dot(geo_normal, l_dir);
    if (NdotL <= 0.0f || geo_NdotL <= 0.0f) return float3(0.0f);

    uint ltype = l.meta.x;
    float3 l_intensity;
    if (ltype == GPU_LIGHT_POINT) {
        l_intensity = l.color_or_radiance.xyz / (1.0f + l.color_or_radiance.w * dist2);
    } else if (ltype == GPU_LIGHT_QUAD) {
        float cos_l = dot(sample_norm, -l_dir);
        cos_l = (l.meta.z != 0u) ? abs(cos_l) : max(0.0f, cos_l);
        if (cos_l <= 0.0f) return float3(0.0f);
        l_intensity = l.color_or_radiance.xyz * (cos_l / (1.0f + l.color_or_radiance.w * dist2));
    } else {
        float cos_l = max(0.0f, dot(sample_norm, -l_dir));
        if (cos_l <= 0.0f) return float3(0.0f);
        l_intensity = l.color_or_radiance.xyz * (cos_l / (1.0f + l.color_or_radiance.w * dist2));
    }

    float3 contrib = kd * NdotL;
    if (shininess > 0.0f && (ks.x > 0.0f || ks.y > 0.0f || ks.z > 0.0f)) {
        float3 R_l = reflect(-l_dir, N);
        float spec_dot = max(0.0f, dot(R_l, V));
        if (spec_dot > 0.0f) {
            contrib += ks * pow(spec_dot, shininess);
        }
    }
    return l_intensity * contrib;
}

inline float3 evalUnshadowedGBuffer(GPUGBufferPixel gbuf,
                                    uint light_idx,
                                    float3 sample_pos,
                                    float3 sample_norm,
                                    device const GPULight* lights) {
    return evalUnshadowedBrdfLeG(
        gbuf.pos_dist.xyz,
        normalize(gbuf.normal_shininess.xyz),
        gbuf.geo_norm_refl.xyz,
        normalize(-gbuf.ray_dir_vol.xyz),
        gbuf.kd_rough.xyz,
        gbuf.ks_ior.xyz,
        gbuf.normal_shininess.w,
        light_idx,
        sample_pos,
        sample_norm,
        lights
    );
}

inline float evaluateTargetPdfGBuffer(GPUGBufferPixel gbuf,
                                      GPUReservoir R,
                                      device const GPULight* lights) {
    if ((gbuf.meta.x & GPU_GBUF_FLAG_VALID_OPAQUE) == 0u || R.meta.x == 0xFFFFFFFFu) {
        return 0.0f;
    }
    float3 F = evalUnshadowedGBuffer(gbuf, R.meta.x, R.sample_pos_wsum.xyz, R.sample_norm_W.xyz, lights);
    return max(0.0f, luminance3(F));
}

inline bool updateReservoirSample(thread GPUReservoir& R,
                                  uint light_idx,
                                  float3 sample_pos,
                                  float3 sample_norm,
                                  uint is_point,
                                  float w_ris,
                                  float target_pdf,
                                  float rand_u) {
    R.sample_pos_wsum.w += w_ris;
    R.meta.y += 1u;
    if (w_ris > 0.0f && (rand_u * R.sample_pos_wsum.w) < w_ris) {
        R.sample_pos_wsum.xyz = sample_pos;
        R.sample_norm_W.xyz = sample_norm;
        R.meta.x = light_idx;
        R.meta.z = as_type<uint>(target_pdf);
        R.meta.w = is_point;
        return true;
    }
    return false;
}

// ============================================================================
// Camera Ray Generation & Tone Mapping
// ============================================================================
inline float3 acesFitted(float3 x) {
    const float a = 2.51f;
    const float b = 0.03f;
    const float c = 2.43f;
    const float d = 0.59f;
    const float e = 0.14f;
    return clamp((x * (a * x + b)) / (x * (c * x + d) + e), 0.0f, 1.0f);
}

inline float3 applyDisplayTransform(float3 linear_rgb, constant GPUUniforms& uniforms) {
    float3 display = max(linear_rgb, float3(0.0f)) * uniforms.caustic_params.z;
    int tm = uniforms.tex_flags.z;
    if (tm == GPU_TONEMAP_ACES) {
        display = acesFitted(display);
    } else if (tm == GPU_TONEMAP_REINHARD) {
        display = clamp(display / (float3(1.0f) + display), 0.0f, 1.0f);
    } else {
        display = clamp(display, 0.0f, 1.0f);
    }

    float gamma = uniforms.caustic_params.w;
    if (gamma > 0.0f && gamma != 1.0f) {
        display = safePow3(clamp(display, 0.0f, 1.0f), float3(1.0f / gamma));
    }
    return display;
}

inline float3 computeUnjitteredDir(uint px, uint py, constant GPUUniforms& uniforms) {
    float w = float(uniforms.dims.x);
    float h = float(uniforms.dims.y);
    float u_ndc = ((float(px) + 0.5f) / w) * 2.0f - 1.0f;
    float v_ndc = 1.0f - ((float(py) + 0.5f) / h) * 2.0f;
    return normalize(uniforms.camera_forward.xyz
                     + u_ndc * uniforms.camera_right.w * uniforms.camera_right.xyz
                     + v_ndc * uniforms.camera_up.w * uniforms.camera_up.xyz);
}

// ============================================================================
// Perceptual Luminance-Contrast (Tursun et al. 2019) + 3D Distance Budgeting
// ============================================================================
inline float3 computeGazeDir(constant GPUUniforms& u) {
    float2 g_uv = clamp(u.gaze_fovea.xy, float2(0.05f), float2(0.95f));
    float u_ndc = g_uv.x * 2.0f - 1.0f;
    float v_ndc = 1.0f - g_uv.y * 2.0f;
    return normalize(u.camera_forward.xyz
                     + u_ndc * u.camera_right.w * u.camera_right.xyz
                     + v_ndc * u.camera_up.w * u.camera_up.xyz);
}

inline float computePerceptualQuality(uint2 gid,
                                      float hit_dist,
                                      float local_contrast,
                                      constant GPUUniforms& u) {
    if (u.gaze_fovea.z <= 0.001f) return 1.0f;
    float3 gaze_dir = computeGazeDir(u);
    float3 unjit_dir = computeUnjitteredDir(gid.x, gid.y, u);
    float e_deg = acos(clamp(dot(unjit_dir, gaze_dir), -1.0f, 1.0f)) * 57.2957795f;
    float ecc_drop = smoothstep(4.5f, 20.0f, e_deg) * (0.55f + 0.75f * clamp(local_contrast, 0.0f, 1.0f));
    float dist_drop = (hit_dist > 0.0f) ? smoothstep(2.5f, 9.5f, hit_dist) : 0.0f;
    return clamp(1.0f - u.gaze_fovea.z * (0.50f * ecc_drop + 0.35f * dist_drop), 0.20f, 1.0f);
}

inline float gbufLum(device const GPUGBufferPixel& p) {
    return luminance3(p.kd_rough.xyz + p.emission_flags.xyz);
}

inline float computeMichelsonContrast5Tap(int2 center,
                                          uint buf_w,
                                          uint buf_h,
                                          device const GPUGBufferPixel* gbuf) {
    int cx = clamp(center.x, 0, int(buf_w) - 1);
    int cy = clamp(center.y, 0, int(buf_h) - 1);
    float l0 = gbufLum(gbuf[uint(cy) * buf_w + uint(cx)]);
    float l_min = l0;
    float l_max = l0;

    const int2 offsets[4] = { int2(-2, 0), int2(2, 0), int2(0, -2), int2(0, 2) };
    for (int i = 0; i < 4; ++i) {
        int sx = clamp(cx + offsets[i].x, 0, int(buf_w) - 1);
        int sy = clamp(cy + offsets[i].y, 0, int(buf_h) - 1);
        float ls = gbufLum(gbuf[uint(sy) * buf_w + uint(sx)]);
        l_min = min(l_min, ls);
        l_max = max(l_max, ls);
    }
    return clamp((l_max - l_min) / (l_max + l_min + 0.05f), 0.0f, 1.0f);
}

inline uint computePerceptualMaxDepth(uint2 gid,
                                      uint buf_w,
                                      uint buf_h,
                                      float hit_dist,
                                      bool is_dielectric,
                                      int max_depth,
                                      device const GPUGBufferPixel* gbuffer_curr,
                                      constant GPUUniforms& u,
                                      thread float& out_q) {
    float local_contrast = (u.gaze_fovea.z > 0.001f)
        ? computeMichelsonContrast5Tap(int2(gid), buf_w, buf_h, gbuffer_curr)
        : 0.0f;
    out_q = computePerceptualQuality(gid, hit_dist, local_contrast, u);
    if (max_depth <= 0) return 0u;
    uint base_cap = uint(max_depth);
    if (u.gaze_fovea.w > 0.5f) {
        base_cap = min(base_cap, is_dielectric ? 3u : 2u);
    }
    if (u.gaze_fovea.z <= 0.001f) {
        return base_cap;
    }
    if (out_q < 0.42f) return min(base_cap, 1u);
    if (out_q < 0.72f) return min(base_cap, 2u);
    return base_cap;
}

inline GpuRay generateCameraRay(uint px,
                                uint py,
                                uint sample_idx,
                                uint total_spp,
                                constant GPUUniforms& uniforms,
                                thread GpuRNG& rng) {
    float ox = 0.5f;
    float oy = 0.5f;

    if (uniforms.jitter_scale.z > 0.5f) {
        ox = 0.5f + uniforms.jitter_scale.x;
        oy = 0.5f + uniforms.jitter_scale.y;
    } else if (total_spp > 1u || uniforms.dims.w > 0u) {
        if (total_spp > 1u && uniforms.dims.w == 0u) {
            int k = int(sqrt(float(total_spp)));
            if (k >= 1 && int(sample_idx) < k * k) {
                int sx = int(sample_idx) % k;
                int sy = int(sample_idx) / k;
                ox = (float(sx) + rand01(rng)) / float(k);
                oy = (float(sy) + rand01(rng)) / float(k);
            } else {
                ox = rand01(rng);
                oy = rand01(rng);
            }
        } else {
            ox = rand01(rng);
            oy = rand01(rng);
        }
    }

    float w = float(uniforms.dims.x);
    float h = float(uniforms.dims.y);
    float u_ndc = ((float(px) + ox) / w) * 2.0f - 1.0f;
    float v_ndc = 1.0f - ((float(py) + oy) / h) * 2.0f;

    float3 eye     = uniforms.camera_eye.xyz;
    float3 forward = uniforms.camera_forward.xyz;
    float3 right   = uniforms.camera_right.xyz;
    float3 up      = uniforms.camera_up.xyz;
    float half_w   = uniforms.camera_right.w;
    float half_h   = uniforms.camera_up.w;

    float3 pinhole_dir = normalize(forward + u_ndc * half_w * right + v_ndc * half_h * up);

    float aperture = uniforms.camera_eye.w;
    if (uniforms.tex_flags.w != 0 && aperture > 0.0f) {
        float focal_dist = uniforms.camera_forward.w;
        float cos_theta = max(1e-4f, dot(pinhole_dir, forward));
        float t_focus = focal_dist / cos_theta;
        float3 p_focus = eye + t_focus * pinhole_dir;
        float2 disk = randomInUnitDisk(rng) * aperture;
        float3 ray_origin = eye + disk.x * right + disk.y * up;
        float3 ray_dir = normalize(p_focus - ray_origin);
        return makeRay(ray_origin, ray_dir);
    }

    return makeRay(eye, pinhole_dir);
}

// ============================================================================
// Iterative Direct + Bounce Ray Tracer (Brute-Force & Secondary Bounces)
// light_sample_mode: 0 = all lights, 1 = 1-light uniform, 2 = 4-cand inline Alias RIS
// ============================================================================
inline float3 evalDirectForHit(float3 hit_pos,
                               float3 N,
                               float3 geo_normal,
                               float3 V,
                               float3 kd,
                               float3 ks,
                               float shininess,
                               float3 amb_base,
                               int light_sample_mode,
                               thread GpuRNG& rng,
                               constant GPUUniforms& uniforms,
                               instance_acceleration_structure tlas,
                               intersection_function_table<triangle_data, instancing> ift,
                               device const uint* instance_to_obj,
                               device const GPUObject* objects,
                               device const uint* analytic_object_indices,
                               device const uint* analytic_emitter_indices,
                               device const GPUMaterial* materials,
                               texture2d<float, access::sample> caustic_tex,
                               device const GPULight* lights,
                               device const GPUAliasEntry* alias_table,
                               device const uint* analytic_glass_indices,
                               device const GPUMeshMedium* mesh_media,
                               device const GPUBlobMedium* blob_media,
                               device const GPUBlob* blobs) {
    float3 direct = uniforms.ambient_env.xyz * amb_base;
    uint num_lights = uniforms.counts.z;

    if (num_lights > 0u) {
        if (light_sample_mode == 0) {
            for (uint li = 0u; li < num_lights; ++li) {
                device const GPULight& l = lights[li];
                uint ltype = l.meta.x;
                uint emitter_idx = l.meta.y;

                float3 l_dir;
                float l_dist;
                float3 l_intensity;

                if (ltype == GPU_LIGHT_POINT) {
                    float3 to_l = l.pos_or_corner.xyz - hit_pos;
                    float dist2 = dot(to_l, to_l);
                    l_dist = sqrt(max(dist2, 1e-12f));
                    l_dir = to_l / l_dist;
                    l_intensity = l.color_or_radiance.xyz / (1.0f + l.color_or_radiance.w * dist2);
                } else if (ltype == GPU_LIGHT_QUAD) {
                    float u = rand01(rng);
                    float v = rand01(rng);
                    float3 sample_pos = l.pos_or_corner.xyz + u * l.u_vec.xyz + v * l.v_vec.xyz;
                    float3 to_l = sample_pos - hit_pos;
                    float dist2 = dot(to_l, to_l);
                    l_dist = sqrt(max(dist2, 1e-12f));
                    l_dir = to_l / l_dist;
                    float cos_l = dot(l.normal.xyz, -l_dir);
                    cos_l = (l.meta.z != 0u) ? abs(cos_l) : max(0.0f, cos_l);
                    l_intensity = l.color_or_radiance.xyz * (cos_l * l.u_vec.w / (1.0f + l.color_or_radiance.w * dist2));
                } else {
                    float3 center = l.pos_or_corner.xyz;
                    float radius = l.pos_or_corner.w;
                    float3 to_shade = hit_pos - center;
                    float dist_center = length(to_shade);
                    float3 n_l = randomUnitVector(rng);
                    if (dist_center > 1e-6f) {
                        float3 axis = to_shade / dist_center;
                        if (dot(n_l, axis) < 0.0f) n_l = -n_l;
                    }
                    float3 sample_pos = center + radius * n_l;
                    float3 to_l = sample_pos - hit_pos;
                    float dist2 = dot(to_l, to_l);
                    l_dist = sqrt(max(dist2, 1e-12f));
                    l_dir = to_l / l_dist;
                    float cos_l = max(0.0f, dot(n_l, -l_dir));
                    l_intensity = l.color_or_radiance.xyz * (cos_l * l.u_vec.w / (1.0f + l.color_or_radiance.w * dist2));
                }

                float NdotL = dot(N, l_dir);
                float geo_NdotL = dot(geo_normal, l_dir);
                if (NdotL <= 0.0f || geo_NdotL <= 0.0f) continue;

                GpuRay sray = makeRay(hit_pos + GPU_EPSILON * geo_normal, l_dir);
                float3 vis = shadowTransmittance(sray, l_dist, emitter_idx, uniforms,
                                                 tlas, ift, instance_to_obj, objects, analytic_object_indices,
                                                 analytic_emitter_indices, materials, analytic_glass_indices,
                                                 mesh_media, blob_media, blobs);
                if (vis.x <= 0.0f && vis.y <= 0.0f && vis.z <= 0.0f) continue;

                float3 contrib = kd * NdotL;
                if (shininess > 0.0f && (ks.x > 0.0f || ks.y > 0.0f || ks.z > 0.0f)) {
                    float3 R_l = reflect(-l_dir, N);
                    float spec_dot = max(0.0f, dot(R_l, V));
                    if (spec_dot > 0.0f) {
                        contrib += ks * pow(spec_dot, shininess);
                    }
                }
                direct += vis * l_intensity * contrib;
            }
        } else {
            uint cand_count = (light_sample_mode == 2) ? 4u : 1u;
            GPUReservoir ris = makeEmptyReservoir();
            float3 best_F = float3(0.0f);
            float best_p_source = 1.0f;

            for (uint c = 0u; c < cand_count; ++c) {
                uint li;
                float3 spos, snorm;
                uint is_pt;
                float p_source;
                if (light_sample_mode == 2) {
                    sampleLightAlias(num_lights, lights, alias_table, rng, li, spos, snorm, is_pt, p_source);
                } else {
                    sampleLightUniform(num_lights, lights, rng, li, spos, snorm, is_pt, p_source);
                }
                float3 F = evalUnshadowedBrdfLeG(hit_pos, N, geo_normal, V, kd, ks, shininess, li, spos, snorm, lights);
                float p_hat = max(0.0f, luminance3(F));
                float w_i = (p_source > 0.0f) ? (p_hat / p_source) : 0.0f;
                if (updateReservoirSample(ris, li, spos, snorm, is_pt, w_i, p_hat, rand01(rng))) {
                    best_F = F;
                    best_p_source = p_source;
                }
            }

            float target_pdf = as_type<float>(ris.meta.z);
            float W = 0.0f;
            if (cand_count == 1u) {
                W = (target_pdf > 0.0f && best_p_source > 0.0f) ? (1.0f / best_p_source) : 0.0f;
            } else if (target_pdf > 0.0f && ris.sample_pos_wsum.w > 0.0f) {
                W = ris.sample_pos_wsum.w / (float(cand_count) * target_pdf);
            }

            if (ris.meta.x != 0xFFFFFFFFu && W > 0.0f) {
                float3 to_l = ris.sample_pos_wsum.xyz - hit_pos;
                float l_dist = sqrt(max(dot(to_l, to_l), 1e-12f));
                float3 l_dir = to_l / l_dist;
                GpuRay sray = makeRay(hit_pos + GPU_EPSILON * geo_normal, l_dir);
                float3 vis = shadowTransmittance(sray, l_dist, lights[ris.meta.x].meta.y, uniforms,
                                                 tlas, ift, instance_to_obj, objects, analytic_object_indices,
                                                 analytic_emitter_indices, materials, analytic_glass_indices,
                                                 mesh_media, blob_media, blobs);
                direct += vis * best_F * W;
            }
        }
    }

    if (uniforms.misc_flags.x != 0u) {
        float3 caustic_irr = estimateCausticIrradianceHW(hit_pos, geo_normal, uniforms, caustic_tex);
        direct += (kd / GPU_PI) * caustic_irr;
    }

    return direct;
}

struct RayBranch {
    float3 origin;
    float3 direction;
    float3 throughput;
    int depth;
};

inline float3 traceRayIterative(GpuRay primary_ray,
                                int start_depth,
                                float3 init_throughput,
                                int light_sample_mode,
                                thread GpuRNG& rng,
                                constant GPUUniforms& uniforms,
                                instance_acceleration_structure tlas,
                                intersection_function_table<triangle_data, instancing> ift,
                                device const uint* instance_to_obj,
                                device const GPUObject* objects,
                                device const uint* analytic_object_indices,
                                device const uint* analytic_emitter_indices,
                                device const GPUTriShading* tri_shading,
                                device const GPUVertex* vertices,
                                device const GPUMaterial* materials,
                                texture2d_array<float, access::sample> scene_tex_array,
                                texture2d<float, access::sample> env_tex,
                                texture2d<float, access::sample> caustic_tex,
                                device const GPULight* lights,
                                device const GPUAliasEntry* alias_table,
                                device const uint* analytic_glass_indices,
                                device const GPUMeshMedium* mesh_media,
                                device const GPUBlobMedium* blob_media,
                                device const GPUBlob* blobs,
                                device const GPUPerlinTable* perlin_tables) {
    float3 total_radiance = float3(0.0f);

    RayBranch branch_stack[4];
    int bsp = 0;

    GpuRay cur_ray = primary_ray;
    float3 throughput = init_throughput;
    int cur_start_depth = start_depth;
    int max_depth = int(uniforms.counts.w);

    for (;;) {
        for (int bounce = cur_start_depth; bounce <= max_depth; ++bounce) {
            if (max(throughput.x, max(throughput.y, throughput.z)) < 1e-4f) {
                break;
            }

            GpuHit hit = sceneIntersect(cur_ray, GPU_EPSILON, GPU_INF, uniforms,
                                        tlas, ift, instance_to_obj, objects, analytic_object_indices,
                                        tri_shading, vertices, materials, scene_tex_array);

            float vol_dist = hit.hit ? hit.distance : GPU_INF;
            float3 vol_trans = evaluateVolumesTransmittance(cur_ray, vol_dist, uniforms,
                                                            tlas, instance_to_obj, objects,
                                                            mesh_media, blob_media, blobs);
            throughput *= vol_trans;

            if (!hit.hit) {
                float3 bg = sampleEnvironmentMapHW(cur_ray.direction, uniforms, env_tex);
                total_radiance += throughput * bg;
                break;
            }

            device const GPUMaterial& mat = materials[hit.material_id];
            float3 emission = mat.emission_nstr.xyz;
            float3 kd = mat.diffuse_refl.xyz;
            float3 ks = mat.specular_rough.xyz;
            float shininess = mat.ambient_shininess.w;
            float reflectivity = mat.diffuse_refl.w;
            float roughness = mat.specular_rough.w;
            float3 shading_n = hit.shading_normal;

            int alb_tex_id = mat.tex_ids.x;
            if (alb_tex_id >= 0) {
                kd *= sampleImageTextureHW(alb_tex_id, hit.uv * mat.uv_scale_pad.xy, scene_tex_array);
            }

            if (mat.proc_params.x != GPU_PROC_NONE) {
                evaluateProceduralMaterial(mat, perlin_tables, hit.local_point, hit.geo_normal,
                                           objects[hit.object_id].normal_matrix,
                                           kd, ks, shininess, shading_n);
            }

            if (mat.tex_ids.z != 0) {
                float3 beer = float3(1.0f);
                if (!hit.front_face) {
                    beer = exp(-mat.absorption_ior.xyz * hit.distance);
                }
                total_radiance += throughput * emission;
                throughput *= beer;

                float ior = mat.absorption_ior.w;
                float eta = hit.front_face ? (1.0f / ior) : ior;
                float3 N = normalize(shading_n);
                float3 I = normalize(cur_ray.direction);
                float cos_i = clamp(dot(-I, N), 0.0f, 1.0f);
                float sin2_t = eta * eta * (1.0f - cos_i * cos_i);

                float3 R_dir = normalize(reflect(I, N));
                if (dot(R_dir, hit.geo_normal) <= 0.0f) {
                    R_dir = normalize(R_dir - 2.0f * dot(R_dir, hit.geo_normal) * hit.geo_normal);
                }
                float3 refl_origin = hit.intersection + GPU_EPSILON * hit.geo_normal;

                if (sin2_t >= 1.0f) {
                    cur_ray = makeRay(refl_origin, R_dir);
                    continue;
                }

                float r0 = (1.0f - ior) / (1.0f + ior);
                r0 = r0 * r0;
                float cos_t = sqrt(max(0.0f, 1.0f - sin2_t));
                float cos_x = hit.front_face ? cos_i : cos_t;
                float omc = 1.0f - cos_x;
                float omc5 = omc * omc * omc * omc * omc;
                float F = r0 + (1.0f - r0) * omc5;

                float3 T_dir = normalize(eta * I + (eta * cos_i - cos_t) * N);
                float3 refr_origin = hit.intersection - GPU_EPSILON * hit.geo_normal;

                if (bounce < 2 && bounce < max_depth && bsp < 4) {
                    RayBranch br;
                    br.origin = refl_origin;
                    br.direction = R_dir;
                    br.throughput = throughput * F;
                    br.depth = bounce + 1;
                    branch_stack[bsp++] = br;

                    throughput *= (1.0f - F);
                    cur_ray = makeRay(refr_origin, T_dir);
                    continue;
                } else {
                    if (rand01(rng) < F) {
                        cur_ray = makeRay(refl_origin, R_dir);
                    } else {
                        cur_ray = makeRay(refr_origin, T_dir);
                    }
                    continue;
                }
            }

            if (dot(emission, emission) > 0.0f &&
                dot(kd, kd) < 1e-6f &&
                dot(ks, ks) < 1e-6f &&
                reflectivity <= 0.0f) {
                total_radiance += throughput * emission;
                break;
            }

            float3 N = normalize(shading_n);
            float3 V = normalize(-cur_ray.direction);
            float3 mat_amb = mat.ambient_shininess.xyz;
            bool has_custom_amb = (dot(mat_amb, mat_amb) > 0.0f) && (alb_tex_id < 0) && (mat.proc_params.x == GPU_PROC_NONE);
            float3 amb_base = has_custom_amb ? mat_amb : kd;

            float3 direct = evalDirectForHit(hit.intersection, N, hit.geo_normal, V, kd, ks, shininess, amb_base,
                                             light_sample_mode, rng, uniforms,
                                             tlas, ift, instance_to_obj, objects, analytic_object_indices,
                                             analytic_emitter_indices, materials, caustic_tex, lights, alias_table,
                                             analytic_glass_indices, mesh_media, blob_media, blobs);

            if (reflectivity > 0.0f && bounce < max_depth) {
                total_radiance += throughput * (emission + (1.0f - reflectivity) * direct);
                throughput *= reflectivity;

                float3 R_dir = normalize(reflect(-V, N));
                if (roughness > 0.0f) {
                    R_dir = randomInCone(R_dir, roughness, rng);
                }
                if (dot(R_dir, hit.geo_normal) <= 0.0f) {
                    R_dir = normalize(R_dir - 2.0f * dot(R_dir, hit.geo_normal) * hit.geo_normal);
                }
                cur_ray = makeRay(hit.intersection + GPU_EPSILON * hit.geo_normal, R_dir);
                continue;
            } else if (reflectivity > 0.0f) {
                total_radiance += throughput * (emission + (1.0f - reflectivity) * direct);
                break;
            } else {
                total_radiance += throughput * (emission + direct);
                break;
            }
        }

        if (bsp <= 0) break;
        RayBranch next_b = branch_stack[--bsp];
        cur_ray = makeRay(next_b.origin, next_b.direction);
        throughput = next_b.throughput;
        cur_start_depth = next_b.depth;
    }

    return total_radiance;
}

// ============================================================================
// Brute-Force Compute Kernel (restir_mode == 0)
// ============================================================================
kernel void raytraceKernel(
    texture2d<float, access::write>        raw_hdr_tex             [[texture(0)]],
    texture2d_array<float, access::sample> scene_tex_array         [[texture(1)]],
    texture2d<float, access::sample>       env_tex                 [[texture(2)]],
    texture2d<float, access::sample>       caustic_tex             [[texture(3)]],
    constant GPUUniforms&                  uniforms                [[buffer(0)]],
    instance_acceleration_structure        tlas                    [[buffer(1)]],
    device const uint*                     instance_to_obj         [[buffer(2)]],
    device const GPUObject*                objects                 [[buffer(3)]],
    device const uint*                     analytic_object_indices [[buffer(4)]],
    device const GPUTriShading*            tri_shading             [[buffer(5)]],
    device const GPUVertex*                vertices                [[buffer(6)]],
    device const GPUMaterial*              materials               [[buffer(7)]],
    device const GPULight*                 lights                  [[buffer(8)]],
    device const GPUAliasEntry*            alias_table             [[buffer(9)]],
    device const uint*                     analytic_glass_indices  [[buffer(10)]],
    device const GPUMeshMedium*            mesh_media              [[buffer(11)]],
    device const GPUBlobMedium*            blob_media              [[buffer(12)]],
    device const GPUBlob*                  blobs                   [[buffer(13)]],
    device const GPUPerlinTable*           perlin_tables           [[buffer(14)]],
    intersection_function_table<triangle_data, instancing> ift          [[buffer(27)]],
    device const uint*                     analytic_emitter_indices [[buffer(28)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint width = uniforms.dims.x;
    uint height = uniforms.dims.y;
    if (gid.x >= width || gid.y >= height) return;

    uint pixel_idx = gid.y * width + gid.x;
    uint spp = max(1u, uniforms.dims.z);
    uint rng_frame = uniforms.misc_flags.w;

    float3 frame_sum = float3(0.0f);
    for (uint s = 0u; s < spp; ++s) {
        GpuRNG rng = makeRNG(pixel_idx, s, rng_frame);
        GpuRay ray = generateCameraRay(gid.x, gid.y, s, spp, uniforms, rng);
        float3 c = traceRayIterative(ray, 0, float3(1.0f), 0, rng, uniforms,
                                     tlas, ift, instance_to_obj, objects, analytic_object_indices,
                                     analytic_emitter_indices, tri_shading, vertices, materials,
                                     scene_tex_array, env_tex, caustic_tex,
                                     lights, alias_table, analytic_glass_indices,
                                     mesh_media, blob_media, blobs, perlin_tables);
        if (all(isfinite(c))) {
            c = clamp(c, float3(0.0f), float3(30.0f));
        } else {
            c = float3(0.0f);
        }
        frame_sum += c;
    }

    raw_hdr_tex.write(float4(frame_sum / float(spp), 1.0f), gid);
}

// ============================================================================
// HPG 2021 ReSTIR Kernel 1: G-Buffer + Motion Vectors + Alias RIS + Init Vis
// ============================================================================
kernel void restirInitKernel(
    texture2d_array<float, access::sample> scene_tex_array         [[texture(1)]],
    texture2d<float, access::sample>       env_tex                 [[texture(2)]],
    texture2d<float, access::write>        fx_motion_tex           [[texture(4)]],
    constant GPUUniforms&                  uniforms                [[buffer(0)]],
    instance_acceleration_structure        tlas                    [[buffer(1)]],
    device const uint*                     instance_to_obj         [[buffer(2)]],
    device const GPUObject*                objects                 [[buffer(3)]],
    device const uint*                     analytic_object_indices [[buffer(4)]],
    device const GPUTriShading*            tri_shading             [[buffer(5)]],
    device const GPUVertex*                vertices                [[buffer(6)]],
    device const GPUMaterial*              materials               [[buffer(7)]],
    device const GPULight*                 lights                  [[buffer(8)]],
    device const GPUAliasEntry*            alias_table             [[buffer(9)]],
    device const GPUMeshMedium*            mesh_media              [[buffer(11)]],
    device const GPUBlobMedium*            blob_media              [[buffer(12)]],
    device const GPUBlob*                  blobs                   [[buffer(13)]],
    device const GPUPerlinTable*           perlin_tables           [[buffer(14)]],
    device GPUGBufferPixel*                gbuffer_curr            [[buffer(15)]],
    device const GPUGBufferPixel*          gbuffer_prev            [[buffer(16)]],
    device GPUReservoir*                   init_reservoirs         [[buffer(17)]],
    device atomic_uint*                    wf_counters             [[buffer(21)]],
    intersection_function_table<triangle_data, instancing> ift          [[buffer(27)]],
    device const uint*                     analytic_emitter_indices [[buffer(28)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (gid.x == 0u && gid.y == 0u) {
        atomic_store_explicit(&wf_counters[0], 0u, memory_order_relaxed);
        atomic_store_explicit(&wf_counters[1], 0u, memory_order_relaxed);
        atomic_store_explicit(&wf_counters[2], 0u, memory_order_relaxed);
        atomic_store_explicit(&wf_counters[3], 0u, memory_order_relaxed);
    }
    uint width = uniforms.dims.x;
    uint height = uniforms.dims.y;
    if (gid.x >= width || gid.y >= height) return;

    uint pixel_idx = gid.y * width + gid.x;
    uint rng_frame = uniforms.misc_flags.w;
    GpuRNG rng = makeRNG(pixel_idx, 0u, rng_frame);

    GpuRay ray = generateCameraRay(gid.x, gid.y, 0u, 1u, uniforms, rng);
    GpuHit hit = sceneIntersect(ray, GPU_EPSILON, GPU_INF, uniforms,
                                tlas, ift, instance_to_obj, objects, analytic_object_indices,
                                tri_shading, vertices, materials, scene_tex_array);

    float vol_dist = hit.hit ? hit.distance : GPU_INF;
    float3 vol_trans = evaluateVolumesTransmittance(ray, vol_dist, uniforms,
                                                    tlas, instance_to_obj, objects,
                                                    mesh_media, blob_media, blobs);

    GPUGBufferPixel gbuf;
    gbuf.ray_dir_vol = float4(ray.direction, 0.0f);
    gbuf.vol_transmittance = float4(vol_trans, 0.0f);

    // Write unjittered pinhole motion vectors (prev_in_px - curr_in_px) for MetalFX
    if (uniforms.jitter_scale.w > 0.5f) {
        float2 motion = float2(0.0f, 0.0f);
        if (uniforms.restir_extra.y > 0.5f) {
            float3 unjit_dir = computeUnjitteredDir(gid.x, gid.y, uniforms);
            float3 p_pinhole = uniforms.camera_eye.xyz + (hit.hit ? hit.distance : 1000.0f) * unjit_dir;
            float3 p_world = hit.hit
                ? (objects[hit.object_id].prev_world_from_curr * float4(p_pinhole, 1.0f)).xyz
                : p_pinhole;
            float3 vp = p_world - uniforms.prev_camera_eye.xyz;
            float z_cam = dot(vp, uniforms.prev_camera_forward.xyz);
            if (z_cam > 1e-4f) {
                float u_ndc = dot(vp, uniforms.prev_camera_right.xyz) / (z_cam * uniforms.prev_camera_right.w);
                float v_ndc = dot(vp, uniforms.prev_camera_up.xyz) / (z_cam * uniforms.prev_camera_up.w);
                float prev_w = float(uniforms.out_dims.z);
                float prev_h = float(uniforms.out_dims.w);
                float prev_px = ((u_ndc + 1.0f) * 0.5f) * prev_w - 0.5f;
                float prev_py = ((1.0f - v_ndc) * 0.5f) * prev_h - 0.5f;
                motion = float2(prev_px - float(gid.x), prev_py - float(gid.y));
            }
        }
        fx_motion_tex.write(float4(motion.x, motion.y, 0.0f, 0.0f), gid);
    }

    if (!hit.hit) {
        float3 bg = sampleEnvironmentMapHW(ray.direction, uniforms, env_tex);
        gbuf.pos_dist = float4(0.0f, 0.0f, 0.0f, -1.0f);
        gbuf.normal_shininess = float4(0.0f, 1.0f, 0.0f, 0.0f);
        gbuf.geo_norm_refl = float4(0.0f, 1.0f, 0.0f, 0.0f);
        gbuf.kd_rough = float4(0.0f);
        gbuf.ks_ior = float4(0.0f, 0.0f, 0.0f, 1.0f);
        gbuf.emission_flags = float4(bg, 0.0f);
        gbuf.meta = uint4(0u, 0u, 0u, 0u);
        gbuffer_curr[pixel_idx] = gbuf;
        init_reservoirs[pixel_idx] = makeEmptyReservoir();
        return;
    }

    device const GPUMaterial& mat = materials[hit.material_id];
    float3 emission = mat.emission_nstr.xyz;
    float3 kd = mat.diffuse_refl.xyz;
    float3 ks = mat.specular_rough.xyz;
    float shininess = mat.ambient_shininess.w;
    float reflectivity = mat.diffuse_refl.w;
    float roughness = mat.specular_rough.w;
    float3 shading_n = hit.shading_normal;

    int alb_tex_id = mat.tex_ids.x;
    if (alb_tex_id >= 0) {
        kd *= sampleImageTextureHW(alb_tex_id, hit.uv * mat.uv_scale_pad.xy, scene_tex_array);
    }

    if (mat.proc_params.x != GPU_PROC_NONE) {
        evaluateProceduralMaterial(mat, perlin_tables, hit.local_point, hit.geo_normal,
                                   objects[hit.object_id].normal_matrix,
                                   kd, ks, shininess, shading_n);
    }

    bool is_dielectric = (mat.tex_ids.z != 0);
    bool pure_emissive = !is_dielectric &&
                         (dot(emission, emission) > 0.0f) &&
                         (dot(kd, kd) < 1e-6f) &&
                         (dot(ks, ks) < 1e-6f) &&
                         (reflectivity <= 0.0f);
    bool valid_opaque = (!is_dielectric && !pure_emissive);

    float3 mat_amb = mat.ambient_shininess.xyz;
    bool has_custom_amb = (dot(mat_amb, mat_amb) > 0.0f) && (alb_tex_id < 0) && (mat.proc_params.x == GPU_PROC_NONE);

    uint gflags = GPU_GBUF_FLAG_HIT;
    if (valid_opaque)   gflags |= GPU_GBUF_FLAG_VALID_OPAQUE;
    if (is_dielectric)  gflags |= GPU_GBUF_FLAG_DIELECTRIC;
    if (pure_emissive)  gflags |= GPU_GBUF_FLAG_PURE_EMISSIVE;
    if (hit.front_face) gflags |= GPU_GBUF_FLAG_FRONT_FACE;
    if (has_custom_amb) gflags |= GPU_GBUF_FLAG_CUSTOM_AMB;

    gbuf.pos_dist = float4(hit.intersection, hit.distance);
    gbuf.normal_shininess = float4(normalize(shading_n), shininess);
    gbuf.geo_norm_refl = float4(hit.geo_normal, reflectivity);
    gbuf.kd_rough = float4(kd, roughness);
    gbuf.ks_ior = float4(ks, mat.absorption_ior.w);
    gbuf.emission_flags = float4(emission, float(hit.material_id));
    gbuf.meta = uint4(gflags, hit.material_id, hit.object_id, 0u);
    gbuffer_curr[pixel_idx] = gbuf;

    GPUReservoir R = makeEmptyReservoir();
    uint num_lights = uniforms.counts.z;
    uint restir_mode = uniforms.restir_params.x;

    if (valid_opaque && num_lights > 0u) {
        if (restir_mode == GPU_RESTIR_NAIVE1) {
            uint li;
            float3 spos, snorm;
            uint is_pt;
            float p_source;
            sampleLightUniform(num_lights, lights, rng, li, spos, snorm, is_pt, p_source);
            float3 F = evalUnshadowedGBuffer(gbuf, li, spos, snorm, lights);
            float p_hat = max(0.0f, luminance3(F));
            float W = (p_hat > 0.0f && p_source > 0.0f) ? (1.0f / p_source) : 0.0f;

            R.sample_pos_wsum = float4(spos, (p_hat > 0.0f) ? 1.0f : 0.0f);
            R.sample_norm_W = float4(snorm, W);
            R.meta = uint4(li, 1u, as_type<uint>(p_hat), is_pt);
        } else {
            float local_contrast = 0.0f;
            uint prev_w = uniforms.out_dims.z;
            uint prev_h = uniforms.out_dims.w;
            if (uniforms.gaze_fovea.z > 0.001f && uniforms.restir_extra.y > 0.5f && prev_w > 0u && prev_h > 0u) {
                float3 p_hit_prev = (objects[hit.object_id].prev_world_from_curr * float4(hit.intersection, 1.0f)).xyz;
                float3 vp = p_hit_prev - uniforms.prev_camera_eye.xyz;
                float z_cam = dot(vp, uniforms.prev_camera_forward.xyz);
                if (z_cam > 1e-4f) {
                    float u_ndc = dot(vp, uniforms.prev_camera_right.xyz) / (z_cam * uniforms.prev_camera_right.w);
                    float v_ndc = dot(vp, uniforms.prev_camera_up.xyz) / (z_cam * uniforms.prev_camera_up.w);
                    int prev_px = int(round(((u_ndc + 1.0f) * 0.5f) * float(prev_w) - 0.5f));
                    int prev_py = int(round(((1.0f - v_ndc) * 0.5f) * float(prev_h) - 0.5f));
                    if (prev_px >= 0 && prev_px < int(prev_w) && prev_py >= 0 && prev_py < int(prev_h)) {
                        local_contrast = computeMichelsonContrast5Tap(int2(prev_px, prev_py), prev_w, prev_h, gbuffer_prev);
                    }
                }
            }
            float q_init = computePerceptualQuality(gid, hit.distance, local_contrast, uniforms);

            uint M_init = min(uniforms.restir_params.y, max(4u, num_lights * 2u));
            uint eff_M = max(2u, uint(round(float(M_init) * q_init)));
            for (uint c = 0u; c < eff_M; ++c) {
                uint li;
                float3 spos, snorm;
                uint is_pt;
                float p_source;
                sampleLightAlias(num_lights, lights, alias_table, rng, li, spos, snorm, is_pt, p_source);
                float3 F = evalUnshadowedGBuffer(gbuf, li, spos, snorm, lights);
                float p_hat = max(0.0f, luminance3(F));
                float w_i = (p_source > 0.0f) ? (p_hat / p_source) : 0.0f;
                updateReservoirSample(R, li, spos, snorm, is_pt, w_i, p_hat, rand01(rng));
            }

            float target_pdf = as_type<float>(R.meta.z);
            float W = 0.0f;
            if (target_pdf > 0.0f && R.sample_pos_wsum.w > 0.0f) {
                W = R.sample_pos_wsum.w / (float(eff_M) * target_pdf);
            }
            R.sample_norm_W.w = W;
            R.meta.y = 1u;

            bool skip_init_vis = (q_init < 0.45f) || (uniforms.gaze_fovea.w > 0.5f && q_init < 0.70f);
            if (!skip_init_vis && uniforms.restir_extra.z > 0.5f && W > 0.0f && R.meta.x != 0xFFFFFFFFu) {
                float3 to_l = R.sample_pos_wsum.xyz - hit.intersection;
                float l_dist = sqrt(max(dot(to_l, to_l), 1e-12f));
                float3 l_dir = to_l / l_dist;
                GpuRay sray = makeRay(hit.intersection + GPU_EPSILON * hit.geo_normal, l_dir);
                if (isShadowHardBlocked(sray, l_dist - GPU_EPSILON, lights[R.meta.x].meta.y, uniforms,
                                        tlas, ift, objects, analytic_object_indices,
                                        analytic_emitter_indices, materials)) {
                    R.sample_pos_wsum.w = 0.0f;
                    R.sample_norm_W.w = 0.0f;
                }
            }
        }
    }

    init_reservoirs[pixel_idx] = R;
}

// ============================================================================
// HPG 2021 ReSTIR Kernel 2: Motion-Vector Temporal Reuse (2-way Balance MIS)
// ============================================================================
kernel void restirTemporalKernel(
    constant GPUUniforms&           uniforms        [[buffer(0)]],
    device const GPUObject*         objects         [[buffer(3)]],
    device const GPULight*          lights          [[buffer(8)]],
    device const GPUGBufferPixel*   gbuffer_curr    [[buffer(15)]],
    device const GPUGBufferPixel*   gbuffer_prev    [[buffer(16)]],
    device const GPUReservoir*      init_reservoirs [[buffer(17)]],
    device const GPUReservoir*      prev_reservoirs [[buffer(18)]],
    device GPUReservoir*            temp_reservoirs [[buffer(19)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint width = uniforms.dims.x;
    uint height = uniforms.dims.y;
    if (gid.x >= width || gid.y >= height) return;

    uint pixel_idx = gid.y * width + gid.x;
    GPUReservoir R_curr = init_reservoirs[pixel_idx];
    GPUGBufferPixel gbuf_c = gbuffer_curr[pixel_idx];

    uint prev_w = uniforms.out_dims.z;
    uint prev_h = uniforms.out_dims.w;
    if (uniforms.restir_extra.y < 0.5f ||
        prev_w == 0u || prev_h == 0u ||
        (gbuf_c.meta.x & GPU_GBUF_FLAG_VALID_OPAQUE) == 0u) {
        temp_reservoirs[pixel_idx] = R_curr;
        return;
    }

    float3 p_curr = gbuf_c.pos_dist.xyz;
    float3 p_prev_expected = (objects[gbuf_c.meta.z].prev_world_from_curr * float4(p_curr, 1.0f)).xyz;
    float3 v = p_prev_expected - uniforms.prev_camera_eye.xyz;
    float z_cam = dot(v, uniforms.prev_camera_forward.xyz);
    if (z_cam <= 1e-4f) {
        temp_reservoirs[pixel_idx] = R_curr;
        return;
    }

    float u_ndc = dot(v, uniforms.prev_camera_right.xyz) / (z_cam * uniforms.prev_camera_right.w);
    float v_ndc = dot(v, uniforms.prev_camera_up.xyz) / (z_cam * uniforms.prev_camera_up.w);
    float px_f = ((u_ndc + 1.0f) * 0.5f) * float(prev_w) - 0.5f;
    float py_f = ((1.0f - v_ndc) * 0.5f) * float(prev_h) - 0.5f;
    int prev_px = int(round(px_f));
    int prev_py = int(round(py_f));

    if (prev_px < 0 || prev_px >= int(prev_w) || prev_py < 0 || prev_py >= int(prev_h)) {
        temp_reservoirs[pixel_idx] = R_curr;
        return;
    }

    uint prev_idx = uint(prev_py) * prev_w + uint(prev_px);
    GPUGBufferPixel gbuf_p = gbuffer_prev[prev_idx];
    if ((gbuf_p.meta.x & GPU_GBUF_FLAG_VALID_OPAQUE) == 0u) {
        temp_reservoirs[pixel_idx] = R_curr;
        return;
    }

    float3 N_c = normalize(gbuf_c.normal_shininess.xyz);
    float3 N_p = normalize(gbuf_p.normal_shininess.xyz);
    if (dot(N_c, N_p) < 0.85f) {
        temp_reservoirs[pixel_idx] = R_curr;
        return;
    }

    float3 p_prev = gbuf_p.pos_dist.xyz;
    float dist_c = max(gbuf_c.pos_dist.w, 1e-3f);
    if (abs(dot(p_prev_expected - p_prev, N_p)) > 0.06f * dist_c) {
        temp_reservoirs[pixel_idx] = R_curr;
        return;
    }

    GPUReservoir R_prev = prev_reservoirs[prev_idx];
    uint M_cap = max(1u, uniforms.restir_params.z);
    uint M_c = max(1u, R_curr.meta.y);
    uint M_p = min(R_prev.meta.y, M_cap);
    if (M_p == 0u) {
        temp_reservoirs[pixel_idx] = R_curr;
        return;
    }

    float phat_c_yc = as_type<float>(R_curr.meta.z);
    float phat_p_yc = (R_curr.sample_norm_W.w > 0.0f && R_curr.meta.x != 0xFFFFFFFFu)
                    ? evaluateTargetPdfGBuffer(gbuf_p, R_curr, lights)
                    : 0.0f;

    float phat_c_yp = (R_prev.sample_norm_W.w > 0.0f && R_prev.meta.x != 0xFFFFFFFFu)
                    ? evaluateTargetPdfGBuffer(gbuf_c, R_prev, lights)
                    : 0.0f;
    float phat_p_yp = as_type<float>(R_prev.meta.z);

    float denom_c = float(M_c) * phat_c_yc + float(M_p) * phat_p_yc;
    float m_c = (denom_c > 0.0f) ? ((float(M_c) * phat_c_yc) / denom_c) : 0.0f;

    float denom_p = float(M_p) * phat_p_yp + float(M_c) * phat_c_yp;
    float m_p = (denom_p > 0.0f) ? ((float(M_p) * phat_p_yp) / denom_p) : 0.0f;

    float w_ris_c = m_c * phat_c_yc * R_curr.sample_norm_W.w;
    float w_ris_p = m_p * phat_c_yp * R_prev.sample_norm_W.w;

    GpuRNG rng = makeRNG(pixel_idx, 0u, uniforms.misc_flags.w * 13u + 7u);
    GPUReservoir R_out = makeEmptyReservoir();
    updateReservoirSample(R_out, R_curr.meta.x, R_curr.sample_pos_wsum.xyz, R_curr.sample_norm_W.xyz,
                          R_curr.meta.w, w_ris_c, phat_c_yc, rand01(rng));
    updateReservoirSample(R_out, R_prev.meta.x, R_prev.sample_pos_wsum.xyz, R_prev.sample_norm_W.xyz,
                          R_prev.meta.w, w_ris_p, phat_c_yp, rand01(rng));

    R_out.meta.y = M_c + M_p;
    float out_target = as_type<float>(R_out.meta.z);
    R_out.sample_norm_W.w = (out_target > 0.0f && R_out.sample_pos_wsum.w > 0.0f)
                          ? (R_out.sample_pos_wsum.w / out_target)
                          : 0.0f;
    temp_reservoirs[pixel_idx] = R_out;
}

// ============================================================================
// HPG 2021 ReSTIR Kernel 3: Spatial Reuse with Exact Pairwise MIS
// ============================================================================
kernel void restirSpatialKernel(
    constant GPUUniforms&         uniforms           [[buffer(0)]],
    device const GPULight*        lights             [[buffer(8)]],
    device const GPUGBufferPixel* gbuffer_curr       [[buffer(15)]],
    device const GPUReservoir*    temp_reservoirs    [[buffer(19)]],
    device GPUReservoir*          spatial_reservoirs [[buffer(20)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint width = uniforms.dims.x;
    uint height = uniforms.dims.y;
    if (gid.x >= width || gid.y >= height) return;

    uint pixel_idx = gid.y * width + gid.x;
    GPUReservoir R_c = temp_reservoirs[pixel_idx];
    GPUGBufferPixel gbuf_c = gbuffer_curr[pixel_idx];

    if ((gbuf_c.meta.x & GPU_GBUF_FLAG_VALID_OPAQUE) == 0u) {
        spatial_reservoirs[pixel_idx] = R_c;
        return;
    }

    GpuRNG rng = makeRNG(pixel_idx, 0u, uniforms.misc_flags.w * 29u + 19u);
    uint max_neighbors = min(uniforms.restir_params.w, 8u);
    if (uniforms.gaze_fovea.z > 0.001f || uniforms.gaze_fovea.w > 0.5f) {
        float local_contrast = (uniforms.gaze_fovea.z > 0.001f)
            ? computeMichelsonContrast5Tap(int2(gid), width, height, gbuffer_curr)
            : 0.0f;
        float q_spat = computePerceptualQuality(gid, gbuf_c.pos_dist.w, local_contrast, uniforms);
        if (uniforms.gaze_fovea.w > 0.5f || q_spat < 0.55f) {
            max_neighbors = min(max_neighbors, 2u);
        }
    }
    float radius = max(1.0f, uniforms.restir_extra.x);

    float3 p_c = gbuf_c.pos_dist.xyz;
    float3 N_c = normalize(gbuf_c.normal_shininess.xyz);
    float dist_c = max(gbuf_c.pos_dist.w, 1e-3f);

    uint valid_indices[8];
    uint k_valid = 0u;
    for (uint i = 0u; i < max_neighbors; ++i) {
        float r = radius * sqrt(rand01(rng));
        float theta = 2.0f * GPU_PI * rand01(rng);
        int nx = int(round(float(gid.x) + r * cos(theta)));
        int ny = int(round(float(gid.y) + r * sin(theta)));
        if (nx < 0 || nx >= int(width) || ny < 0 || ny >= int(height)) continue;
        if (nx == int(gid.x) && ny == int(gid.y)) continue;

        uint n_idx = uint(ny) * width + uint(nx);
        GPUGBufferPixel gbuf_i = gbuffer_curr[n_idx];
        if ((gbuf_i.meta.x & GPU_GBUF_FLAG_VALID_OPAQUE) == 0u) continue;

        float3 N_i = normalize(gbuf_i.normal_shininess.xyz);
        if (dot(N_c, N_i) < 0.90f) continue;

        if (abs(dot(p_c - gbuf_i.pos_dist.xyz, N_c)) > 0.08f * dist_c) continue;

        valid_indices[k_valid++] = n_idx;
    }

    if (k_valid == 0u) {
        spatial_reservoirs[pixel_idx] = R_c;
        return;
    }

    float k_f = float(k_valid);
    float M_c_f = float(max(1u, R_c.meta.y));
    float M_c_prime = M_c_f / k_f;
    float phat_c_yc = as_type<float>(R_c.meta.z);

    float m_c_sum = 0.0f;
    uint total_M = R_c.meta.y;
    GPUReservoir R_out = makeEmptyReservoir();

    for (uint i = 0u; i < k_valid; ++i) {
        uint n_idx = valid_indices[i];
        GPUReservoir R_i = temp_reservoirs[n_idx];
        GPUGBufferPixel gbuf_i = gbuffer_curr[n_idx];
        float M_i_f = float(max(0u, R_i.meta.y));
        total_M += R_i.meta.y;

        if (R_c.sample_norm_W.w > 0.0f && R_c.meta.x != 0xFFFFFFFFu) {
            float phat_i_yc = evaluateTargetPdfGBuffer(gbuf_i, R_c, lights);
            float denom_c = M_c_prime * phat_c_yc + M_i_f * phat_i_yc;
            if (denom_c > 0.0f) {
                m_c_sum += (M_c_prime * phat_c_yc) / denom_c;
            }
        }

        if (R_i.meta.y > 0u && R_i.sample_norm_W.w > 0.0f && R_i.meta.x != 0xFFFFFFFFu) {
            float phat_i_yi = as_type<float>(R_i.meta.z);
            float phat_c_yi = evaluateTargetPdfGBuffer(gbuf_c, R_i, lights);
            float denom_i = M_i_f * phat_i_yi + M_c_prime * phat_c_yi;
            float m_i = (denom_i > 0.0f) ? ((M_i_f * phat_i_yi) / (k_f * denom_i)) : 0.0f;
            float w_ris_i = m_i * phat_c_yi * R_i.sample_norm_W.w;
            updateReservoirSample(R_out, R_i.meta.x, R_i.sample_pos_wsum.xyz, R_i.sample_norm_W.xyz,
                                  R_i.meta.w, w_ris_i, phat_c_yi, rand01(rng));
        }
    }

    float m_c = m_c_sum / k_f;
    float w_ris_c = m_c * phat_c_yc * R_c.sample_norm_W.w;
    updateReservoirSample(R_out, R_c.meta.x, R_c.sample_pos_wsum.xyz, R_c.sample_norm_W.xyz,
                          R_c.meta.w, w_ris_c, phat_c_yc, rand01(rng));

    R_out.meta.y = min(total_M, 30u);
    float out_target = as_type<float>(R_out.meta.z);
    R_out.sample_norm_W.w = (out_target > 0.0f && R_out.sample_pos_wsum.w > 0.0f)
                          ? (R_out.sample_pos_wsum.w / out_target)
                          : 0.0f;
    spatial_reservoirs[pixel_idx] = R_out;
}

// ============================================================================
// 2-Queue Material-Physics Wavefront Helpers (Glossy vs Dielectric Rays)
// ============================================================================
inline void accumulateWfRgb(device atomic_uint* wf_pixel_rgb, uint pixel_idx, float3 c) {
    if (!all(isfinite(c))) return;
    c = clamp(c, float3(0.0f), float3(30.0f));
    if (c.x <= 0.0f && c.y <= 0.0f && c.z <= 0.0f) return;
    uint base = pixel_idx * 4u;
    uint rx = uint(c.x * 65536.0f + 0.5f);
    uint ry = uint(c.y * 65536.0f + 0.5f);
    uint rz = uint(c.z * 65536.0f + 0.5f);
    if (rx > 0u) atomic_fetch_add_explicit(&wf_pixel_rgb[base + 0u], rx, memory_order_relaxed);
    if (ry > 0u) atomic_fetch_add_explicit(&wf_pixel_rgb[base + 1u], ry, memory_order_relaxed);
    if (rz > 0u) atomic_fetch_add_explicit(&wf_pixel_rgb[base + 2u], rz, memory_order_relaxed);
}

inline void pushWfRay(device atomic_uint* counter,
                      device GPUWavefrontRay* queue,
                      uint max_cap,
                      float3 origin,
                      float3 dir,
                      float3 throughput,
                      uint pixel_idx,
                      uint branch_tag,
                      uint max_bounces) {
    if (max(throughput.x, max(throughput.y, throughput.z)) < 1e-4f) return;
    uint slot = atomic_fetch_add_explicit(counter, 1u, memory_order_relaxed);
    if (slot >= max_cap) return;
    GPUWavefrontRay r;
    r.origin_px = float4(origin, as_type<float>(pixel_idx));
    r.dir_tag = float4(dir, as_type<float>(branch_tag));
    r.tp_pad = float4(throughput, as_type<float>(max_bounces));
    queue[slot] = r;
}

// ============================================================================
// Wavefront ReSTIR Kernel 4A: Direct Shading + 2-Queue Glossy / Glass Split
// wf_counters: [0]=glossy_cnt, [1]=glass_ray_cnt, [2]=glass_px_cnt, [3]=pad
// ============================================================================
kernel void restirDirectShadeKernel(
    texture2d<float, access::write>        raw_hdr_tex             [[texture(0)]],
    texture2d<float, access::sample>       caustic_tex             [[texture(3)]],
    constant GPUUniforms&                  uniforms                [[buffer(0)]],
    instance_acceleration_structure        tlas                    [[buffer(1)]],
    device const uint*                     instance_to_obj         [[buffer(2)]],
    device const GPUObject*                objects                 [[buffer(3)]],
    device const uint*                     analytic_object_indices [[buffer(4)]],
    device const GPUMaterial*              materials               [[buffer(7)]],
    device const GPULight*                 lights                  [[buffer(8)]],
    device const uint*                     analytic_glass_indices  [[buffer(10)]],
    device const GPUMeshMedium*            mesh_media              [[buffer(11)]],
    device const GPUBlobMedium*            blob_media              [[buffer(12)]],
    device const GPUBlob*                  blobs                   [[buffer(13)]],
    device const GPUGBufferPixel*          gbuffer_curr            [[buffer(15)]],
    device const GPUReservoir*             init_reservoirs         [[buffer(17)]],
    device const GPUReservoir*             temp_reservoirs         [[buffer(19)]],
    device const GPUReservoir*             spatial_reservoirs      [[buffer(20)]],
    device atomic_uint*                    wf_counters             [[buffer(21)]],
    device uint*                           glossy_queue            [[buffer(22)]],
    device uint*                           glass_pixel_list        [[buffer(23)]],
    device uint*                           wf_pixel_rgb            [[buffer(24)]],
    device GPUWavefrontRay*                glass_ray_queue         [[buffer(25)]],
    intersection_function_table<triangle_data, instancing> ift          [[buffer(27)]],
    device const uint*                     analytic_emitter_indices [[buffer(28)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint width = uniforms.dims.x;
    uint height = uniforms.dims.y;
    if (gid.x >= width || gid.y >= height) return;

    uint n_px = width * height;
    uint max_glass_ray_cap = n_px * 2u;
    uint pixel_idx = gid.y * width + gid.x;
    GPUGBufferPixel gbuf = gbuffer_curr[pixel_idx];
    uint flags = gbuf.meta.x;
    float3 vol_trans = gbuf.vol_transmittance.xyz;

    if ((flags & GPU_GBUF_FLAG_HIT) == 0u || (flags & GPU_GBUF_FLAG_PURE_EMISSIVE) != 0u) {
        float3 col = clamp(vol_trans * gbuf.emission_flags.xyz, float3(0.0f), float3(30.0f));
        raw_hdr_tex.write(float4(col, 1.0f), gid);
        return;
    }

    int max_depth = int(uniforms.counts.w);

    if ((flags & GPU_GBUF_FLAG_DIELECTRIC) != 0u) {
        float3 col = clamp(vol_trans * gbuf.emission_flags.xyz, float3(0.0f), float3(30.0f));
        raw_hdr_tex.write(float4(col, 1.0f), gid);
        if (max_depth >= 1) {
            float q_glass = 1.0f;
            uint eff_depth = computePerceptualMaxDepth(
                gid, width, height, gbuf.pos_dist.w, true, max_depth, gbuffer_curr, uniforms, q_glass
            );

            uint gp = atomic_fetch_add_explicit(&wf_counters[2], 1u, memory_order_relaxed);
            if (gp < n_px) {
                glass_pixel_list[gp] = pixel_idx;
            }
            uint rgb_base = pixel_idx * 4u;
            wf_pixel_rgb[rgb_base + 0u] = 0u;
            wf_pixel_rgb[rgb_base + 1u] = 0u;
            wf_pixel_rgb[rgb_base + 2u] = 0u;

            device const GPUMaterial& mat = materials[gbuf.meta.y];
            bool front_face = (flags & GPU_GBUF_FLAG_FRONT_FACE) != 0u;
            float3 beer = front_face ? float3(1.0f) : exp(-mat.absorption_ior.xyz * gbuf.pos_dist.w);
            float3 throughput = vol_trans * beer;

            float ior = gbuf.ks_ior.w;
            float eta = front_face ? (1.0f / ior) : ior;
            float3 N = normalize(gbuf.normal_shininess.xyz);
            float3 I = normalize(gbuf.ray_dir_vol.xyz);
            float3 geo_n = gbuf.geo_norm_refl.xyz;
            float3 hit_pos = gbuf.pos_dist.xyz;

            float cos_i = clamp(dot(-I, N), 0.0f, 1.0f);
            float sin2_t = eta * eta * (1.0f - cos_i * cos_i);

            float3 R_dir = normalize(reflect(I, N));
            if (dot(R_dir, geo_n) <= 0.0f) {
                R_dir = normalize(R_dir - 2.0f * dot(R_dir, geo_n) * geo_n);
            }
            float3 refl_origin = hit_pos + GPU_EPSILON * geo_n;

            if (sin2_t >= 1.0f) {
                pushWfRay(&wf_counters[1], glass_ray_queue, max_glass_ray_cap,
                          refl_origin, R_dir, throughput, pixel_idx, 1u, eff_depth);
            } else {
                float r0 = (1.0f - ior) / (1.0f + ior);
                r0 = r0 * r0;
                float cos_t = sqrt(max(0.0f, 1.0f - sin2_t));
                float cos_x = front_face ? cos_i : cos_t;
                float omc = 1.0f - cos_x;
                float omc5 = omc * omc * omc * omc * omc;
                float F = r0 + (1.0f - r0) * omc5;

                float3 T_dir = normalize(eta * I + (eta * cos_i - cos_t) * N);
                float3 refr_origin = hit_pos - GPU_EPSILON * geo_n;

                pushWfRay(&wf_counters[1], glass_ray_queue, max_glass_ray_cap,
                          refl_origin, R_dir, throughput * F, pixel_idx, 1u, eff_depth);
                pushWfRay(&wf_counters[1], glass_ray_queue, max_glass_ray_cap,
                          refr_origin, T_dir, throughput * (1.0f - F), pixel_idx, 2u, eff_depth);
            }
        }
        return;
    }

    uint restir_mode = uniforms.restir_params.x;
    GPUReservoir R;
    if (restir_mode == GPU_RESTIR_FULL) {
        R = spatial_reservoirs[pixel_idx];
    } else if (restir_mode == GPU_RESTIR_TEMPORAL) {
        R = temp_reservoirs[pixel_idx];
    } else {
        R = init_reservoirs[pixel_idx];
    }

    float3 kd = gbuf.kd_rough.xyz;
    float3 amb_base = ((flags & GPU_GBUF_FLAG_CUSTOM_AMB) != 0u)
                    ? materials[gbuf.meta.y].ambient_shininess.xyz
                    : kd;
    float3 direct = uniforms.ambient_env.xyz * amb_base;

    if (R.meta.x != 0xFFFFFFFFu && R.sample_norm_W.w > 0.0f) {
        float3 hit_pos = gbuf.pos_dist.xyz;
        float3 geo_n = gbuf.geo_norm_refl.xyz;
        float3 to_l = R.sample_pos_wsum.xyz - hit_pos;
        float l_dist = sqrt(max(dot(to_l, to_l), 1e-12f));
        float3 l_dir = to_l / l_dist;

        float3 F = evalUnshadowedGBuffer(gbuf, R.meta.x, R.sample_pos_wsum.xyz, R.sample_norm_W.xyz, lights);
        if (max(F.x, max(F.y, F.z)) > 0.0f) {
            GpuRay sray = makeRay(hit_pos + GPU_EPSILON * geo_n, l_dir);
            float3 vis = shadowTransmittance(sray, l_dist, lights[R.meta.x].meta.y, uniforms,
                                             tlas, ift, instance_to_obj, objects, analytic_object_indices,
                                             analytic_emitter_indices, materials, analytic_glass_indices,
                                             mesh_media, blob_media, blobs);
            direct += vis * F * R.sample_norm_W.w;
        }
    }

    if (uniforms.misc_flags.x != 0u) {
        float3 caustic_irr = estimateCausticIrradianceHW(gbuf.pos_dist.xyz, gbuf.geo_norm_refl.xyz,
                                                         uniforms, caustic_tex);
        direct += (kd / GPU_PI) * caustic_irr;
    }

    float3 emission = gbuf.emission_flags.xyz;
    float reflectivity = gbuf.geo_norm_refl.w;

    float3 col;
    if (reflectivity > 0.0f && max_depth >= 1) {
        float q_glossy = 1.0f;
        uint eff_depth = computePerceptualMaxDepth(
            gid, width, height, gbuf.pos_dist.w, false, max_depth, gbuffer_curr, uniforms, q_glossy
        );
        bool skip_glossy = ((uniforms.gaze_fovea.w > 0.5f || q_glossy < 0.38f) && reflectivity < 0.22f);
        if (skip_glossy) {
            col = vol_trans * (emission + direct);
        } else {
            col = vol_trans * (emission + (1.0f - reflectivity) * direct);
            uint g_idx = atomic_fetch_add_explicit(&wf_counters[0], 1u, memory_order_relaxed);
            if (g_idx < n_px) {
                glossy_queue[g_idx] = (pixel_idx & 0x0FFFFFFFu) | ((eff_depth & 0xFu) << 28u);
            }
        }
    } else if (reflectivity > 0.0f) {
        col = vol_trans * (emission + (1.0f - reflectivity) * direct);
    } else {
        col = vol_trans * (emission + direct);
    }

    if (!all(isfinite(col))) col = float3(0.0f);
    raw_hdr_tex.write(float4(clamp(col, float3(0.0f), float3(30.0f)), 1.0f), gid);
}

// ============================================================================
// Wavefront Kernel 4B: Build Indirect Dispatch Args (1 thread)
// ============================================================================
kernel void wfBuildIndirectArgsKernel(
    constant GPUUniforms& uniforms         [[buffer(0)]],
    device uint*          wf_counters      [[buffer(21)]],
    device uint*          wf_indirect_args [[buffer(26)]],
    uint tid [[thread_position_in_grid]]
) {
    if (tid != 0u) return;

    uint n_px = uniforms.dims.x * uniforms.dims.y;
    uint n_glossy = min(wf_counters[0], n_px);
    uint n_glass_rays = min(wf_counters[1], n_px * 2u);
    uint n_glass_px = min(wf_counters[2], n_px);

    wf_counters[0] = n_glossy;
    wf_counters[1] = n_glass_rays;
    wf_counters[2] = n_glass_px;

    wf_indirect_args[0] = (n_glossy + 63u) / 64u;
    wf_indirect_args[1] = 1u;
    wf_indirect_args[2] = 1u;
    wf_indirect_args[3] = 0u;

    wf_indirect_args[4] = (n_glass_rays + 63u) / 64u;
    wf_indirect_args[5] = 1u;
    wf_indirect_args[6] = 1u;
    wf_indirect_args[7] = 0u;

    wf_indirect_args[8] = (n_glass_px + 63u) / 64u;
    wf_indirect_args[9] = 1u;
    wf_indirect_args[10] = 1u;
    wf_indirect_args[11] = 0u;
}

// ============================================================================
// Stackless Glossy Bounce Loop (NO RayBranch[4] stack!)
// ============================================================================
inline float3 traceGlossyBounceLoop(GpuRay cur_ray,
                                   float3 throughput,
                                   int max_depth,
                                   int light_sample_mode,
                                   thread GpuRNG& rng,
                                   constant GPUUniforms& uniforms,
                                   instance_acceleration_structure tlas,
                                   intersection_function_table<triangle_data, instancing> ift,
                                   device const uint* instance_to_obj,
                                   device const GPUObject* objects,
                                   device const uint* analytic_object_indices,
                                   device const uint* analytic_emitter_indices,
                                   device const GPUTriShading* tri_shading,
                                   device const GPUVertex* vertices,
                                   device const GPUMaterial* materials,
                                   texture2d_array<float, access::sample> scene_tex_array,
                                   texture2d<float, access::sample> env_tex,
                                   texture2d<float, access::sample> caustic_tex,
                                   device const GPULight* lights,
                                   device const GPUAliasEntry* alias_table,
                                   device const uint* analytic_glass_indices,
                                   device const GPUMeshMedium* mesh_media,
                                   device const GPUBlobMedium* blob_media,
                                   device const GPUBlob* blobs,
                                   device const GPUPerlinTable* perlin_tables) {
    float3 total_radiance = float3(0.0f);

    for (int bounce = 1; bounce <= max_depth; ++bounce) {
        if (max(throughput.x, max(throughput.y, throughput.z)) < 0.01f) {
            break;
        }

        GpuHit hit = sceneIntersect(cur_ray, GPU_EPSILON, GPU_INF, uniforms,
                                    tlas, ift, instance_to_obj, objects, analytic_object_indices,
                                    tri_shading, vertices, materials, scene_tex_array);

        float vol_dist = hit.hit ? hit.distance : GPU_INF;
        float3 vol_trans = evaluateVolumesTransmittance(cur_ray, vol_dist, uniforms,
                                                        tlas, instance_to_obj, objects,
                                                        mesh_media, blob_media, blobs);
        throughput *= vol_trans;

        if (!hit.hit) {
            float3 bg = sampleEnvironmentMapHW(cur_ray.direction, uniforms, env_tex);
            total_radiance += throughput * bg;
            break;
        }

        device const GPUMaterial& mat = materials[hit.material_id];
        float3 emission = mat.emission_nstr.xyz;
        float3 kd = mat.diffuse_refl.xyz;
        float3 ks = mat.specular_rough.xyz;
        float shininess = mat.ambient_shininess.w;
        float reflectivity = mat.diffuse_refl.w;
        float roughness = mat.specular_rough.w;
        float3 shading_n = hit.shading_normal;

        int alb_tex_id = mat.tex_ids.x;
        if (alb_tex_id >= 0) {
            kd *= sampleImageTextureHW(alb_tex_id, hit.uv * mat.uv_scale_pad.xy, scene_tex_array);
        }

        if (mat.proc_params.x != GPU_PROC_NONE) {
            evaluateProceduralMaterial(mat, perlin_tables, hit.local_point, hit.geo_normal,
                                       objects[hit.object_id].normal_matrix,
                                       kd, ks, shininess, shading_n);
        }

        if (mat.tex_ids.z != 0) {
            float3 beer = hit.front_face ? float3(1.0f) : exp(-mat.absorption_ior.xyz * hit.distance);
            total_radiance += throughput * emission;
            throughput *= beer;
            if (bounce >= max_depth) break;

            float ior = mat.absorption_ior.w;
            float eta = hit.front_face ? (1.0f / ior) : ior;
            float3 N = normalize(shading_n);
            float3 I = normalize(cur_ray.direction);
            float cos_i = clamp(dot(-I, N), 0.0f, 1.0f);
            float sin2_t = eta * eta * (1.0f - cos_i * cos_i);

            float3 R_dir = normalize(reflect(I, N));
            if (dot(R_dir, hit.geo_normal) <= 0.0f) {
                R_dir = normalize(R_dir - 2.0f * dot(R_dir, hit.geo_normal) * hit.geo_normal);
            }
            float3 refl_origin = hit.intersection + GPU_EPSILON * hit.geo_normal;

            if (sin2_t >= 1.0f) {
                cur_ray = makeRay(refl_origin, R_dir);
                continue;
            }

            float r0 = (1.0f - ior) / (1.0f + ior);
            r0 = r0 * r0;
            float cos_t = sqrt(max(0.0f, 1.0f - sin2_t));
            float cos_x = hit.front_face ? cos_i : cos_t;
            float omc = 1.0f - cos_x;
            float omc5 = omc * omc * omc * omc * omc;
            float F = r0 + (1.0f - r0) * omc5;

            float3 T_dir = normalize(eta * I + (eta * cos_i - cos_t) * N);
            float3 refr_origin = hit.intersection - GPU_EPSILON * hit.geo_normal;

            if (rand01(rng) < F) {
                cur_ray = makeRay(refl_origin, R_dir);
            } else {
                cur_ray = makeRay(refr_origin, T_dir);
            }
            continue;
        }

        if (dot(emission, emission) > 0.0f &&
            dot(kd, kd) < 1e-6f &&
            dot(ks, ks) < 1e-6f &&
            reflectivity <= 0.0f) {
            total_radiance += throughput * emission;
            break;
        }

        float3 N = normalize(shading_n);
        float3 V = normalize(-cur_ray.direction);
        float3 mat_amb = mat.ambient_shininess.xyz;
        bool has_custom_amb = (dot(mat_amb, mat_amb) > 0.0f) && (alb_tex_id < 0) && (mat.proc_params.x == GPU_PROC_NONE);
        float3 amb_base = has_custom_amb ? mat_amb : kd;

        float3 direct = evalDirectForHit(hit.intersection, N, hit.geo_normal, V, kd, ks, shininess, amb_base,
                                         light_sample_mode, rng, uniforms,
                                         tlas, ift, instance_to_obj, objects, analytic_object_indices,
                                         analytic_emitter_indices, materials, caustic_tex, lights, alias_table,
                                         analytic_glass_indices, mesh_media, blob_media, blobs);

        if (reflectivity > 0.0f && bounce < max_depth) {
            total_radiance += throughput * (emission + (1.0f - reflectivity) * direct);
            throughput *= reflectivity;

            float3 R_dir = normalize(reflect(-V, N));
            if (roughness > 0.0f) {
                R_dir = randomInCone(R_dir, roughness, rng);
            }
            if (dot(R_dir, hit.geo_normal) <= 0.0f) {
                R_dir = normalize(R_dir - 2.0f * dot(R_dir, hit.geo_normal) * hit.geo_normal);
            }
            cur_ray = makeRay(hit.intersection + GPU_EPSILON * hit.geo_normal, R_dir);
            continue;
        } else if (reflectivity > 0.0f) {
            total_radiance += throughput * (emission + (1.0f - reflectivity) * direct);
            break;
        } else {
            total_radiance += throughput * (emission + direct);
            break;
        }
    }

    return total_radiance;
}

// ============================================================================
// Dielectric Ray Loop (Zero Array Stack - Scalar 1-Branch Register Backup)
// ============================================================================
inline float3 traceGlassRayLoop(GpuRay primary_ray,
                                float3 init_throughput,
                                int ray_max_bounces,
                                int light_sample_mode,
                                thread GpuRNG& rng,
                                constant GPUUniforms& uniforms,
                                instance_acceleration_structure tlas,
                                intersection_function_table<triangle_data, instancing> ift,
                                device const uint* instance_to_obj,
                                device const GPUObject* objects,
                                device const uint* analytic_object_indices,
                                device const uint* analytic_emitter_indices,
                                device const GPUTriShading* tri_shading,
                                device const GPUVertex* vertices,
                                device const GPUMaterial* materials,
                                texture2d_array<float, access::sample> scene_tex_array,
                                texture2d<float, access::sample> env_tex,
                                texture2d<float, access::sample> caustic_tex,
                                device const GPULight* lights,
                                device const GPUAliasEntry* alias_table,
                                device const uint* analytic_glass_indices,
                                device const GPUMeshMedium* mesh_media,
                                device const GPUBlobMedium* blob_media,
                                device const GPUBlob* blobs,
                                device const GPUPerlinTable* perlin_tables) {
    float3 total_radiance = float3(0.0f);
    int max_depth = ray_max_bounces;

    bool has_br = false;
    float3 br_origin = float3(0.0f);
    float3 br_dir = float3(0.0f);
    float3 br_tp = float3(0.0f);
    int br_depth = 1;

    GpuRay cur_ray = primary_ray;
    float3 throughput = init_throughput;
    int cur_depth = 1;

    for (;;) {
        for (int bounce = cur_depth; bounce <= max_depth; ++bounce) {
            if (max(throughput.x, max(throughput.y, throughput.z)) < 0.005f) {
                break;
            }

            GpuHit hit = sceneIntersect(cur_ray, GPU_EPSILON, GPU_INF, uniforms,
                                        tlas, ift, instance_to_obj, objects, analytic_object_indices,
                                        tri_shading, vertices, materials, scene_tex_array);

            float vol_dist = hit.hit ? hit.distance : GPU_INF;
            float3 vol_trans = evaluateVolumesTransmittance(cur_ray, vol_dist, uniforms,
                                                            tlas, instance_to_obj, objects,
                                                            mesh_media, blob_media, blobs);
            throughput *= vol_trans;

            if (!hit.hit) {
                float3 bg = sampleEnvironmentMapHW(cur_ray.direction, uniforms, env_tex);
                total_radiance += throughput * bg;
                break;
            }

            device const GPUMaterial& mat = materials[hit.material_id];
            float3 emission = mat.emission_nstr.xyz;
            float3 kd = mat.diffuse_refl.xyz;
            float3 ks = mat.specular_rough.xyz;
            float shininess = mat.ambient_shininess.w;
            float reflectivity = mat.diffuse_refl.w;
            float roughness = mat.specular_rough.w;
            float3 shading_n = hit.shading_normal;

            int alb_tex_id = mat.tex_ids.x;
            if (alb_tex_id >= 0) {
                kd *= sampleImageTextureHW(alb_tex_id, hit.uv * mat.uv_scale_pad.xy, scene_tex_array);
            }

            if (mat.proc_params.x != GPU_PROC_NONE) {
                evaluateProceduralMaterial(mat, perlin_tables, hit.local_point, hit.geo_normal,
                                           objects[hit.object_id].normal_matrix,
                                           kd, ks, shininess, shading_n);
            }

            if (mat.tex_ids.z != 0) {
                float3 beer = hit.front_face ? float3(1.0f) : exp(-mat.absorption_ior.xyz * hit.distance);
                total_radiance += throughput * emission;
                throughput *= beer;
                if (bounce >= max_depth) break;

                float ior = mat.absorption_ior.w;
                float eta = hit.front_face ? (1.0f / ior) : ior;
                float3 N = normalize(shading_n);
                float3 I = normalize(cur_ray.direction);
                float cos_i = clamp(dot(-I, N), 0.0f, 1.0f);
                float sin2_t = eta * eta * (1.0f - cos_i * cos_i);

                float3 R_dir = normalize(reflect(I, N));
                if (dot(R_dir, hit.geo_normal) <= 0.0f) {
                    R_dir = normalize(R_dir - 2.0f * dot(R_dir, hit.geo_normal) * hit.geo_normal);
                }
                float3 refl_origin = hit.intersection + GPU_EPSILON * hit.geo_normal;

                if (sin2_t >= 1.0f) {
                    cur_ray = makeRay(refl_origin, R_dir);
                    continue;
                }

                float r0 = (1.0f - ior) / (1.0f + ior);
                r0 = r0 * r0;
                float cos_t = sqrt(max(0.0f, 1.0f - sin2_t));
                float cos_x = hit.front_face ? cos_i : cos_t;
                float omc = 1.0f - cos_x;
                float omc5 = omc * omc * omc * omc * omc;
                float F = r0 + (1.0f - r0) * omc5;

                float3 T_dir = normalize(eta * I + (eta * cos_i - cos_t) * N);
                float3 refr_origin = hit.intersection - GPU_EPSILON * hit.geo_normal;

                float3 tp_r = throughput * F;
                float3 tp_t = throughput * (1.0f - F);
                float max_r = max(tp_r.x, max(tp_r.y, tp_r.z));
                float max_t = max(tp_t.x, max(tp_t.y, tp_t.z));

                if (bounce == 1 && !has_br && 1 < max_depth && max_r >= 0.015f && max_t >= 0.015f) {
                    has_br = true;
                    br_origin = refl_origin;
                    br_dir = R_dir;
                    br_tp = tp_r;
                    br_depth = 2;

                    throughput = tp_t;
                    cur_ray = makeRay(refr_origin, T_dir);
                    continue;
                } else {
                    if (rand01(rng) < F) {
                        cur_ray = makeRay(refl_origin, R_dir);
                    } else {
                        cur_ray = makeRay(refr_origin, T_dir);
                    }
                    continue;
                }
            }

            if (dot(emission, emission) > 0.0f &&
                dot(kd, kd) < 1e-6f &&
                dot(ks, ks) < 1e-6f &&
                reflectivity <= 0.0f) {
                total_radiance += throughput * emission;
                break;
            }

            float3 N = normalize(shading_n);
            float3 V = normalize(-cur_ray.direction);
            float3 mat_amb = mat.ambient_shininess.xyz;
            bool has_custom_amb = (dot(mat_amb, mat_amb) > 0.0f) && (alb_tex_id < 0) && (mat.proc_params.x == GPU_PROC_NONE);
            float3 amb_base = has_custom_amb ? mat_amb : kd;

            float3 direct = evalDirectForHit(hit.intersection, N, hit.geo_normal, V, kd, ks, shininess, amb_base,
                                             light_sample_mode, rng, uniforms,
                                             tlas, ift, instance_to_obj, objects, analytic_object_indices,
                                             analytic_emitter_indices, materials, caustic_tex, lights, alias_table,
                                             analytic_glass_indices, mesh_media, blob_media, blobs);

            if (reflectivity > 0.0f && bounce < max_depth) {
                total_radiance += throughput * (emission + (1.0f - reflectivity) * direct);
                throughput *= reflectivity;

                float3 R_dir = normalize(reflect(-V, N));
                if (roughness > 0.0f) {
                    R_dir = randomInCone(R_dir, roughness, rng);
                }
                if (dot(R_dir, hit.geo_normal) <= 0.0f) {
                    R_dir = normalize(R_dir - 2.0f * dot(R_dir, hit.geo_normal) * hit.geo_normal);
                }
                cur_ray = makeRay(hit.intersection + GPU_EPSILON * hit.geo_normal, R_dir);
                continue;
            } else if (reflectivity > 0.0f) {
                total_radiance += throughput * (emission + (1.0f - reflectivity) * direct);
                break;
            } else {
                total_radiance += throughput * (emission + direct);
                break;
            }
        }

        if (!has_br) break;
        cur_ray = makeRay(br_origin, br_dir);
        throughput = br_tp;
        cur_depth = br_depth;
        has_br = false;
    }

    return total_radiance;
}

// ============================================================================
// Wavefront Kernel 4C-1: Glossy Specular Bounce Kernel (Zero Atomics)
// ============================================================================
kernel void wavefrontGlossyKernel(
    texture2d<float, access::read_write>   raw_hdr_tex             [[texture(0)]],
    texture2d_array<float, access::sample> scene_tex_array         [[texture(1)]],
    texture2d<float, access::sample>       env_tex                 [[texture(2)]],
    texture2d<float, access::sample>       caustic_tex             [[texture(3)]],
    constant GPUUniforms&                  uniforms                [[buffer(0)]],
    instance_acceleration_structure        tlas                    [[buffer(1)]],
    device const uint*                     instance_to_obj         [[buffer(2)]],
    device const GPUObject*                objects                 [[buffer(3)]],
    device const uint*                     analytic_object_indices [[buffer(4)]],
    device const GPUTriShading*            tri_shading             [[buffer(5)]],
    device const GPUVertex*                vertices                [[buffer(6)]],
    device const GPUMaterial*              materials               [[buffer(7)]],
    device const GPULight*                 lights                  [[buffer(8)]],
    device const GPUAliasEntry*            alias_table             [[buffer(9)]],
    device const uint*                     analytic_glass_indices  [[buffer(10)]],
    device const GPUMeshMedium*            mesh_media              [[buffer(11)]],
    device const GPUBlobMedium*            blob_media              [[buffer(12)]],
    device const GPUBlob*                  blobs                   [[buffer(13)]],
    device const GPUPerlinTable*           perlin_tables           [[buffer(14)]],
    device const GPUGBufferPixel*          gbuffer_curr            [[buffer(15)]],
    device const uint*                     wf_counters             [[buffer(21)]],
    device const uint*                     glossy_queue            [[buffer(22)]],
    intersection_function_table<triangle_data, instancing> ift          [[buffer(27)]],
    device const uint*                     analytic_emitter_indices [[buffer(28)]],
    uint tid [[thread_position_in_grid]]
) {
    uint count = wf_counters[0];
    if (tid >= count) return;

    uint raw_entry = glossy_queue[tid];
    uint pixel_idx = raw_entry & 0x0FFFFFFFu;
    int ray_max_depth = max(1, int((raw_entry >> 28u) & 0xFu));
    uint width = uniforms.dims.x;
    uint2 gid = uint2(pixel_idx % width, pixel_idx / width);

    GPUGBufferPixel gbuf = gbuffer_curr[pixel_idx];
    float3 vol_trans = gbuf.vol_transmittance.xyz;
    float reflectivity = gbuf.geo_norm_refl.w;
    float roughness = gbuf.kd_rough.w;

    float3 N = normalize(gbuf.normal_shininess.xyz);
    float3 V = normalize(-gbuf.ray_dir_vol.xyz);
    float3 geo_n = gbuf.geo_norm_refl.xyz;

    GpuRNG rng = makeRNG(pixel_idx, 0u, uniforms.misc_flags.w * 53u + 41u);
    float3 R_dir = normalize(reflect(-V, N));
    if (roughness > 0.0f) {
        R_dir = randomInCone(R_dir, roughness, rng);
    }
    if (dot(R_dir, geo_n) <= 0.0f) {
        R_dir = normalize(R_dir - 2.0f * dot(R_dir, geo_n) * geo_n);
    }

    uint restir_mode = uniforms.restir_params.x;
    uint num_lights = uniforms.counts.z;
    int sec_light_mode = (restir_mode == GPU_RESTIR_NAIVE1) ? 1 : ((num_lights > 4u) ? 2 : 0);

    GpuRay refl_ray = makeRay(gbuf.pos_dist.xyz + GPU_EPSILON * geo_n, R_dir);
    float3 sec_radiance = traceGlossyBounceLoop(
        refl_ray, vol_trans * reflectivity, ray_max_depth, sec_light_mode, rng, uniforms,
        tlas, ift, instance_to_obj, objects, analytic_object_indices,
        analytic_emitter_indices, tri_shading, vertices, materials, scene_tex_array, env_tex, caustic_tex,
        lights, alias_table, analytic_glass_indices, mesh_media, blob_media, blobs, perlin_tables
    );

    if (!all(isfinite(sec_radiance))) sec_radiance = float3(0.0f);
    float3 base_col = raw_hdr_tex.read(gid).xyz;
    float3 total = clamp(base_col + sec_radiance, float3(0.0f), float3(30.0f));
    raw_hdr_tex.write(float4(total, 1.0f), gid);
}

// ============================================================================
// Wavefront Kernel 4C-2: Independent Dielectric R / T Ray Queue Kernel
// ============================================================================
kernel void wavefrontGlassKernel(
    texture2d_array<float, access::sample> scene_tex_array         [[texture(1)]],
    texture2d<float, access::sample>       env_tex                 [[texture(2)]],
    texture2d<float, access::sample>       caustic_tex             [[texture(3)]],
    constant GPUUniforms&                  uniforms                [[buffer(0)]],
    instance_acceleration_structure        tlas                    [[buffer(1)]],
    device const uint*                     instance_to_obj         [[buffer(2)]],
    device const GPUObject*                objects                 [[buffer(3)]],
    device const uint*                     analytic_object_indices [[buffer(4)]],
    device const GPUTriShading*            tri_shading             [[buffer(5)]],
    device const GPUVertex*                vertices                [[buffer(6)]],
    device const GPUMaterial*              materials               [[buffer(7)]],
    device const GPULight*                 lights                  [[buffer(8)]],
    device const GPUAliasEntry*            alias_table             [[buffer(9)]],
    device const uint*                     analytic_glass_indices  [[buffer(10)]],
    device const GPUMeshMedium*            mesh_media              [[buffer(11)]],
    device const GPUBlobMedium*            blob_media              [[buffer(12)]],
    device const GPUBlob*                  blobs                   [[buffer(13)]],
    device const GPUPerlinTable*           perlin_tables           [[buffer(14)]],
    device const uint*                     wf_counters             [[buffer(21)]],
    device atomic_uint*                    wf_pixel_rgb            [[buffer(24)]],
    device const GPUWavefrontRay*          glass_ray_queue         [[buffer(25)]],
    intersection_function_table<triangle_data, instancing> ift          [[buffer(27)]],
    device const uint*                     analytic_emitter_indices [[buffer(28)]],
    uint tid [[thread_position_in_grid]]
) {
    uint count = wf_counters[1];
    if (tid >= count) return;

    GPUWavefrontRay wf_ray = glass_ray_queue[tid];
    uint pixel_idx = as_type<uint>(wf_ray.origin_px.w);
    uint branch_tag = as_type<uint>(wf_ray.dir_tag.w);

    GpuRay cur_ray = makeRay(wf_ray.origin_px.xyz, wf_ray.dir_tag.xyz);
    float3 init_tp = wf_ray.tp_pad.xyz;
    int ray_max_bounces = max(1, int(as_type<uint>(wf_ray.tp_pad.w)));

    uint restir_mode = uniforms.restir_params.x;
    uint num_lights = uniforms.counts.z;
    int sec_light_mode = (restir_mode == GPU_RESTIR_NAIVE1) ? 1 : ((num_lights > 4u) ? 2 : 0);

    GpuRNG rng = makeRNG(pixel_idx, branch_tag, uniforms.misc_flags.w * 53u + 41u);
    float3 sec_radiance = traceGlassRayLoop(
        cur_ray, init_tp, ray_max_bounces, sec_light_mode, rng, uniforms,
        tlas, ift, instance_to_obj, objects, analytic_object_indices,
        analytic_emitter_indices, tri_shading, vertices, materials, scene_tex_array, env_tex, caustic_tex,
        lights, alias_table, analytic_glass_indices, mesh_media, blob_media, blobs, perlin_tables
    );

    accumulateWfRgb(wf_pixel_rgb, pixel_idx, sec_radiance);
}

// ============================================================================
// Wavefront Kernel 4D: Resolve Glass Q16.16 Accumulated RGB into raw_hdr_tex
// ============================================================================
kernel void wfResolveGlassKernel(
    texture2d<float, access::read_write> raw_hdr_tex      [[texture(0)]],
    constant GPUUniforms&                uniforms         [[buffer(0)]],
    device const uint*                   wf_counters      [[buffer(21)]],
    device const uint*                   glass_pixel_list [[buffer(23)]],
    device const uint*                   wf_pixel_rgb     [[buffer(24)]],
    uint tid [[thread_position_in_grid]]
) {
    uint count = wf_counters[2];
    if (tid >= count) return;

    uint pixel_idx = glass_pixel_list[tid];
    uint width = uniforms.dims.x;
    uint2 gid = uint2(pixel_idx % width, pixel_idx / width);

    uint base = pixel_idx * 4u;
    float3 sec_radiance = float3(
        float(wf_pixel_rgb[base + 0u]),
        float(wf_pixel_rgb[base + 1u]),
        float(wf_pixel_rgb[base + 2u])
    ) * (1.0f / 65536.0f);
    if (!all(isfinite(sec_radiance))) sec_radiance = float3(0.0f);

    float3 base_col = raw_hdr_tex.read(gid).xyz;
    float3 total = clamp(base_col + sec_radiance, float3(0.0f), float3(30.0f));
    raw_hdr_tex.write(float4(total, 1.0f), gid);
}

// ============================================================================
// Depth32Float Render Pass for MTLFXTemporalScaler
// ============================================================================
struct DepthVertexOut {
    float4 position [[position]];
};

vertex DepthVertexOut depthVert(uint vid [[vertex_id]]) {
    float2 pos = float2((vid == 1u) ? 3.0f : -1.0f, (vid == 2u) ? 3.0f : -1.0f);
    DepthVertexOut out;
    out.position = float4(pos, 0.0f, 1.0f);
    return out;
}

struct DepthFragOut {
    float depth [[depth(any)]];
};

fragment DepthFragOut depthFrag(DepthVertexOut in [[stage_in]],
                                constant GPUUniforms& uniforms [[buffer(0)]],
                                device const GPUGBufferPixel* gbuffer_curr [[buffer(1)]]) {
    uint2 gid = uint2(in.position.xy);
    uint w = uniforms.dims.x;
    uint h = uniforms.dims.y;
    float d = 1.0f;
    if (gid.x < w && gid.y < h) {
        GPUGBufferPixel g = gbuffer_curr[gid.y * w + gid.x];
        float dist = g.pos_dist.w;
        if (dist >= 0.0f) {
            constexpr float z_near = 0.05f;
            constexpr float z_far = 500.0f;
            float z_e = dot(g.pos_dist.xyz - uniforms.camera_eye.xyz, uniforms.camera_forward.xyz);
            if (z_e > 1e-4f) {
                d = clamp((z_far * (z_e - z_near)) / (max(z_e, z_near) * (z_far - z_near)), 0.0f, 0.99999f);
            }
        }
    }
    DepthFragOut out;
    out.depth = d;
    return out;
}

// ============================================================================
// G-Buffer Guide Extraction for Metal 4 MTLFXTemporalDenoisedScaler
// ============================================================================
kernel void extractDenoiseGuidesKernel(
    texture2d<float, access::write> diff_alb_tex [[texture(0)]],
    texture2d<float, access::write> spec_alb_tex [[texture(1)]],
    texture2d<float, access::write> normal_tex   [[texture(2)]],
    texture2d<float, access::write> rough_tex    [[texture(3)]],
    constant GPUUniforms&           uniforms     [[buffer(0)]],
    device const GPUGBufferPixel*   gbuffer_curr [[buffer(15)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint w = uniforms.dims.x;
    uint h = uniforms.dims.y;
    if (gid.x >= w || gid.y >= h) return;

    GPUGBufferPixel g = gbuffer_curr[gid.y * w + gid.x];
    uint flags = g.meta.x;

    float4 diff_alb = float4(1.0f, 1.0f, 1.0f, 1.0f);
    float4 spec_alb = float4(0.0f, 0.0f, 0.0f, 1.0f);
    float4 norm_out = float4(0.0f, 1.0f, 0.0f, 1.0f);
    float rough_out = 1.0f;

    if ((flags & GPU_GBUF_FLAG_HIT) == 0u || (flags & GPU_GBUF_FLAG_PURE_EMISSIVE) != 0u) {
        diff_alb = float4(1.0f, 1.0f, 1.0f, 1.0f);
        spec_alb = float4(0.0f, 0.0f, 0.0f, 1.0f);
        norm_out = float4(safeNormalize(-g.ray_dir_vol.xyz, float3(0.0f, 1.0f, 0.0f)), 1.0f);
        rough_out = 1.0f;
    } else if ((flags & GPU_GBUF_FLAG_DIELECTRIC) != 0u) {
        diff_alb = float4(0.04f, 0.04f, 0.04f, 1.0f);
        spec_alb = float4(1.0f, 1.0f, 1.0f, 1.0f);
        norm_out = float4(safeNormalize(g.normal_shininess.xyz, float3(0.0f, 1.0f, 0.0f)), 1.0f);
        rough_out = 0.02f;
    } else {
        float refl = clamp(g.geo_norm_refl.w, 0.0f, 1.0f);
        float3 kd = clamp(g.kd_rough.xyz, float3(0.0f), float3(1.0f));
        float3 ks = clamp(g.ks_ior.xyz, float3(0.0f), float3(1.0f));
        diff_alb = float4(max(kd * (1.0f - refl), float3(0.03f)), 1.0f);
        spec_alb = float4(max(ks * refl, float3(refl * 0.85f)), 1.0f);
        norm_out = float4(safeNormalize(g.normal_shininess.xyz, float3(0.0f, 1.0f, 0.0f)), 1.0f);
        float r_raw = g.kd_rough.w;
        rough_out = (refl > 0.01f)
            ? clamp(r_raw, 0.02f, 1.0f)
            : clamp(1.0f - 0.5f * clamp(g.normal_shininess.w / 128.0f, 0.0f, 1.0f), 0.35f, 1.0f);
    }

    diff_alb_tex.write(diff_alb, gid);
    spec_alb_tex.write(spec_alb, gid);
    normal_tex.write(norm_out, gid);
    rough_tex.write(float4(rough_out, 0.0f, 0.0f, 1.0f), gid);
}

// ============================================================================
// Metal 4 Shader Tensor (MPP matmul2d) Neural Ray-Reconstruction Kernel
// ============================================================================
inline float nrrSigmoid(float x) {
    return 1.0f / (1.0f + exp(-clamp(x, -12.0f, 12.0f)));
}

kernel void neuralRayReconstructKernel(
    texture2d<float, access::read>  src_tex      [[texture(0)]],
    texture2d<float, access::write> dst_tex      [[texture(1)]],
    constant GPUUniforms&           uniforms     [[buffer(0)]],
    device const GPUGBufferPixel*   gbuffer_curr [[buffer(15)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_threadgroup]]
) {
    uint w = uniforms.dims.x;
    uint h = uniforms.dims.y;
    uint px = tgid.x * 8u + (lane & 7u);
    uint py = tgid.y * 4u + (lane >> 3u);
    uint sx = min(px, w - 1u);
    uint sy = min(py, h - 1u);
    uint2 sc = uint2(sx, sy);

    GPUGBufferPixel g_c = gbuffer_curr[sy * w + sx];
    uint flags_c = g_c.meta.x;
    bool hit_c = (flags_c & GPU_GBUF_FLAG_HIT) != 0u;
    bool pure_em_c = (flags_c & GPU_GBUF_FLAG_PURE_EMISSIVE) != 0u;
    bool diel_c = (flags_c & GPU_GBUF_FLAG_DIELECTRIC) != 0u;
    float refl_c = clamp(g_c.geo_norm_refl.w, 0.0f, 1.0f);
    float rough_c = clamp(g_c.kd_rough.w, 0.0f, 1.0f);
    bool is_spec_or_sky = !hit_c || pure_em_c || diel_c || (refl_c > 0.45f && rough_c < 0.08f);

    float3 c_center = src_tex.read(sc).xyz;
    if (!all(isfinite(c_center))) c_center = float3(0.0f);
    float3 alb_c = is_spec_or_sky
        ? float3(1.0f)
        : max(g_c.kd_rough.xyz * (1.0f - refl_c) + g_c.ks_ior.xyz * refl_c, float3(0.04f));
    float3 irr_c = is_spec_or_sky ? c_center : (c_center / alb_c);
    float3 N_c = safeNormalize(g_c.normal_shininess.xyz, float3(0.0f, 1.0f, 0.0f));
    float dist_c = max(0.0f, g_c.pos_dist.w);

    // Compute 3x3 irradiance moments & edge discontinuities
    float3 sum_3x3 = float3(0.0f);
    float3 sum2_3x3 = float3(0.0f);
    float max_dn = 0.0f;
    float max_dd = 0.0f;
    float w3_sum = 0.0f;
    for (int dy = -1; dy <= 1; ++dy) {
        for (int dx = -1; dx <= 1; ++dx) {
            uint2 nc = uint2(uint(clamp(int(sx) + dx, 0, int(w) - 1)),
                             uint(clamp(int(sy) + dy, 0, int(h) - 1)));
            GPUGBufferPixel g_q = gbuffer_curr[nc.y * w + nc.x];
            uint fq = g_q.meta.x;
            bool spec_q = ((fq & GPU_GBUF_FLAG_HIT) == 0u) ||
                          ((fq & GPU_GBUF_FLAG_PURE_EMISSIVE) != 0u) ||
                          ((fq & GPU_GBUF_FLAG_DIELECTRIC) != 0u);
            float3 c_q = src_tex.read(nc).xyz;
            if (!all(isfinite(c_q))) c_q = c_center;
            float rq = clamp(g_q.geo_norm_refl.w, 0.0f, 1.0f);
            float3 alb_q = spec_q ? float3(1.0f) : max(g_q.kd_rough.xyz * (1.0f - rq) + g_q.ks_ior.xyz * rq, float3(0.04f));
            float3 irr_q = spec_q ? c_q : (c_q / alb_q);
            float3 log_q = log(1.0f + clamp(irr_q, float3(0.0f), float3(64.0f)));
            sum_3x3 += log_q;
            sum2_3x3 += log_q * log_q;
            w3_sum += 1.0f;

            float3 N_q = safeNormalize(g_q.normal_shininess.xyz, N_c);
            max_dn = max(max_dn, 1.0f - max(0.0f, dot(N_c, N_q)));
            float dist_q = max(0.0f, g_q.pos_dist.w);
            max_dd = max(max_dd, abs(dist_c - dist_q) / max(0.15f, dist_c));
        }
    }
    float3 mean_log = sum_3x3 / max(w3_sum, 1.0f);
    float3 var_log = max(sum2_3x3 / max(w3_sum, 1.0f) - mean_log * mean_log, float3(0.0f));
    float std_luma = sqrt(clamp(luminance3(var_log), 0.0f, 4.0f));
    float3 log_irr_c = log(1.0f + clamp(irr_c, float3(0.0f), float3(64.0f)));
    float delta_c = length(log_irr_c - mean_log);

    float w_narrow = 0.0f;
    float w_wide = 0.0f;
    float detail_sharp = 0.0f;
    float clamp_k = 2.0f;

#if GPU_USE_MPP_TENSOR
    // Inline Metal 4 Shader Tensor 2-layer half MLP (32x16 * 16x16 -> ReLU -> 32x16 * 16x16)
    threadgroup half A_mem[32 * 16];
    threadgroup half W_mem[16 * 16];
    threadgroup half C_mem[32 * 16];

    uint row_off = lane * 16u;
    A_mem[row_off + 0u]  = half(log_irr_c.x * 0.25f);
    A_mem[row_off + 1u]  = half(log_irr_c.y * 0.25f);
    A_mem[row_off + 2u]  = half(log_irr_c.z * 0.25f);
    A_mem[row_off + 3u]  = half(std_luma);
    A_mem[row_off + 4u]  = half(N_c.x);
    A_mem[row_off + 5u]  = half(N_c.y);
    A_mem[row_off + 6u]  = half(N_c.z);
    A_mem[row_off + 7u]  = half(log(1.0f + dist_c) * 0.25f);
    A_mem[row_off + 8u]  = half(rough_c);
    A_mem[row_off + 9u]  = half(is_spec_or_sky ? 1.0f : 0.0f);
    A_mem[row_off + 10u] = half(clamp(max_dn, 0.0f, 1.0f));
    A_mem[row_off + 11u] = half(clamp(max_dd, 0.0f, 1.0f));
    A_mem[row_off + 12u] = half(clamp(float(uniforms.dims.w) * 0.125f, 0.0f, 1.0f));
    A_mem[row_off + 13u] = half(uniforms.gaze_fovea.w);
    A_mem[row_off + 14u] = half(clamp(delta_c, 0.0f, 2.0f));
    A_mem[row_off + 15u] = half(1.0h);

    // Layer 1 weights (16x16): rows = input feature k, cols = hidden neuron n
    for (uint e = 0u; e < 8u; ++e) {
        uint idx = lane * 8u + e;
        uint k = idx / 16u;
        uint n = idx & 15u;
        half w1 = 0.0h;
        if (n == 0u) { // High variance detector
            w1 = (k == 3u) ? 2.4h : ((k == 14u) ? 1.3h : ((k == 10u) ? -1.4h : ((k == 11u) ? -1.2h : ((k == 15u) ? -0.15h : 0.0h))));
        } else if (n == 1u) { // Wide flat-diffuse detector
            w1 = (k == 3u) ? 1.8h : ((k == 8u) ? 0.6h : ((k == 10u) ? -2.2h : ((k == 11u) ? -2.0h : ((k == 9u) ? -3.0h : 0.0h))));
        } else if (n == 2u) { // Edge/detail protector
            w1 = (k == 10u) ? 2.5h : ((k == 11u) ? 2.2h : ((k == 9u) ? 2.0h : ((k == 12u) ? 0.8h : 0.0h)));
        } else if (n == 3u) { // Firefly / variance outlier detector
            w1 = (k == 14u) ? 2.1h : ((k == 3u) ? -0.8h : ((k == 13u) ? 0.4h : 0.0h));
        } else if (n < 8u) {
            w1 = (k == (n + 6u)) ? 0.65h : ((k == 3u) ? 0.45h : 0.0h);
        }
        W_mem[idx] = w1;
    }
    for (uint j = 0u; j < 16u; ++j) C_mem[row_off + j] = 0.0h;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    constexpr auto mm_desc = matmul2d_descriptor(32, 16, 16, false, false, true);
    matmul2d<mm_desc, execution_simdgroups<1>> mm_op;

    auto tA = tensor<threadgroup half, extents<int32_t, 16, 32>, tensor_inline>(A_mem, extents<int32_t, 16, 32>());
    auto tW = tensor<threadgroup half, extents<int32_t, 16, 16>, tensor_inline>(W_mem, extents<int32_t, 16, 16>());
    auto tC = tensor<threadgroup half, extents<int32_t, 16, 32>, tensor_inline>(C_mem, extents<int32_t, 16, 32>());
    mm_op.run(tA, tW, tC);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint j = 0u; j < 16u; ++j) {
        A_mem[row_off + j] = max(half(0.0h), C_mem[row_off + j]);
        C_mem[row_off + j] = 0.0h;
    }

    // Layer 2 weights (16x16)
    for (uint e = 0u; e < 8u; ++e) {
        uint idx = lane * 8u + e;
        uint k = idx / 16u;
        uint n = idx & 15u;
        half w2 = 0.0h;
        if (n == 0u)      w2 = (k == 0u) ? 1.45h : ((k == 2u) ? -0.90h : ((k == 4u) ? 0.35h : 0.0h));
        else if (n == 1u) w2 = (k == 1u) ? 1.35h : ((k == 2u) ? -1.40h : ((k == 5u) ? 0.30h : 0.0h));
        else if (n == 2u) w2 = (k == 2u) ? 1.40h : ((k == 0u) ? -0.45h : 0.0h);
        else if (n == 3u) w2 = (k == 3u) ? -1.10h : ((k == 1u) ? 0.50h : 0.0h);
        W_mem[idx] = w2;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    mm_op.run(tA, tW, tC);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    w_narrow     = nrrSigmoid(float(C_mem[row_off + 0u]));
    w_wide       = nrrSigmoid(float(C_mem[row_off + 1u]));
    detail_sharp = nrrSigmoid(float(C_mem[row_off + 2u]));
    clamp_k      = mix(1.25f, 2.85f, nrrSigmoid(float(C_mem[row_off + 3u])));
#else
    float h0 = max(0.0f, 2.4f * std_luma + 1.3f * delta_c - 1.4f * max_dn - 1.2f * max_dd - 0.15f);
    float h1 = max(0.0f, 1.8f * std_luma + 0.6f * rough_c - 2.2f * max_dn - 2.0f * max_dd - (is_spec_or_sky ? 3.0f : 0.0f));
    float h2 = max(0.0f, 2.5f * max_dn + 2.2f * max_dd + (is_spec_or_sky ? 2.0f : 0.0f));
    float h3 = max(0.0f, 2.1f * delta_c - 0.8f * std_luma + 0.4f * uniforms.gaze_fovea.w);
    w_narrow     = nrrSigmoid(1.45f * h0 - 0.90f * h2);
    w_wide       = nrrSigmoid(1.35f * h1 - 1.40f * h2);
    detail_sharp = nrrSigmoid(1.40f * h2 - 0.45f * h0);
    clamp_k      = mix(1.25f, 2.85f, nrrSigmoid(-1.10f * h3 + 0.50f * h1));
#endif

    // Multiscale joint-bilateral irradiance reconstruction (strided 5x5 + 3x3)
    float3 accum_irr = irr_c;
    float w_total = 1.0f;
    float3 mean_irr = exp(mean_log) - 1.0f;
    float3 sigma_irr = max(abs(exp(mean_log + sqrt(var_log)) - 1.0f - mean_irr), float3(0.03f));

    if (!is_spec_or_sky) {
        float blend_strength = clamp(0.45f * w_narrow + 0.45f * w_wide - 0.35f * detail_sharp, 0.05f, 0.85f);
        float inv_sigma_l = 1.0f / max(0.08f, std_luma * 1.6f + 0.05f);
        float l_c = luminance3(irr_c);

        // Pass A: Narrow 3x3 + Wide stride-2 cross taps
        for (int ky = -2; ky <= 2; ++ky) {
            for (int kx = -2; kx <= 2; ++kx) {
                if (kx == 0 && ky == 0) continue;
                bool is_narrow = (abs(kx) <= 1 && abs(ky) <= 1);
                bool is_wide_tap = ((abs(kx) == 2 || abs(ky) == 2) && ((kx & 1) == 0 && (ky & 1) == 0));
                if (!is_narrow && !is_wide_tap) continue;

                uint2 nc = uint2(uint(clamp(int(sx) + kx, 0, int(w) - 1)),
                                 uint(clamp(int(sy) + ky, 0, int(h) - 1)));
                GPUGBufferPixel g_q = gbuffer_curr[nc.y * w + nc.x];
                uint fq = g_q.meta.x;
                if ((fq & GPU_GBUF_FLAG_HIT) == 0u ||
                    (fq & GPU_GBUF_FLAG_PURE_EMISSIVE) != 0u ||
                    (fq & GPU_GBUF_FLAG_DIELECTRIC) != 0u) {
                    continue;
                }
                float3 N_q = safeNormalize(g_q.normal_shininess.xyz, N_c);
                float ndot = max(0.0f, dot(N_c, N_q));
                float wn = pow(ndot, 24.0f);
                if (wn < 0.02f) continue;

                float dist_q = max(0.0f, g_q.pos_dist.w);
                float dd = abs(dist_c - dist_q) / (0.04f * dist_c + 0.025f);
                float wd = exp(-dd * dd);

                float3 c_q = src_tex.read(nc).xyz;
                if (!all(isfinite(c_q))) continue;
                float rq = clamp(g_q.geo_norm_refl.w, 0.0f, 1.0f);
                float3 alb_q = max(g_q.kd_rough.xyz * (1.0f - rq) + g_q.ks_ior.xyz * rq, float3(0.04f));
                float3 irr_q = clamp(c_q / alb_q, float3(0.0f), float3(64.0f));
                float dl = abs(luminance3(irr_q) - l_c) * inv_sigma_l;
                float wl = exp(-0.35f * dl * dl);

                float wk = (is_narrow ? 1.0f : (0.65f * w_wide)) * wn * wd * wl * blend_strength;
                accum_irr += wk * irr_q;
                w_total += wk;
            }
        }
        float3 recon_irr = accum_irr / max(w_total, 1e-4f);
        float3 lo_clamp = max(float3(0.0f), mean_irr - clamp_k * sigma_irr);
        float3 hi_clamp = mean_irr + clamp_k * sigma_irr;
        recon_irr = clamp(recon_irr, lo_clamp, hi_clamp);

        float3 remod_col = recon_irr * alb_c;
        float accum_fade = (uniforms.jitter_scale.w > 0.5f || uniforms.gaze_fovea.w > 0.5f)
            ? 1.0f
            : clamp(1.0f - float(uniforms.dims.w) * 0.125f, 0.0f, 1.0f);
        c_center = mix(c_center, remod_col, accum_fade);
    }

    if (!all(isfinite(c_center))) c_center = float3(0.0f);
    if (px < w && py < h) {
        dst_tex.write(float4(clamp(c_center, float3(0.0f), float3(30.0f)), 1.0f), uint2(px, py));
    }
}

// ============================================================================
// Present Kernels: Native Progressive Accumulation & MetalFX Output Tonemap
// ============================================================================
kernel void presentAccumKernel(
    texture2d<float, access::read>       raw_hdr_tex [[texture(0)]],
    texture2d<float, access::read_write> accum_tex   [[texture(1)]],
    texture2d<float, access::write>      out_tex     [[texture(2)]],
    constant GPUUniforms&                uniforms    [[buffer(0)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint width = uniforms.out_dims.x;
    uint height = uniforms.out_dims.y;
    if (gid.x >= width || gid.y >= height) return;

    float3 frame_linear = raw_hdr_tex.read(gid).xyz;
    uint frame_idx = uniforms.dims.w;

    float3 accum_linear;
    if (uniforms.misc_flags.y == 0u || frame_idx == 0u) {
        accum_linear = frame_linear;
    } else {
        float3 prev_accum = accum_tex.read(gid).xyz;
        float blend = 1.0f / float(frame_idx + 1u);
        accum_linear = mix(prev_accum, frame_linear, blend);
    }

    accum_tex.write(float4(accum_linear, 1.0f), gid);
    float3 display = applyDisplayTransform(accum_linear, uniforms);
    out_tex.write(float4(display, 1.0f), gid);
}

kernel void presentTonemapKernel(
    texture2d<float, access::read>  fx_output_tex [[texture(0)]],
    texture2d<float, access::write> out_tex       [[texture(1)]],
    constant GPUUniforms&           uniforms      [[buffer(0)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint width = uniforms.out_dims.x;
    uint height = uniforms.out_dims.y;
    if (gid.x >= width || gid.y >= height) return;

    float3 fx_linear = fx_output_tex.read(gid).xyz;
    float3 display = applyDisplayTransform(fx_linear, uniforms);
    out_tex.write(float4(display, 1.0f), gid);
}

// ============================================================================
// Game HUD Overlay Compute Kernel (Crosshair, Bars, Vignette & 3x5 Bitmap Font)
// ============================================================================
inline uint hudGlyphMask(uint g) {
    // 3x5 bitmap font (15 bits, MSB top-left)
    switch (g) {
        case 0u:  return 31599u; // '0'
        case 1u:  return 11415u; // '1'
        case 2u:  return 29671u; // '2'
        case 3u:  return 29647u; // '3'
        case 4u:  return 23497u; // '4'
        case 5u:  return 31183u; // '5'
        case 6u:  return 31215u; // '6'
        case 7u:  return 29257u; // '7'
        case 8u:  return 31727u; // '8'
        case 9u:  return 31695u; // '9'
        case 10u: return 23421u; // 'W'
        case 11u: return 11245u; // 'A'
        case 12u: return 23402u; // 'V'
        case 13u: return 31191u; // 'E'
        case 14u: return 31183u; // 'S'
        case 15u: return 31015u; // 'C'
        case 16u: return 31599u; // 'O'
        case 17u: return 31661u; // 'R'
        case 18u: return 23213u; // 'X'
        case 19u: return 23533u; // 'H'
        case 20u: return 31716u; // 'P'
        case 21u: return 27566u; // 'B'
        case 22u: return 18727u; // 'L'
        case 23u: return 29842u; // 'T'
        case 24u: return 1040u;  // ':'
        default:  return 0u;     // ' '
    }
}

inline bool sampleHudGlyph(uint g, int px, int py, int ox, int oy, int scale) {
    int lx = (px - ox);
    int ly = (py - oy);
    if (lx < 0 || ly < 0 || lx >= 3 * scale || ly >= 5 * scale) return false;
    int gx = lx / scale;
    int gy = ly / scale;
    uint bit = uint((4 - gy) * 3 + (2 - gx));
    return ((hudGlyphMask(g) >> bit) & 1u) != 0u;
}

kernel void hudOverlayKernel(
    texture2d<float, access::read_write> tex [[texture(0)]],
    constant GPUHudUniforms&             hud [[buffer(0)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (hud.dims_flags.z == 0u) return;
    uint w = hud.dims_flags.x;
    uint h = hud.dims_flags.y;
    if (gid.x >= w || gid.y >= h) return;

    int px = int(gid.x);
    int py = int(gid.y);
    float4 col4 = tex.read(gid);
    float3 col = col4.xyz;

    // 1. Subtle screen-edge damage / pickup vignette
    float2 uv = float2(float(px) + 0.5f, float(py) + 0.5f) / float2(float(w), float(h));
    float edge_d = length(uv - float2(0.5f)) * 1.4142135f;
    float edge_w = smoothstep(0.55f, 1.05f, edge_d);
    float dmg_a = hud.stats1.x;
    float pkp_a = hud.stats1.y;
    if (dmg_a > 0.01f) {
        col = mix(col, float3(0.95f, 0.08f, 0.08f), clamp(edge_w * dmg_a * 0.55f, 0.0f, 0.65f));
    }
    if (pkp_a > 0.01f) {
        col = mix(col, float3(0.20f, 0.95f, 0.72f), clamp(edge_w * pkp_a * 0.42f, 0.0f, 0.50f));
    }

    // 2. Center Crosshair & Hit Marker
    int cx = int(w / 2u);
    int cy = int(h / 2u);
    int dx = px - cx;
    int dy = py - cy;
    int adx = abs(dx);
    int ady = abs(dy);

    uint mode = hud.dims_flags.w;
    float3 xcol = float3(0.94f, 0.96f, 1.0f);
    if (mode == 1u) xcol = float3(1.0f, 0.28f, 0.35f);
    else if (mode == 2u) xcol = float3(0.25f, 0.88f, 1.0f);
    else if (mode == 3u) xcol = float3(1.0f, 0.82f, 0.22f);

    bool draw_xhair = (adx <= 1 && ady <= 1) ||
                      (ady <= 1 && adx >= 5 && adx <= 13) ||
                      (adx <= 1 && ady >= 5 && ady <= 13);
    if (draw_xhair) {
        col = mix(col, xcol, 0.90f);
    }
    if (mode == 2u || mode == 3u) {
        float r2 = float(dx * dx + dy * dy);
        if (r2 >= 256.0f && r2 <= 324.0f) {
            col = mix(col, xcol, 0.72f);
        }
    }
    float hit_a = hud.stats0.w;
    if (hit_a > 0.02f) {
        if (adx >= 5 && adx <= 14 && abs(adx - ady) <= 1) {
            col = mix(col, float3(1.0f, 0.92f, 0.25f), clamp(hit_a, 0.0f, 1.0f));
        }
    }

    // 3. Top-left panel: HP + Blaster charge bars
    if (px >= 18 && px <= 246 && py >= 18 && py <= 78) {
        col *= 0.42f;
        // HP bar [38..236, y 26..42]
        if (px >= 56 && px <= 236 && py >= 26 && py <= 42) {
            float t = float(px - 56) / 180.0f;
            float hp = hud.stats0.x;
            float3 hp_col = (hp > 0.45f) ? float3(0.18f, 0.88f, 0.46f)
                                         : ((hp > 0.22f) ? float3(0.96f, 0.72f, 0.16f) : float3(0.95f, 0.20f, 0.20f));
            col = (t <= hp) ? hp_col : float3(0.15f, 0.16f, 0.18f);
        }
        // Blaster charge bar [56..236, y 50..64]
        if (px >= 56 && px <= 236 && py >= 50 && py <= 64) {
            float t = float(px - 56) / 180.0f;
            float chg = hud.stats1.z;
            col = (t <= chg) ? float3(0.24f, 0.80f, 1.0f) : float3(0.14f, 0.16f, 0.20f);
        }
        // "HP" and "BL" 2x labels
        if (sampleHudGlyph(19u, px, py, 24, 29, 2) || sampleHudGlyph(20u, px, py, 34, 29, 2) ||
            sampleHudGlyph(21u, px, py, 24, 52, 2) || sampleHudGlyph(22u, px, py, 34, 52, 2)) {
            col = float3(0.95f, 0.97f, 1.0f);
        }
    }

    // 4. Top-right panel: WAVE ##, SCORE ######, x# Combo + Progress Bars
    int rx0 = int(w) - 252;
    int rx1 = int(w) - 18;
    if (px >= rx0 && px <= rx1 && py >= 18 && py <= 92) {
        col *= 0.42f;
        int tx = rx0 + 10;

        // "WAVE " + 2 digits (scale 2 -> 8px step)
        const uint wave_lbl[5] = {10u, 11u, 12u, 13u, 25u};
        uint wv = hud.counters.y;
        uint wd1 = (wv / 10u) % 10u;
        uint wd0 = wv % 10u;
        bool on_text = false;
        for (int i = 0; i < 5; ++i) {
            if (sampleHudGlyph(wave_lbl[i], px, py, tx + i * 8, 24, 2)) on_text = true;
        }
        if (sampleHudGlyph(wd1, px, py, tx + 42, 24, 2) ||
            sampleHudGlyph(wd0, px, py, tx + 50, 24, 2)) {
            on_text = true;
        }

        // " x" + combo digit + combo timer bar
        uint cm = min(9u, hud.counters.z);
        if (sampleHudGlyph(18u, px, py, tx + 160, 24, 2) ||
            sampleHudGlyph(cm, px, py, tx + 168, 24, 2)) {
            col = float3(1.0f, 0.84f, 0.25f);
        }

        // Wave progress bar
        if (px >= tx + 72 && px <= rx1 - 12 && py >= 26 && py <= 32) {
            float t = float(px - (tx + 72)) / max(1.0f, float((rx1 - 12) - (tx + 72)));
            col = (t <= hud.stats0.y) ? float3(0.95f, 0.35f, 0.72f) : float3(0.18f, 0.16f, 0.20f);
        }

        // "SCORE " + 6 digits
        const uint score_lbl[6] = {14u, 15u, 16u, 17u, 13u, 24u};
        for (int i = 0; i < 6; ++i) {
            if (sampleHudGlyph(score_lbl[i], px, py, tx + i * 8, 46, 2)) on_text = true;
        }
        uint sc = hud.counters.x;
        uint div = 100000u;
        for (int d = 0; d < 6; ++d) {
            uint dig = (sc / div) % 10u;
            if (sampleHudGlyph(dig, px, py, tx + 56 + d * 9, 46, 2)) on_text = true;
            div /= 10u;
        }

        // Combo bar at bottom of panel
        if (px >= tx && px <= rx1 - 12 && py >= 66 && py <= 74) {
            float t = float(px - tx) / max(1.0f, float((rx1 - 12) - tx));
            col = (t <= hud.stats0.z) ? float3(1.0f, 0.82f, 0.22f) : float3(0.16f, 0.16f, 0.18f);
        }

        if (on_text) {
            col = float3(0.96f, 0.98f, 1.0f);
        }
    }

    tex.write(float4(col, col4.w), gid);
}
