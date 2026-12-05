#ifndef PERLIN_NOISE_H
#define PERLIN_NOISE_H

#include "Core.h"
#include "Material.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <unordered_map>

/**
 * Custom from-scratch 3D gradient Perlin Noise following Ken Perlin (1985),
 * "An Image Synthesizer" (SIGGRAPH '85), with quintic C2 fade and object-space
 * procedural material/bump evaluation.
 */
class PerlinNoise {
public:
    explicit PerlinNoise(uint32_t seed = 42) {
        std::array<int, 256> p{};
        for (int i = 0; i < 256; ++i) {
            p[static_cast<size_t>(i)] = i;
        }

        RNG rng(static_cast<uint64_t>(seed) ^ 0x9E3779B97F4A7C15ULL);
        for (int i = 255; i > 0; --i) {
            int j = static_cast<int>(rng.nextU32() % static_cast<uint32_t>(i + 1));
            std::swap(p[static_cast<size_t>(i)], p[static_cast<size_t>(j)]);
        }

        for (int i = 0; i < 256; ++i) {
            perm_[static_cast<size_t>(i)] = p[static_cast<size_t>(i)];
            perm_[static_cast<size_t>(i + 256)] = p[static_cast<size_t>(i)];
        }

        // Uniformly distributed 3D unit gradient vectors (rejection sampling in unit ball)
        for (int i = 0; i < 256; ++i) {
            glm::vec3 g(0.0f);
            float len2 = 0.0f;
            do {
                g = glm::vec3(
                    rng.uniformRange(-1.0f, 1.0f),
                    rng.uniformRange(-1.0f, 1.0f),
                    rng.uniformRange(-1.0f, 1.0f)
                );
                len2 = glm::dot(g, g);
            } while (len2 > 1.0f || len2 < 1e-6f);
            grads_[static_cast<size_t>(i)] = g / std::sqrt(len2);
        }
    }

    float noise(const glm::vec3& p) const {
        float fx = std::floor(p.x);
        float fy = std::floor(p.y);
        float fz = std::floor(p.z);

        int X = static_cast<int>(static_cast<int64_t>(fx) & 255);
        int Y = static_cast<int>(static_cast<int64_t>(fy) & 255);
        int Z = static_cast<int>(static_cast<int64_t>(fz) & 255);

        float x = p.x - fx;
        float y = p.y - fy;
        float z = p.z - fz;

        float u = fade(x);
        float v = fade(y);
        float w = fade(z);

        int A  = perm_[static_cast<size_t>(X)] + Y;
        int AA = perm_[static_cast<size_t>(A)] + Z;
        int AB = perm_[static_cast<size_t>(A + 1)] + Z;
        int B  = perm_[static_cast<size_t>(X + 1)] + Y;
        int BA = perm_[static_cast<size_t>(B)] + Z;
        int BB = perm_[static_cast<size_t>(B + 1)] + Z;

        float n000 = gradDot(AA,     x,        y,        z);
        float n100 = gradDot(BA,     x - 1.0f, y,        z);
        float n010 = gradDot(AB,     x,        y - 1.0f, z);
        float n110 = gradDot(BB,     x - 1.0f, y - 1.0f, z);
        float n001 = gradDot(AA + 1, x,        y,        z - 1.0f);
        float n101 = gradDot(BA + 1, x - 1.0f, y,        z - 1.0f);
        float n011 = gradDot(AB + 1, x,        y - 1.0f, z - 1.0f);
        float n111 = gradDot(BB + 1, x - 1.0f, y - 1.0f, z - 1.0f);

        float nx00 = lerp(n000, n100, u);
        float nx10 = lerp(n010, n110, u);
        float nx01 = lerp(n001, n101, u);
        float nx11 = lerp(n011, n111, u);

        float nxy0 = lerp(nx00, nx10, v);
        float nxy1 = lerp(nx01, nx11, v);

        return lerp(nxy0, nxy1, w);
    }

    float fbm(const glm::vec3& p, int octaves = 5, float lacunarity = 2.0f, float gain = 0.5f) const {
        float sum = 0.0f;
        float amp = 0.5f;
        float freq = 1.0f;
        for (int i = 0; i < octaves; ++i) {
            sum += amp * noise(p * freq);
            freq *= lacunarity;
            amp *= gain;
        }
        return sum;
    }

    float turbulence(const glm::vec3& p, int octaves = 6, float lacunarity = 2.0f, float gain = 0.5f) const {
        float sum = 0.0f;
        float amp = 0.5f;
        float freq = 1.0f;
        for (int i = 0; i < octaves; ++i) {
            sum += std::abs(noise(p * freq)) * amp;
            freq *= lacunarity;
            amp *= gain;
        }
        return sum;
    }

    static void evaluateProcedural(const Material& mat,
                                   const glm::vec3& local_point,
                                   const glm::vec3& world_geo_n,
                                   const glm::mat3& normal_matrix,
                                   glm::vec3& inout_diffuse,
                                   glm::vec3& inout_specular,
                                   float& inout_shininess,
                                   glm::vec3& inout_shading_n) {
        if (mat.procedural_type == ProceduralType::NONE) {
            return;
        }

        const PerlinNoise& pn = getCached(mat.noise_seed);
        const glm::vec3 p = local_point * mat.noise_scale;

        switch (mat.procedural_type) {
            case ProceduralType::MARBLE: {
                float turb = pn.turbulence(p, 6);
                float v = 0.5f + 0.5f * std::sin(p.x * 3.5f + p.y * 1.2f + mat.turbulence_strength * turb);
                float vein_mask = std::pow(glm::clamp(1.0f - v, 0.0f, 1.0f), 4.0f);
                float matrix_mix = std::pow(glm::clamp(v, 0.0f, 1.0f), 0.75f);
                float cloud = 0.5f + 0.5f * pn.fbm(p * 0.8f + glm::vec3(3.1f, 7.4f, 1.9f), 4);
                float base_t = glm::clamp(0.65f * matrix_mix + 0.35f * cloud, 0.0f, 1.0f);
                glm::vec3 base_col = glm::mix(mat.color_b, mat.color_a, base_t);
                inout_diffuse = glm::mix(base_col, mat.vein_color, vein_mask * 0.92f);

                float polish = 1.0f - vein_mask;
                inout_specular = inout_specular * (0.35f + 0.75f * polish);
                inout_shininess = std::max(inout_shininess, 16.0f) * (0.4f + 0.85f * polish);
                break;
            }
            case ProceduralType::WOOD: {
                float turb = pn.fbm(glm::vec3(p.x, p.y * 0.25f, p.z), 4);
                float r = std::sqrt(p.x * p.x + p.z * p.z) * 5.0f + 0.35f * mat.turbulence_strength * turb;
                float ring_f = r - std::floor(r);
                float ring_band = 0.5f - 0.5f * std::cos(ring_f * 2.0f * PI);
                float ring_sharp = std::pow(ring_band, 2.2f);
                float fiber = 0.5f + 0.5f * pn.fbm(glm::vec3(p.x * 12.0f, p.y * 0.8f, p.z * 12.0f), 4);

                float grain_mix = glm::clamp(0.75f * ring_sharp + 0.25f * (1.0f - fiber), 0.0f, 1.0f);
                glm::vec3 wood_col = glm::mix(mat.color_a, mat.color_b, grain_mix);
                float dark_ring = std::pow(ring_sharp, 3.0f) * 0.45f;
                inout_diffuse = glm::mix(wood_col, mat.vein_color, dark_ring);

                float grain_gloss = glm::clamp(1.0f - 0.55f * ring_sharp - 0.25f * (1.0f - fiber), 0.25f, 1.0f);
                inout_specular = inout_specular * (0.5f + 0.6f * grain_gloss);
                inout_shininess = std::max(inout_shininess, 8.0f) * (0.6f + 0.6f * grain_gloss);
                break;
            }
            case ProceduralType::TERRAIN_ROCK: {
                float turb = pn.turbulence(p * 1.4f, 6);
                float strata = 0.5f + 0.5f * std::sin(p.y * 7.0f + 2.2f * pn.fbm(p * 0.9f, 4) + 1.5f * turb);
                float detail = 0.5f + 0.5f * pn.fbm(p * 3.5f, 5);
                float strata_sharp = std::pow(strata, 1.6f);

                glm::vec3 rock_col = glm::mix(mat.color_b, mat.color_a, glm::clamp(0.6f * strata_sharp + 0.4f * detail, 0.0f, 1.0f));
                float crevice = std::pow(glm::clamp(1.0f - strata, 0.0f, 1.0f), 2.5f) * 0.55f
                              + std::pow(glm::clamp(1.0f - turb, 0.0f, 1.0f), 2.0f) * 0.25f;
                inout_diffuse = glm::mix(rock_col, mat.vein_color, glm::clamp(crevice, 0.0f, 0.85f));

                float fleck = glm::clamp((detail - 0.55f) * 2.5f, 0.0f, 1.0f);
                inout_specular = inout_specular * (0.4f + 0.8f * fleck);
                inout_shininess = std::max(inout_shininess, 6.0f) * (0.6f + 0.8f * fleck);
                break;
            }
            case ProceduralType::NOISE_BUMP_ONLY: {
                // Keep inout_diffuse, specular, and shininess unchanged
                break;
            }
            case ProceduralType::NONE:
            default:
                return;
        }

        if (mat.bump_strength > 0.0f) {
            constexpr float eps = 1e-3f;
            float hx_p = evalHeight(pn, mat, local_point + glm::vec3(eps, 0.0f, 0.0f));
            float hx_m = evalHeight(pn, mat, local_point - glm::vec3(eps, 0.0f, 0.0f));
            float hy_p = evalHeight(pn, mat, local_point + glm::vec3(0.0f, eps, 0.0f));
            float hy_m = evalHeight(pn, mat, local_point - glm::vec3(0.0f, eps, 0.0f));
            float hz_p = evalHeight(pn, mat, local_point + glm::vec3(0.0f, 0.0f, eps));
            float hz_m = evalHeight(pn, mat, local_point - glm::vec3(0.0f, 0.0f, eps));

            constexpr float inv2Eps = 1.0f / (2.0f * eps);
            glm::vec3 grad_local(
                (hx_p - hx_m) * inv2Eps,
                (hy_p - hy_m) * inv2Eps,
                (hz_p - hz_m) * inv2Eps
            );

            glm::vec3 grad_world = normal_matrix * grad_local;
            glm::vec3 n = glm::normalize(inout_shading_n);
            glm::vec3 tangent_grad = grad_world - n * glm::dot(grad_world, n);
            glm::vec3 perturbed = n - mat.bump_strength * tangent_grad;

            float plen = glm::length(perturbed);
            perturbed = (plen > 1e-6f) ? (perturbed / plen) : n;

            float ndotg = glm::dot(perturbed, world_geo_n);
            if (ndotg <= 0.05f) {
                glm::vec3 tang = perturbed - world_geo_n * ndotg;
                float tlen = glm::length(tang);
                if (tlen > 1e-6f) {
                    constexpr float target_cos = 0.06f;
                    const float target_sin = std::sqrt(1.0f - target_cos * target_cos);
                    perturbed = glm::normalize(world_geo_n * target_cos + (tang / tlen) * target_sin);
                } else {
                    perturbed = glm::normalize(world_geo_n);
                }
            }
            inout_shading_n = perturbed;
        }
    }

    const std::array<int, 512>& perm() const { return perm_; }
    const std::array<glm::vec3, 256>& grads() const { return grads_; }

    static const PerlinNoise& getCached(uint32_t seed) {
        thread_local std::unordered_map<uint32_t, PerlinNoise> cache;
        auto it = cache.find(seed);
        if (it == cache.end()) {
            it = cache.emplace(seed, PerlinNoise(seed)).first;
        }
        return it->second;
    }

private:
    static float fade(float t) {
        return t * t * t * (t * (t * 6.0f - 15.0f) + 10.0f);
    }

    static float lerp(float a, float b, float t) {
        return a + t * (b - a);
    }

    float gradDot(int hash_idx, float dx, float dy, float dz) const {
        const glm::vec3& g = grads_[static_cast<size_t>(perm_[static_cast<size_t>(hash_idx)] & 255)];
        return g.x * dx + g.y * dy + g.z * dz;
    }

    static float evalHeight(const PerlinNoise& pn, const Material& mat, const glm::vec3& local_pt) {
        const glm::vec3 q = local_pt * mat.noise_scale;
        switch (mat.procedural_type) {
            case ProceduralType::MARBLE: {
                float turb = pn.turbulence(q, 5);
                float v = 0.5f + 0.5f * std::sin(q.x * 3.5f + q.y * 1.2f + mat.turbulence_strength * turb);
                float vein_groove = std::pow(glm::clamp(1.0f - v, 0.0f, 1.0f), 3.0f);
                return -0.55f * vein_groove + 0.25f * pn.fbm(q * 2.5f, 3);
            }
            case ProceduralType::WOOD: {
                float turb = pn.fbm(glm::vec3(q.x, q.y * 0.25f, q.z), 4);
                float r = std::sqrt(q.x * q.x + q.z * q.z) * 5.0f + 0.35f * mat.turbulence_strength * turb;
                float ring_f = r - std::floor(r);
                float ring_band = 0.5f - 0.5f * std::cos(ring_f * 2.0f * PI);
                float ring_groove = std::pow(ring_band, 2.2f);
                float fiber = pn.fbm(glm::vec3(q.x * 12.0f, q.y * 0.8f, q.z * 12.0f), 3);
                return -0.60f * ring_groove + 0.40f * fiber;
            }
            case ProceduralType::TERRAIN_ROCK: {
                float turb = pn.turbulence(q * 1.4f, 5);
                float strata = 0.5f + 0.5f * std::sin(q.y * 7.0f + 2.2f * pn.fbm(q * 0.9f, 4) + 1.5f * turb);
                return 0.55f * std::pow(strata, 1.6f) + 0.50f * pn.turbulence(q * 1.8f, 5);
            }
            case ProceduralType::NOISE_BUMP_ONLY:
                return pn.fbm(q, 5);
            case ProceduralType::NONE:
            default:
                return 0.0f;
        }
    }

    std::array<int, 512> perm_{};
    std::array<glm::vec3, 256> grads_{};
};

// Free-function wrapper forwarding to PerlinNoise::evaluateProcedural for convenience
inline void evaluateProcedural(const Material& mat,
                               const glm::vec3& local_point,
                               const glm::vec3& world_geo_n,
                               const glm::mat3& normal_matrix,
                               glm::vec3& inout_diffuse,
                               glm::vec3& inout_specular,
                               float& inout_shininess,
                               glm::vec3& inout_shading_n) {
    PerlinNoise::evaluateProcedural(
        mat, local_point, world_geo_n, normal_matrix,
        inout_diffuse, inout_specular, inout_shininess, inout_shading_n
    );
}

#endif /* PERLIN_NOISE_H */
