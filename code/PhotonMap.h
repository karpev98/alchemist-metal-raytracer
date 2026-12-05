#ifndef PHOTON_MAP_H
#define PHOTON_MAP_H

#include "Lights.h"
#include "Shapes.h"
#include "ThreadPool.h"

#include <algorithm>
#include <cmath>
#include <memory>
#include <vector>

/**
 * Bounding sphere hint for directing caustic photon emission toward refractive objects.
 */
struct CausticTarget {
    glm::vec3 center{0.0f};
    float radius = 1.0f;
};

/**
 * Photon deposited on the floor plane for caustic irradiance estimation.
 */
struct StoredPhoton {
    float x = 0.0f;
    float z = 0.0f;
    glm::vec3 flux{0.0f};
};

/**
 * Multithreaded caustic photon mapper using solid-angle cone emission, Beer-Lambert
 * refractive tracing, and a 2D floor spatial grid with cone-filtered lookups.
 */
class CausticPhotonMap {
public:
    float floor_y = 0.0f;
    glm::vec2 min_xz{-10.0f, -10.0f};
    glm::vec2 max_xz{10.0f, 10.0f};
    int grid_res_x = 512;
    int grid_res_z = 512;
    float search_radius = 0.14f;
    int bake_res_x = 1024;
    int bake_res_z = 1024;

    std::vector<std::vector<StoredPhoton>> cells;
    std::vector<glm::vec3> baked_irradiance;
    size_t total_photons = 0;

    void configureFloorGrid(float y,
                            glm::vec2 min_xz_in,
                            glm::vec2 max_xz_in,
                            int res_x = 512,
                            int res_z = 512,
                            float radius = 0.14f) {
        floor_y = y;
        min_xz = min_xz_in;
        max_xz = max_xz_in;
        grid_res_x = std::max(1, res_x);
        grid_res_z = std::max(1, res_z);
        search_radius = std::max(1e-4f, radius);
        bake_res_x = std::max(grid_res_x * 2, 1024);
        bake_res_z = std::max(grid_res_z * 2, 1024);
        cells.assign(static_cast<size_t>(grid_res_x) * static_cast<size_t>(grid_res_z), {});
        baked_irradiance.clear();
        total_photons = 0;
    }

    template <typename IntersectFn>
    void build(const std::vector<std::shared_ptr<Light>>& lights,
               const std::vector<CausticTarget>& targets,
               size_t photons_per_target,
               int num_threads,
               IntersectFn&& trace_scene) {
        bake_res_x = std::max(grid_res_x * 2, 1024);
        bake_res_z = std::max(grid_res_z * 2, 1024);
        cells.assign(static_cast<size_t>(grid_res_x) * static_cast<size_t>(grid_res_z), {});
        baked_irradiance.clear();
        total_photons = 0;

        if (lights.empty() || targets.empty() || photons_per_target == 0) {
            return;
        }

        std::vector<const Light*> point_lights;
        point_lights.reserve(lights.size());
        for (const auto& l : lights) {
            if (l && l->isPointLight()) {
                point_lights.push_back(l.get());
            }
        }
        if (point_lights.empty()) {
            return;
        }

        const uint32_t n_threads = resolveThreadCount(num_threads);
        std::vector<std::vector<StoredPhoton>> thread_buckets(n_threads);

        size_t pair_idx = 0;
        for (const Light* light : point_lights) {
            const glm::vec3 L = light->getPosition();
            const glm::vec3 power = light->getPower();

            for (const auto& target : targets) {
                ++pair_idx;
                const glm::vec3 to_target = target.center - L;
                const float dist = glm::length(to_target);
                const float r_eff = target.radius * 1.05f;

                glm::vec3 axis(0.0f, -1.0f, 0.0f);
                float cos_theta_max = -1.0f;
                float solid_angle = 4.0f * PI;
                if (dist > 1e-5f) {
                    axis = to_target / dist;
                    if (r_eff < dist) {
                        float sin_theta = r_eff / dist;
                        cos_theta_max = std::sqrt(std::max(0.0f, 1.0f - sin_theta * sin_theta));
                        solid_angle = 2.0f * PI * (1.0f - cos_theta_max);
                    }
                }

                const ONB basis(axis);
                const glm::vec3 base_flux = power * (solid_angle / (4.0f * PI)) / static_cast<float>(photons_per_target);

                parallelForChunks(photons_per_target, static_cast<int>(n_threads),
                    [&](size_t begin_idx, size_t end_idx, uint32_t tid) {
                        uint64_t seed = (static_cast<uint64_t>(pair_idx) * 0x9E3779B97F4A7C15ULL) ^
                                        (static_cast<uint64_t>(begin_idx) + 1ULL) ^
                                        (static_cast<uint64_t>(tid) * 0xBF58476D1CE4E5B9ULL);
                        RNG rng(seed == 0 ? 1ULL : seed);
                        auto& local_out = thread_buckets[tid];

                        for (size_t i = begin_idx; i < end_idx; ++i) {
                            float u1 = rng.uniform01();
                            float u2 = rng.uniform01();
                            float cos_theta = 1.0f - u1 * (1.0f - cos_theta_max);
                            float sin_theta = std::sqrt(std::max(0.0f, 1.0f - cos_theta * cos_theta));
                            float phi = 2.0f * PI * u2;

                            glm::vec3 dir = glm::normalize(basis.local(
                                sin_theta * std::cos(phi),
                                sin_theta * std::sin(phi),
                                cos_theta
                            ));

                            Ray ray(L, dir);
                            glm::vec3 flux = base_flux;
                            bool has_refracted = false;

                            constexpr int max_bounces = 8;
                            for (int bounce = 0; bounce < max_bounces; ++bounce) {
                                Hit hit = trace_scene(ray, EPSILON, INF);
                                if (!hit.hit || !hit.material) {
                                    break;
                                }

                                const Material& mat = *hit.material;
                                if (mat.is_dielectric) {
                                    if (!hit.front_face) {
                                        flux *= glm::exp(-mat.absorption_sigma * hit.distance);
                                    }
                                    if (glm::dot(flux, flux) < 1e-14f) {
                                        break;
                                    }

                                    const glm::vec3 n = hit.shading_normal;
                                    const float eta_i = hit.front_face ? 1.0f : mat.ior;
                                    const float eta_t = hit.front_face ? mat.ior : 1.0f;
                                    const float eta = eta_i / eta_t;
                                    const float cos_i = glm::clamp(-glm::dot(ray.direction, n), 0.0f, 1.0f);
                                    const float sin2_t = eta * eta * (1.0f - cos_i * cos_i);
                                    const bool tir = (sin2_t > 1.0f);

                                    float F = 1.0f;
                                    if (!tir) {
                                        float r0 = (eta_i - eta_t) / (eta_i + eta_t);
                                        r0 = r0 * r0;
                                        float cos_x = (eta_i > eta_t)
                                                          ? std::sqrt(std::max(0.0f, 1.0f - sin2_t))
                                                          : cos_i;
                                        float m = 1.0f - cos_x;
                                        F = r0 + (1.0f - r0) * (m * m * m * m * m);
                                    }

                                    if (tir || rng.uniform01() < F) {
                                        glm::vec3 refl_dir = glm::normalize(glm::reflect(ray.direction, n));
                                        ray = Ray(hit.intersection + EPSILON * hit.geo_normal, refl_dir);
                                    } else {
                                        float cos_t = std::sqrt(std::max(0.0f, 1.0f - sin2_t));
                                        glm::vec3 refr_dir = glm::normalize(eta * ray.direction + (eta * cos_i - cos_t) * n);
                                        ray = Ray(hit.intersection - EPSILON * hit.geo_normal, refr_dir);
                                        has_refracted = true;
                                    }
                                    continue;
                                }

                                if (has_refracted &&
                                    std::abs(hit.intersection.y - floor_y) < 0.03f &&
                                    hit.geo_normal.y > 0.5f) {
                                    local_out.push_back(StoredPhoton{hit.intersection.x, hit.intersection.z, flux});
                                    break;
                                }

                                if (mat.reflectivity > 0.5f && mat.roughness < 0.05f) {
                                    flux *= mat.reflectivity;
                                    glm::vec3 refl_dir = glm::normalize(glm::reflect(ray.direction, hit.shading_normal));
                                    ray = Ray(hit.intersection + EPSILON * hit.geo_normal, refl_dir);
                                    continue;
                                }

                                break;
                            }
                        }
                    });
            }
        }

        const float span_x = std::max(max_xz.x - min_xz.x, 1e-5f);
        const float span_z = std::max(max_xz.y - min_xz.y, 1e-5f);

        std::vector<int> row_x_min(static_cast<size_t>(grid_res_z), grid_res_x);
        std::vector<int> row_x_max(static_cast<size_t>(grid_res_z), -1);

        for (const auto& bucket : thread_buckets) {
            for (const auto& p : bucket) {
                if (p.x < min_xz.x || p.x >= max_xz.x || p.z < min_xz.y || p.z >= max_xz.y) {
                    continue;
                }
                int gx = static_cast<int>((p.x - min_xz.x) / span_x * static_cast<float>(grid_res_x));
                int gz = static_cast<int>((p.z - min_xz.y) / span_z * static_cast<float>(grid_res_z));
                gx = glm::clamp(gx, 0, grid_res_x - 1);
                gz = glm::clamp(gz, 0, grid_res_z - 1);
                cells[static_cast<size_t>(gz) * static_cast<size_t>(grid_res_x) + static_cast<size_t>(gx)].push_back(p);
                row_x_min[static_cast<size_t>(gz)] = std::min(row_x_min[static_cast<size_t>(gz)], gx);
                row_x_max[static_cast<size_t>(gz)] = std::max(row_x_max[static_cast<size_t>(gz)], gx);
                ++total_photons;
            }
        }

        if (total_photons > 0) {
            baked_irradiance.assign(static_cast<size_t>(bake_res_x) * static_cast<size_t>(bake_res_z), glm::vec3(0.0f));
            const float r2 = search_radius * search_radius;
            const float inv_r = 1.0f / search_radius;
            const float norm = 3.0f / (PI * r2);

            parallelForChunks(static_cast<size_t>(bake_res_z), static_cast<int>(n_threads),
                [&](size_t z_begin, size_t z_end, uint32_t /*tid*/) {
                    for (size_t iz = z_begin; iz < z_end; ++iz) {
                        const float wz = min_xz.y + ((static_cast<float>(iz) + 0.5f) / static_cast<float>(bake_res_z)) * span_z;
                        const int z0 = glm::clamp(
                            static_cast<int>(std::floor((wz - search_radius - min_xz.y) / span_z * static_cast<float>(grid_res_z))),
                            0, grid_res_z - 1);
                        const int z1 = glm::clamp(
                            static_cast<int>(std::floor((wz + search_radius - min_xz.y) / span_z * static_cast<float>(grid_res_z))),
                            0, grid_res_z - 1);

                        int active_x0 = grid_res_x;
                        int active_x1 = -1;
                        for (int gz = z0; gz <= z1; ++gz) {
                            active_x0 = std::min(active_x0, row_x_min[static_cast<size_t>(gz)]);
                            active_x1 = std::max(active_x1, row_x_max[static_cast<size_t>(gz)]);
                        }
                        if (active_x1 < active_x0) {
                            continue;
                        }

                        const size_t out_row = iz * static_cast<size_t>(bake_res_x);
                        for (int ix = 0; ix < bake_res_x; ++ix) {
                            const float wx = min_xz.x + ((static_cast<float>(ix) + 0.5f) / static_cast<float>(bake_res_x)) * span_x;
                            const int x0 = glm::clamp(
                                static_cast<int>(std::floor((wx - search_radius - min_xz.x) / span_x * static_cast<float>(grid_res_x))),
                                0, grid_res_x - 1);
                            const int x1 = glm::clamp(
                                static_cast<int>(std::floor((wx + search_radius - min_xz.x) / span_x * static_cast<float>(grid_res_x))),
                                0, grid_res_x - 1);

                            if (x1 < active_x0 || x0 > active_x1) {
                                continue;
                            }

                            const int cx0 = std::max(x0, active_x0);
                            const int cx1 = std::min(x1, active_x1);
                            glm::vec3 sum_flux(0.0f);

                            for (int gz = z0; gz <= z1; ++gz) {
                                if (row_x_max[static_cast<size_t>(gz)] < cx0 || row_x_min[static_cast<size_t>(gz)] > cx1) {
                                    continue;
                                }
                                const size_t row_off = static_cast<size_t>(gz) * static_cast<size_t>(grid_res_x);
                                for (int gx = cx0; gx <= cx1; ++gx) {
                                    const auto& cell = cells[row_off + static_cast<size_t>(gx)];
                                    for (const auto& p : cell) {
                                        const float dx = p.x - wx;
                                        const float dz = p.z - wz;
                                        const float d2 = dx * dx + dz * dz;
                                        if (d2 < r2) {
                                            const float d = std::sqrt(d2);
                                            const float w = 1.0f - d * inv_r;
                                            sum_flux += p.flux * w;
                                        }
                                    }
                                }
                            }

                            baked_irradiance[out_row + static_cast<size_t>(ix)] = sum_flux * norm;
                        }
                    }
                });
        }

        // Free cell photon lists after baking into the O(1) bilinear floor texture.
        std::vector<std::vector<StoredPhoton>>().swap(cells);
    }

    glm::vec3 estimateIrradiance(const glm::vec3& hit_pos, const glm::vec3& geo_normal) const {
        if (total_photons == 0 || baked_irradiance.empty() ||
            std::abs(hit_pos.y - floor_y) > 0.03f ||
            geo_normal.y < 0.5f) {
            return glm::vec3(0.0f);
        }

        if (hit_pos.x < min_xz.x || hit_pos.x > max_xz.x ||
            hit_pos.z < min_xz.y || hit_pos.z > max_xz.y) {
            return glm::vec3(0.0f);
        }

        const float span_x = std::max(max_xz.x - min_xz.x, 1e-5f);
        const float span_z = std::max(max_xz.y - min_xz.y, 1e-5f);

        const float fx = glm::clamp(((hit_pos.x - min_xz.x) / span_x) * static_cast<float>(bake_res_x) - 0.5f,
                                    0.0f, static_cast<float>(bake_res_x - 1));
        const float fz = glm::clamp(((hit_pos.z - min_xz.y) / span_z) * static_cast<float>(bake_res_z) - 0.5f,
                                    0.0f, static_cast<float>(bake_res_z - 1));

        const int x0 = static_cast<int>(fx);
        const int z0 = static_cast<int>(fz);
        const int x1 = std::min(x0 + 1, bake_res_x - 1);
        const int z1 = std::min(z0 + 1, bake_res_z - 1);
        const float tx = fx - static_cast<float>(x0);
        const float tz = fz - static_cast<float>(z0);

        const size_t row0 = static_cast<size_t>(z0) * static_cast<size_t>(bake_res_x);
        const size_t row1 = static_cast<size_t>(z1) * static_cast<size_t>(bake_res_x);

        const glm::vec3 c00 = baked_irradiance[row0 + static_cast<size_t>(x0)];
        const glm::vec3 c10 = baked_irradiance[row0 + static_cast<size_t>(x1)];
        const glm::vec3 c01 = baked_irradiance[row1 + static_cast<size_t>(x0)];
        const glm::vec3 c11 = baked_irradiance[row1 + static_cast<size_t>(x1)];

        const glm::vec3 c0 = c00 + tx * (c10 - c00);
        const glm::vec3 c1 = c01 + tx * (c11 - c01);
        return c0 + tz * (c1 - c0);
    }

    size_t storedPhotonCount() const { return total_photons; }
};

#endif /* PHOTON_MAP_H */
