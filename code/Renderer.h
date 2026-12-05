#ifndef Renderer_h
#define Renderer_h

#include "Core.h"
#include "ThreadPool.h"
#include "Image.h"
#include "Material.h"
#include "Camera.h"
#include "Texture.h"
#include "PerlinNoise.h"
#include "BVH.h"
#include "Shapes.h"
#include "Mesh.h"
#include "Lights.h"
#include "Volume.h"
#include "PhotonMap.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <iostream>
#include <memory>
#include <vector>

struct RenderConfig {
    int width = 1280;
    int height = 720;
    int spp = 64;
    int max_depth = 7;
    int num_threads = 0;
    size_t photons_per_target = 600000;
    ToneMapMode tone_map = ToneMapMode::ACES;
    float exposure = 1.0f;
    bool show_progress = true;
    bool adaptive_sampling = true;
    int adaptive_min_spp = 32;
    int adaptive_step = 16;
    float adaptive_tolerance = 0.012f;
};

struct Scene {
    Camera camera;
    std::vector<std::shared_ptr<Object>> bounded_objects;
    std::vector<std::shared_ptr<Object>> infinite_objects;
    std::vector<uint32_t> transparent_glass_indices;
    SAHBVH tlas;
    std::vector<std::shared_ptr<Light>> lights;
    std::vector<std::shared_ptr<AbsorbingVolume>> volumes;
    std::shared_ptr<EnvironmentMap> env_map;
    glm::vec3 background_color{0.0f};
    glm::vec3 ambient_light{0.06f, 0.06f, 0.07f};

    CausticPhotonMap photon_map;
    std::vector<CausticTarget> caustic_targets;
    bool enable_photons = false;
    float floor_y = 0.0f;
    glm::vec2 floor_min_xz{-8.0f, -8.0f};
    glm::vec2 floor_max_xz{8.0f, 8.0f};
    float photon_radius = 0.14f;
    int photon_grid_res = 512;

    void addObject(const std::shared_ptr<Object>& obj) {
        if (!obj) return;
        if (obj->isInfinite()) {
            infinite_objects.push_back(obj);
        } else {
            bounded_objects.push_back(obj);
        }
    }

    void addLight(const std::shared_ptr<Light>& light) {
        if (light) lights.push_back(light);
    }

    void addAreaLight(const std::shared_ptr<QuadAreaLight>& light) {
        if (!light) return;
        lights.push_back(light);
        addObject(light->createEmissiveObject());
    }

    void addAreaLight(const std::shared_ptr<SphereAreaLight>& light) {
        if (!light) return;
        lights.push_back(light);
        addObject(light->createEmissiveObject());
    }

    void addVolume(const std::shared_ptr<AbsorbingVolume>& vol) {
        if (vol) volumes.push_back(vol);
    }

    void addCausticTarget(const glm::vec3& center, float radius) {
        caustic_targets.push_back(CausticTarget{center, radius});
    }

    void buildAcceleration(const RenderConfig& cfg) {
        std::vector<AABB> bounds;
        bounds.reserve(bounded_objects.size());
        transparent_glass_indices.clear();
        for (size_t i = 0; i < bounded_objects.size(); ++i) {
            bounds.push_back(bounded_objects[i]->worldBounds());
            const Material& m = bounded_objects[i]->material;
            if (m.is_dielectric && !m.cast_caustic) {
                transparent_glass_indices.push_back(static_cast<uint32_t>(i));
            }
        }
        tlas.build(bounds);

        if (enable_photons) {
            if (caustic_targets.empty()) {
                for (const auto& obj : bounded_objects) {
                    if (obj->material.is_dielectric && obj->material.cast_caustic) {
                        AABB b = obj->worldBounds();
                        if (b.valid()) {
                            glm::vec3 c = b.centroid();
                            float r = 0.5f * glm::length(b.max_pt - b.min_pt);
                            caustic_targets.push_back(CausticTarget{c, r});
                        }
                    }
                }
            }
            if (!caustic_targets.empty()) {
                photon_map.configureFloorGrid(
                    floor_y, floor_min_xz, floor_max_xz,
                    photon_grid_res, photon_grid_res, photon_radius
                );
                int nthreads = static_cast<int>(resolveThreadCount(cfg.num_threads));
                photon_map.build(
                    lights, caustic_targets, cfg.photons_per_target, nthreads,
                    [this](const Ray& r, float t_min, float t_max) -> Hit {
                        return this->intersect(r, t_min, t_max);
                    }
                );
            }
        }
    }

    Hit intersect(const Ray& ray, float t_min = EPSILON, float t_max = INF) const {
        Hit closest;
        closest.hit = false;
        closest.distance = t_max;

        float cur_t_max = t_max;
        if (!bounded_objects.empty()) {
            tlas.intersectClosest(ray, t_min, cur_t_max,
                [&](uint32_t obj_idx, float q_min, float& q_max) -> bool {
                    Hit h = bounded_objects[obj_idx]->intersect(ray, q_min, q_max);
                    if (h.hit && h.distance < q_max) {
                        q_max = h.distance;
                        closest = h;
                        return true;
                    }
                    return false;
                }
            );
        }

        for (const auto& inf_obj : infinite_objects) {
            Hit h = inf_obj->intersect(ray, t_min, cur_t_max);
            if (h.hit && h.distance < cur_t_max) {
                cur_t_max = h.distance;
                closest = h;
            }
        }

        return closest;
    }

    glm::vec3 shadowTransmittance(const Ray& shadow_ray, float max_dist,
                                  const Object* ignore_emitter = nullptr) const {
        const float limit = max_dist - EPSILON;
        if (limit <= EPSILON) {
            glm::vec3 vt(1.0f);
            for (const auto& vol : volumes) {
                vt *= vol->transmittance(shadow_ray, max_dist);
            }
            return vt;
        }

        // Check infinite blockers first
        for (const auto& inf_obj : infinite_objects) {
            if (inf_obj.get() == ignore_emitter) continue;
            if (!inf_obj->material.is_dielectric || inf_obj->material.cast_caustic) {
                if (inf_obj->intersectAny(shadow_ray, EPSILON, limit)) {
                    return glm::vec3(0.0f);
                }
            }
        }

        // Front-to-back TLAS early-exit against opaque & cast_caustic blockers
        if (!bounded_objects.empty()) {
            const bool blocked = tlas.intersectAny(shadow_ray, EPSILON, limit,
                [&](uint32_t obj_idx, float q_min, float q_max) -> bool {
                    const Object* obj = bounded_objects[obj_idx].get();
                    if (obj == ignore_emitter) return false;
                    if (!obj->material.is_dielectric || obj->material.cast_caustic) {
                        return obj->intersectAny(shadow_ray, q_min, q_max);
                    }
                    return false;
                }
            );
            if (blocked) return glm::vec3(0.0f);
        }

        glm::vec3 transmittance(1.0f);

        // Non-caustic dielectrics attenuate shadow via Fresnel (1-F0)^2 * exp(-sigma * d)
        if (!transparent_glass_indices.empty()) {
            thread_local std::vector<float> t_hits;
            thread_local std::vector<float> clean_hits;
            for (uint32_t idx : transparent_glass_indices) {
                const Object* obj = bounded_objects[idx].get();
                if (obj == ignore_emitter) continue;
                if (!obj->worldBounds().intersect(shadow_ray, EPSILON, limit)) continue;

                t_hits.clear();
                obj->collectIntervals(shadow_ray, INF, t_hits);
                if (t_hits.empty()) continue;

                std::sort(t_hits.begin(), t_hits.end());
                clean_hits.clear();
                for (float t : t_hits) {
                    if (t > 0.0f && (clean_hits.empty() || std::abs(t - clean_hits.back()) > 1e-4f)) {
                        clean_hits.push_back(t);
                    }
                }

                float d_inside = 0.0f;
                size_t k = 0;
                if (clean_hits.size() % 2 == 1) {
                    float t_exit = std::min(clean_hits[0], limit);
                    if (t_exit > EPSILON) d_inside += t_exit;
                    k = 1;
                }
                for (; k + 1 < clean_hits.size(); k += 2) {
                    float t0 = std::max(EPSILON, clean_hits[k]);
                    float t1 = std::min(limit, clean_hits[k + 1]);
                    if (t1 > t0) d_inside += (t1 - t0);
                }

                if (d_inside > 0.0f) {
                    float f0 = (obj->material.ior - 1.0f) / (obj->material.ior + 1.0f);
                    f0 = f0 * f0;
                    float fresnel_pass = (1.0f - f0) * (1.0f - f0);
                    transmittance *= fresnel_pass * glm::exp(-obj->material.absorption_sigma * d_inside);
                }
            }
        }

        for (const auto& vol : volumes) {
            transmittance *= vol->transmittance(shadow_ray, max_dist);
        }

        return transmittance;
    }
};

class Renderer {
public:
    glm::vec3 traceRay(const Scene& scene, const Ray& ray, int depth, int max_depth, RNG& rng) const {
        if (depth > max_depth) {
            return glm::vec3(0.0f);
        }

        Hit hit = scene.intersect(ray, EPSILON, INF);
        float vol_dist = hit.hit ? hit.distance : INF;

        glm::vec3 vol_transmittance(1.0f);
        for (const auto& vol : scene.volumes) {
            vol_transmittance *= vol->transmittance(ray, vol_dist);
        }

        if (!hit.hit) {
            glm::vec3 bg = (scene.env_map && scene.env_map->valid())
                ? scene.env_map->sample(ray.direction)
                : scene.background_color;
            return bg * vol_transmittance;
        }

        const Material& mat = *(hit.material);
        glm::vec3 emission = mat.emission;

        glm::vec3 kd = mat.diffuse;
        glm::vec3 ks = mat.specular;
        float shininess = mat.shininess;
        glm::vec3 shading_n = hit.shading_normal;

        if (mat.albedo_map && mat.albedo_map->valid()) {
            kd *= mat.albedo_map->sample(hit.uv * mat.uv_scale);
        }

        if (mat.procedural_type != ProceduralType::NONE) {
            glm::mat3 norm_mat = hit.object ? hit.object->normal_matrix : glm::mat3(1.0f);
            PerlinNoise::evaluateProcedural(
                mat, hit.local_point, hit.geo_normal, norm_mat,
                kd, ks, shininess, shading_n
            );
        }

        // Dielectric glass (Snell + Schlick Fresnel + Beer-Lambert RGB absorption)
        if (mat.is_dielectric) {
            glm::vec3 beer(1.0f);
            if (!hit.front_face) {
                beer = glm::exp(-mat.absorption_sigma * hit.distance);
            }

            float eta = hit.front_face ? (1.0f / mat.ior) : mat.ior;
            glm::vec3 N = glm::normalize(shading_n);
            glm::vec3 I = glm::normalize(ray.direction);
            float cos_i = glm::clamp(glm::dot(-I, N), 0.0f, 1.0f);
            float sin2_t = eta * eta * (1.0f - cos_i * cos_i);

            glm::vec3 R_dir = glm::normalize(glm::reflect(I, N));
            if (glm::dot(R_dir, hit.geo_normal) <= 0.0f) {
                R_dir = glm::normalize(R_dir - 2.0f * glm::dot(R_dir, hit.geo_normal) * hit.geo_normal);
            }
            Ray refl_ray(hit.intersection + EPSILON * hit.geo_normal, R_dir);

            float r0 = (1.0f - mat.ior) / (1.0f + mat.ior);
            r0 = r0 * r0;

            glm::vec3 glass_col(0.0f);
            if (sin2_t >= 1.0f) {
                glass_col = traceRay(scene, refl_ray, depth + 1, max_depth, rng);
            } else {
                float cos_t = std::sqrt(std::max(0.0f, 1.0f - sin2_t));
                float cos_x = hit.front_face ? cos_i : cos_t;
                float F = r0 + (1.0f - r0) * std::pow(1.0f - cos_x, 5.0f);

                glm::vec3 T_dir = glm::normalize(eta * I + (eta * cos_i - cos_t) * N);
                Ray refr_ray(hit.intersection - EPSILON * hit.geo_normal, T_dir);

                if (depth < 2) {
                    glm::vec3 c_refl = traceRay(scene, refl_ray, depth + 1, max_depth, rng);
                    glm::vec3 c_refr = traceRay(scene, refr_ray, depth + 1, max_depth, rng);
                    glass_col = F * c_refl + (1.0f - F) * c_refr;
                } else {
                    if (rng.uniform01() < F) {
                        glass_col = traceRay(scene, refl_ray, depth + 1, max_depth, rng);
                    } else {
                        glass_col = traceRay(scene, refr_ray, depth + 1, max_depth, rng);
                    }
                }
            }

            return (emission + glass_col * beer) * vol_transmittance;
        }

        // Purely emissive light source surface
        if (glm::dot(emission, emission) > 0.0f &&
            glm::dot(kd, kd) < 1e-6f &&
            glm::dot(ks, ks) < 1e-6f &&
            mat.reflectivity <= 0.0f) {
            return emission * vol_transmittance;
        }

        glm::vec3 N = glm::normalize(shading_n);
        glm::vec3 V = glm::normalize(-ray.direction);

        glm::vec3 amb_base = (glm::dot(mat.ambient, mat.ambient) > 0.0f &&
                              !mat.albedo_map &&
                              mat.procedural_type == ProceduralType::NONE)
                                 ? mat.ambient
                                 : kd;
        glm::vec3 direct = scene.ambient_light * amb_base;

        for (const auto& light : scene.lights) {
            LightSample ls = light->sample(hit.intersection, rng);
            float NdotL = glm::dot(N, ls.direction);
            float geo_NdotL = glm::dot(hit.geo_normal, ls.direction);
            if (NdotL <= 0.0f || geo_NdotL <= 0.0f) continue;

            Ray shadow_ray(hit.intersection + EPSILON * hit.geo_normal, ls.direction);
            glm::vec3 vis = scene.shadowTransmittance(shadow_ray, ls.distance, ls.emitter_object);
            if (vis.x <= 0.0f && vis.y <= 0.0f && vis.z <= 0.0f) continue;

            glm::vec3 contrib = kd * NdotL;
            if (shininess > 0.0f && (ks.x > 0.0f || ks.y > 0.0f || ks.z > 0.0f)) {
                glm::vec3 R_l = glm::reflect(-ls.direction, N);
                float spec_dot = std::max(0.0f, glm::dot(R_l, V));
                if (spec_dot > 0.0f) {
                    contrib += ks * std::pow(spec_dot, shininess);
                }
            }
            direct += vis * ls.intensity * contrib;
        }

        if (scene.enable_photons) {
            glm::vec3 caustic_irr = scene.photon_map.estimateIrradiance(hit.intersection, hit.geo_normal);
            direct += (kd / PI) * caustic_irr;
        }

        glm::vec3 result = emission + direct;
        if (mat.reflectivity > 0.0f) {
            glm::vec3 R_dir = glm::normalize(glm::reflect(-V, N));
            if (mat.roughness > 0.0f) {
                R_dir = rng.randomInCone(R_dir, mat.roughness);
            }
            if (glm::dot(R_dir, hit.geo_normal) <= 0.0f) {
                R_dir = glm::normalize(R_dir - 2.0f * glm::dot(R_dir, hit.geo_normal) * hit.geo_normal);
            }
            Ray refl_ray(hit.intersection + EPSILON * hit.geo_normal, R_dir);
            glm::vec3 refl_col = traceRay(scene, refl_ray, depth + 1, max_depth, rng);
            result = emission + (1.0f - mat.reflectivity) * direct + mat.reflectivity * refl_col;
        }

        return result * vol_transmittance;
    }

    Image render(const Scene& scene, const RenderConfig& cfg,
                 uint64_t* out_total_samples = nullptr) const {
        Image image(cfg.width, cfg.height);
        const int nthreads = static_cast<int>(resolveThreadCount(cfg.num_threads));
        const bool use_adaptive = cfg.adaptive_sampling && cfg.spp >= 32;
        const int min_spp = std::max(16, cfg.adaptive_min_spp);
        const int step_spp = std::max(1, cfg.adaptive_step);
        std::atomic<uint64_t> total_samples{0};

        parallelForTiles(
            cfg.width, cfg.height, 8, nthreads,
            [&](int x0, int y0, int x1, int y1, uint32_t /*tid*/) {
                uint64_t tile_samples = 0;
                for (int y = y0; y < y1; ++y) {
                    for (int x = x0; x < x1; ++x) {
                        const uint32_t pixel_idx = static_cast<uint32_t>(y * cfg.width + x);
                        glm::vec3 accum(0.0f);
                        float mean_lum = 0.0f;
                        float m2 = 0.0f;
                        int samples_taken = cfg.spp;

                        for (int s = 0; s < cfg.spp; ++s) {
                            RNG rng(pixel_idx, static_cast<uint32_t>(s));
                            Ray ray = use_adaptive
                                ? scene.camera.generateRay(x, y, s % 16, 16, rng)
                                : scene.camera.generateRay(x, y, s, cfg.spp, rng);

                            glm::vec3 c = traceRay(scene, ray, 0, cfg.max_depth, rng);
                            if (std::isfinite(c.x) && std::isfinite(c.y) && std::isfinite(c.z)) {
                                c = glm::clamp(c, glm::vec3(0.0f), glm::vec3(30.0f));
                            } else {
                                c = glm::vec3(0.0f);
                            }
                            accum += c;

                            if (use_adaptive) {
                                const int n = s + 1;
                                const glm::vec3 compressed = c / (glm::vec3(1.0f) + c);
                                const float lum = glm::dot(compressed, glm::vec3(0.2126f, 0.7152f, 0.0722f));
                                const float delta = lum - mean_lum;
                                mean_lum += delta / static_cast<float>(n);
                                const float delta2 = lum - mean_lum;
                                m2 += delta * delta2;

                                if (n >= min_spp && n < cfg.spp && (n % step_spp == 0)) {
                                    const float variance = m2 / static_cast<float>(n - 1);
                                    const float std_err = std::sqrt(std::max(0.0f, variance) / static_cast<float>(n));
                                    if (1.96f * std_err <= cfg.adaptive_tolerance * std::max(mean_lum, 0.05f)) {
                                        samples_taken = n;
                                        break;
                                    }
                                }
                            }
                        }
                        tile_samples += static_cast<uint64_t>(samples_taken);
                        image.setLinearPixel(x, y, accum / static_cast<float>(samples_taken));
                    }
                }
                total_samples.fetch_add(tile_samples, std::memory_order_relaxed);
            },
            cfg.show_progress
        );

        if (out_total_samples) {
            *out_total_samples = total_samples.load(std::memory_order_relaxed);
        }

        image.finalize(cfg.tone_map, cfg.exposure, 2.2f);
        return image;
    }
};

#endif /* Renderer_h */
