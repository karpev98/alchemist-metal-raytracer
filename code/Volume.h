#ifndef VOLUME_H
#define VOLUME_H

#include "Mesh.h"

#include <algorithm>
#include <cmath>
#include <memory>
#include <vector>

/**
 * Abstract homogeneous Beer-Lambert absorbing volume (T = exp(-sigma_a * d)).
 */
class AbsorbingVolume {
public:
    glm::vec3 sigma_a{0.5f};

    explicit AbsorbingVolume(const glm::vec3& sigma) : sigma_a(sigma) {}
    virtual ~AbsorbingVolume() = default;

    virtual float distanceInside(const Ray& ray, float t_max) const = 0;

    glm::vec3 transmittance(const Ray& ray, float t_max) const {
        float d = distanceInside(ray, t_max);
        return d > 0.0f ? glm::exp(-sigma_a * d) : glm::vec3(1.0f);
    }
};

/**
 * Absorbing medium bounded by a closed watertight triangle Mesh, accelerated by its SAH BVH.
 */
class MeshMedium : public AbsorbingVolume {
public:
    std::shared_ptr<Mesh> boundary_mesh;

    MeshMedium(std::shared_ptr<Mesh> mesh, const glm::vec3& sigma)
        : AbsorbingVolume(sigma), boundary_mesh(std::move(mesh)) {}

    float distanceInside(const Ray& ray, float t_max) const override {
        if (!boundary_mesh || t_max <= 0.0f) {
            return 0.0f;
        }
        if (!boundary_mesh->worldBounds().intersect(ray, 0.0f, t_max)) {
            return 0.0f;
        }

        // Collect all intersections up to INF so parity stays exact when t_max lies inside the mesh.
        thread_local std::vector<float> tls_hits;
        thread_local std::vector<float> tls_unique;
        tls_hits.clear();
        tls_unique.clear();

        boundary_mesh->collectIntervals(ray, INF, tls_hits);
        if (tls_hits.empty()) {
            return 0.0f;
        }

        std::sort(tls_hits.begin(), tls_hits.end());

        tls_unique.reserve(tls_hits.size());
        for (float t : tls_hits) {
            if (t <= EPSILON) {
                continue;
            }
            if (tls_unique.empty() || std::abs(t - tls_unique.back()) >= 1e-4f) {
                tls_unique.push_back(t);
            }
        }
        if (tls_unique.empty()) {
            return 0.0f;
        }

        const bool starts_inside = (tls_unique.size() % 2 == 1);
        float total_dist = 0.0f;
        size_t idx = 0;

        if (starts_inside) {
            float t_exit = std::min(tls_unique[0], t_max);
            if (t_exit > 0.0f) {
                total_dist += t_exit;
            }
            idx = 1;
        }

        for (; idx + 1 < tls_unique.size(); idx += 2) {
            float t_enter = std::max(0.0f, tls_unique[idx]);
            float t_exit = std::min(t_max, tls_unique[idx + 1]);
            if (t_exit > t_enter) {
                total_dist += (t_exit - t_enter);
            }
        }

        return total_dist;
    }
};

/**
 * Control point for a Wyvill metaball smoke volume.
 */
struct SmokeBlob {
    glm::vec3 center{0.0f};
    float radius = 1.0f;
    float weight = 1.0f;
};

/**
 * Absorbing smoke/fog volume defined by Wyvill polynomial metaballs.
 */
class BlobMedium : public AbsorbingVolume {
public:
    struct FastBlob {
        glm::vec3 center{0.0f};
        float r2 = 1.0f;
        float inv_r2 = 1.0f;
        float weight = 1.0f;
    };

    std::vector<SmokeBlob> blobs;
    std::vector<FastBlob> fast_blobs;
    float iso_threshold = 0.2f;
    float step_size = 0.025f;
    bool density_modulated = true;
    AABB bounds;

    BlobMedium(const std::vector<SmokeBlob>& blobs_in,
               const glm::vec3& sigma,
               float iso_threshold_in = 0.2f,
               float step_size_in = 0.025f,
               bool density_modulated_in = true)
        : AbsorbingVolume(sigma),
          blobs(blobs_in),
          iso_threshold(iso_threshold_in),
          step_size(step_size_in),
          density_modulated(density_modulated_in) {
        rebuildBounds();
    }

    void rebuildBounds() {
        bounds = AABB{};
        fast_blobs.clear();
        fast_blobs.reserve(blobs.size());
        for (const auto& b : blobs) {
            glm::vec3 r_vec(b.radius);
            bounds.expand(b.center - r_vec);
            bounds.expand(b.center + r_vec);
            if (b.radius > 0.0f) {
                float r2 = b.radius * b.radius;
                fast_blobs.push_back(FastBlob{b.center, r2, 1.0f / r2, b.weight});
            }
        }
    }

    float distanceInside(const Ray& ray, float t_max) const override {
        if (fast_blobs.empty() || !bounds.valid() || t_max <= 0.0f) {
            return 0.0f;
        }

        float t0 = 0.0f;
        float t1 = t_max;
        for (int axis = 0; axis < 3; ++axis) {
            float inv_d = ray.inv_direction[axis];
            float orig = ray.origin[axis];
            float t_near = (bounds.min_pt[axis] - orig) * inv_d;
            float t_far = (bounds.max_pt[axis] - orig) * inv_d;
            if (t_near > t_far) {
                std::swap(t_near, t_far);
            }
            t0 = std::max(t0, t_near);
            t1 = std::min(t1, t_far);
            if (t0 >= t1) {
                return 0.0f;
            }
        }

        float seg_len = t1 - t0;
        float safe_step = std::max(step_size, 1e-4f);
        int num_steps = std::max(1, static_cast<int>(std::ceil(seg_len / safe_step)));
        float dt = seg_len / static_cast<float>(num_steps);
        float inv_denom = 1.0f / std::max(1.0f - iso_threshold, 1e-4f);

        float optical_path = 0.0f;
        for (int i = 0; i < num_steps; ++i) {
            float t = t0 + (static_cast<float>(i) + 0.5f) * dt;
            glm::vec3 p = ray.at(t);

            float field = 0.0f;
            for (const auto& b : fast_blobs) {
                glm::vec3 diff = p - b.center;
                float d2 = glm::dot(diff, diff);
                if (d2 < b.r2) {
                    float u = 1.0f - d2 * b.inv_r2;
                    field += b.weight * (u * u * u);
                }
            }

            if (field > iso_threshold) {
                if (density_modulated) {
                    float density = glm::clamp((field - iso_threshold) * inv_denom, 0.0f, 1.5f);
                    optical_path += density * dt;
                } else {
                    optical_path += dt;
                }
            }
        }

        return optical_path;
    }
};

#endif /* VOLUME_H */
