#ifndef CORE_H
#define CORE_H

#ifndef GLM_ENABLE_EXPERIMENTAL
#define GLM_ENABLE_EXPERIMENTAL
#endif

#include "glm/glm.hpp"
#include "glm/gtx/transform.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <vector>

[[maybe_unused]] constexpr float EPSILON = 1e-4f;
[[maybe_unused]] constexpr float PI = 3.14159265358979323846f;
[[maybe_unused]] constexpr float INF = 1e30f;

struct ONB {
    glm::vec3 u;
    glm::vec3 v;
    glm::vec3 w;

    explicit ONB(const glm::vec3& unit_n) {
        w = glm::normalize(unit_n);
        if (w.z < -0.9999999f) {
            u = glm::vec3(0.0f, -1.0f, 0.0f);
            v = glm::vec3(-1.0f, 0.0f, 0.0f);
        } else {
            float a = 1.0f / (1.0f + w.z);
            float b = -w.x * w.y * a;
            u = glm::vec3(1.0f - w.x * w.x * a, b, -w.x);
            v = glm::vec3(b, 1.0f - w.y * w.y * a, -w.y);
        }
    }

    glm::vec3 local(float a, float b, float c) const {
        return a * u + b * v + c * w;
    }
};

class RNG {
private:
    uint64_t state;
    uint64_t inc;

    static inline uint64_t splitmix64(uint64_t x) {
        x += 0x9e3779b97f4a7c15ULL;
        x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
        x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
        return x ^ (x >> 31);
    }

public:
    RNG(uint64_t seed = 1) {
        state = 0ULL;
        inc = (splitmix64(seed ^ 0xda3e39cb94b95bdbULL) << 1u) | 1ULL;
        nextU32();
        state += splitmix64(seed);
        nextU32();
    }

    RNG(uint32_t pixel_idx, uint32_t sample_idx, uint32_t dimension = 0) {
        uint64_t h1 = splitmix64((static_cast<uint64_t>(pixel_idx) << 32) |
                                 static_cast<uint64_t>(sample_idx));
        uint64_t h2 = splitmix64(h1 ^ (static_cast<uint64_t>(dimension) * 0x9e3779b97f4a7c15ULL +
                                       0x517cc1b727220a95ULL));
        state = 0ULL;
        inc = (splitmix64(h2 ^ 0x6c62272e07bb0142ULL) << 1u) | 1ULL;
        nextU32();
        state += h2;
        nextU32();
    }

    uint32_t nextU32() {
        uint64_t oldstate = state;
        state = oldstate * 6364136223846793005ULL + inc;
        uint32_t xorshifted = static_cast<uint32_t>(((oldstate >> 18u) ^ oldstate) >> 27u);
        uint32_t rot = static_cast<uint32_t>(oldstate >> 59u);
        return (xorshifted >> rot) | (xorshifted << ((-rot) & 31u));
    }

    float uniform01() {
        return static_cast<float>(nextU32() >> 8) * (1.0f / 16777216.0f);
    }

    float uniformRange(float a, float b) {
        return a + (b - a) * uniform01();
    }

    glm::vec2 randomInUnitDisk() {
        while (true) {
            float x = uniformRange(-1.0f, 1.0f);
            float y = uniformRange(-1.0f, 1.0f);
            if (x * x + y * y <= 1.0f) {
                return glm::vec2(x, y);
            }
        }
    }

    glm::vec3 randomUnitVector() {
        float z = uniformRange(-1.0f, 1.0f);
        float a = uniformRange(0.0f, 2.0f * PI);
        float r = std::sqrt(std::max(0.0f, 1.0f - z * z));
        return glm::vec3(r * std::cos(a), r * std::sin(a), z);
    }

    glm::vec3 randomInCone(const glm::vec3& unit_dir, float cone_width) {
        if (cone_width <= 0.0f) {
            return glm::normalize(unit_dir);
        }
        ONB basis(unit_dir);
        glm::vec2 disk = randomInUnitDisk() * cone_width;
        return glm::normalize(basis.local(disk.x, disk.y, 1.0f));
    }
};

class Ray {
public:
    glm::vec3 origin{0.0f};
    glm::vec3 direction{0.0f, 0.0f, -1.0f};
    glm::vec3 inv_direction{INF, INF, -1.0f};

    Ray() = default;

    Ray(glm::vec3 origin, glm::vec3 direction)
        : origin(origin), direction(direction) {
        inv_direction.x = (std::abs(direction.x) > 1e-12f)
                              ? (1.0f / direction.x)
                              : (std::signbit(direction.x) ? -INF : INF);
        inv_direction.y = (std::abs(direction.y) > 1e-12f)
                              ? (1.0f / direction.y)
                              : (std::signbit(direction.y) ? -INF : INF);
        inv_direction.z = (std::abs(direction.z) > 1e-12f)
                              ? (1.0f / direction.z)
                              : (std::signbit(direction.z) ? -INF : INF);
    }

    glm::vec3 at(float t) const {
        return origin + t * direction;
    }
};

class Object;
struct Material;

struct Hit {
    bool hit = false;
    bool front_face = true;
    float distance = INF;
    glm::vec3 intersection{0.0f};
    glm::vec3 local_point{0.0f};
    glm::vec3 geo_normal{0.0f, 1.0f, 0.0f};
    glm::vec3 shading_normal{0.0f, 1.0f, 0.0f};
    glm::vec2 uv{0.0f};
    glm::vec3 tangent{1.0f, 0.0f, 0.0f};
    glm::vec3 bitangent{0.0f, 1.0f, 0.0f};
    float handedness = 1.0f;
    Object* object = nullptr;
    const Material* material = nullptr;

    void setNormals(const Ray& r, const glm::vec3& outward_geo_n, const glm::vec3& outward_shade_n) {
        float gn_len2 = glm::dot(outward_geo_n, outward_geo_n);
        glm::vec3 gn = (gn_len2 > 1e-20f) ? (outward_geo_n * (1.0f / std::sqrt(gn_len2)))
                                          : glm::vec3(0.0f, 1.0f, 0.0f);

        float sn_len2 = glm::dot(outward_shade_n, outward_shade_n);
        glm::vec3 sn = (sn_len2 > 1e-20f) ? (outward_shade_n * (1.0f / std::sqrt(sn_len2))) : gn;

        front_face = glm::dot(r.direction, gn) < 0.0f;
        geo_normal = front_face ? gn : -gn;
        shading_normal = front_face ? sn : -sn;

        if (glm::dot(geo_normal, shading_normal) < 0.0f) {
            shading_normal = -shading_normal;
        }
    }
};

struct AABB {
    glm::vec3 min_pt{INF};
    glm::vec3 max_pt{-INF};

    void expand(const glm::vec3& p) {
        min_pt = glm::min(min_pt, p);
        max_pt = glm::max(max_pt, p);
    }

    void expand(const AABB& b) {
        min_pt = glm::min(min_pt, b.min_pt);
        max_pt = glm::max(max_pt, b.max_pt);
    }

    glm::vec3 centroid() const {
        return 0.5f * (min_pt + max_pt);
    }

    float surfaceArea() const {
        if (!valid()) return 0.0f;
        glm::vec3 d = max_pt - min_pt;
        return 2.0f * (d.x * d.y + d.y * d.z + d.z * d.x);
    }

    bool valid() const {
        return min_pt.x <= max_pt.x && min_pt.y <= max_pt.y && min_pt.z <= max_pt.z;
    }

    bool intersect(const Ray& r, float t_min, float t_max, float& t_entry) const {
        if (!valid()) return false;
        for (int i = 0; i < 3; ++i) {
            if (std::abs(r.direction[i]) < 1e-12f) {
                if (r.origin[i] < min_pt[i] || r.origin[i] > max_pt[i]) {
                    return false;
                }
            } else {
                float t0 = (min_pt[i] - r.origin[i]) * r.inv_direction[i];
                float t1 = (max_pt[i] - r.origin[i]) * r.inv_direction[i];
                if (t0 > t1) std::swap(t0, t1);
                t_min = t0 > t_min ? t0 : t_min;
                t_max = t1 < t_max ? t1 : t_max;
                if (t_min > t_max) return false;
            }
        }
        t_entry = t_min;
        return true;
    }

    bool intersect(const Ray& r, float t_min, float t_max) const {
        float t_entry;
        return intersect(r, t_min, t_max, t_entry);
    }
};

#endif /* CORE_H */
