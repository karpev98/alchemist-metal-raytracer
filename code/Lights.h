#ifndef LIGHTS_H
#define LIGHTS_H

#include "Shapes.h"

#include <algorithm>
#include <cmath>
#include <memory>

/**
 * Result of sampling a light source from a surface shading point.
 */
struct LightSample {
    glm::vec3 position{0.0f};
    glm::vec3 direction{0.0f, 1.0f, 0.0f};
    float distance = 1.0f;
    glm::vec3 intensity{0.0f};
    const Object* emitter_object = nullptr;
};

/**
 * Abstract base class for point and area light sources.
 */
class Light {
public:
    virtual ~Light() = default;
    virtual LightSample sample(const glm::vec3& shade_point, RNG& rng) const = 0;
    virtual bool isPointLight() const { return false; }
    virtual glm::vec3 getPosition() const { return glm::vec3(0.0f); }
    virtual glm::vec3 getPower() const { return glm::vec3(0.0f); }
    virtual const Object* getEmitterObject() const { return nullptr; }
};

/**
 * Infinitesimal omnidirectional point light source (also emits caustic photons).
 */
class PointLight : public Light {
public:
    glm::vec3 position{0.0f};
    glm::vec3 color{1.0f};
    glm::vec3 power{25.0f};
    float falloff = 0.0f;

    PointLight(const glm::vec3& pos,
               const glm::vec3& color_intensity,
               const glm::vec3& photon_power = glm::vec3(0.0f),
               float falloff_in = 0.0f)
        : position(pos),
          color(color_intensity),
          power((glm::dot(photon_power, photon_power) > 0.0f) ? photon_power : color_intensity * 25.0f),
          falloff(falloff_in) {}

    LightSample sample(const glm::vec3& shade_point, RNG& /*rng*/) const override {
        LightSample s;
        s.position = position;
        glm::vec3 to_light = position - shade_point;
        float dist2 = glm::dot(to_light, to_light);
        float d = std::sqrt(std::max(dist2, 1e-12f));
        s.distance = d;
        s.direction = to_light / d;
        s.intensity = color / (1.0f + falloff * dist2);
        s.emitter_object = nullptr;
        return s;
    }

    bool isPointLight() const override { return true; }
    glm::vec3 getPosition() const override { return position; }
    glm::vec3 getPower() const override { return power; }
};

/**
 * Rectangular area light producing soft shadows via uniform surface point sampling
 * and optionally creating a visible emissive Quad in the scene.
 */
class QuadAreaLight : public Light {
public:
    glm::vec3 corner{0.0f};
    glm::vec3 u_vec{1.0f, 0.0f, 0.0f};
    glm::vec3 v_vec{0.0f, 0.0f, 1.0f};
    glm::vec3 radiance{1.0f};
    glm::vec3 visible_color{1.0f};
    bool two_sided = true;
    float falloff = 0.25f;

    glm::vec3 normal{0.0f, -1.0f, 0.0f};
    float area = 1.0f;

    QuadAreaLight(const glm::vec3& corner_in,
                  const glm::vec3& u_in,
                  const glm::vec3& v_in,
                  const glm::vec3& radiance_in,
                  const glm::vec3& visible_color_in = glm::vec3(-1.0f),
                  bool two_sided_in = true,
                  float falloff_in = 0.25f)
        : corner(corner_in),
          u_vec(u_in),
          v_vec(v_in),
          radiance(radiance_in),
          visible_color((visible_color_in.x < 0.0f || visible_color_in.y < 0.0f || visible_color_in.z < 0.0f)
                            ? radiance_in
                            : visible_color_in),
          two_sided(two_sided_in),
          falloff(falloff_in) {
        glm::vec3 cross_uv = glm::cross(u_vec, v_vec);
        area = glm::length(cross_uv);
        normal = (area > 1e-8f) ? (cross_uv / area) : glm::vec3(0.0f, -1.0f, 0.0f);
    }

    std::shared_ptr<Quad> createEmissiveObject() const {
        Material mat;
        mat.ambient = glm::vec3(0.0f);
        mat.diffuse = glm::vec3(0.0f);
        mat.specular = glm::vec3(0.0f);
        mat.shininess = 0.0f;
        mat.emission = visible_color;
        auto q = std::make_shared<Quad>(corner, u_vec, v_vec, mat);
        emitter_ptr = q.get();
        return q;
    }

    LightSample sample(const glm::vec3& shade_point, RNG& rng) const override {
        float u = rng.uniform01();
        float v = rng.uniform01();
        glm::vec3 sample_pos = corner + u * u_vec + v * v_vec;
        glm::vec3 to_light = sample_pos - shade_point;
        float dist2 = glm::dot(to_light, to_light);
        float d = std::sqrt(std::max(dist2, 1e-12f));
        glm::vec3 dir = to_light / d;

        float cos_light = glm::dot(normal, -dir);
        cos_light = two_sided ? std::abs(cos_light) : std::max(0.0f, cos_light);

        LightSample s;
        s.position = sample_pos;
        s.direction = dir;
        s.distance = d;
        s.intensity = radiance * (cos_light * area / (1.0f + falloff * dist2));
        s.emitter_object = emitter_ptr;
        return s;
    }

    glm::vec3 getPosition() const override { return corner + 0.5f * (u_vec + v_vec); }
    glm::vec3 getPower() const override { return radiance * area * (two_sided ? 2.0f * PI : PI); }
    const Object* getEmitterObject() const override { return emitter_ptr; }

private:
    mutable const Object* emitter_ptr = nullptr;
};

/**
 * Spherical area light producing soft shadows via uniform sampling on the facing hemisphere.
 */
class SphereAreaLight : public Light {
public:
    glm::vec3 center{0.0f};
    float radius = 0.5f;
    glm::vec3 radiance{1.0f};
    glm::vec3 visible_color{1.0f};
    float falloff = 0.25f;

    SphereAreaLight(const glm::vec3& center_in,
                    float radius_in,
                    const glm::vec3& radiance_in,
                    const glm::vec3& visible_color_in = glm::vec3(-1.0f),
                    float falloff_in = 0.25f)
        : center(center_in),
          radius(radius_in),
          radiance(radiance_in),
          visible_color((visible_color_in.x < 0.0f || visible_color_in.y < 0.0f || visible_color_in.z < 0.0f)
                            ? radiance_in
                            : visible_color_in),
          falloff(falloff_in) {}

    std::shared_ptr<Sphere> createEmissiveObject() const {
        Material mat;
        mat.ambient = glm::vec3(0.0f);
        mat.diffuse = glm::vec3(0.0f);
        mat.specular = glm::vec3(0.0f);
        mat.shininess = 0.0f;
        mat.emission = visible_color;
        auto sp = std::make_shared<Sphere>(radius, center, mat);
        emitter_ptr = sp.get();
        return sp;
    }

    LightSample sample(const glm::vec3& shade_point, RNG& rng) const override {
        glm::vec3 to_shade = shade_point - center;
        float dist_center = glm::length(to_shade);
        glm::vec3 n = rng.randomUnitVector();
        if (dist_center > 1e-6f) {
            glm::vec3 axis = to_shade / dist_center;
            if (glm::dot(n, axis) < 0.0f) {
                n = -n;
            }
        }

        glm::vec3 sample_pos = center + radius * n;
        glm::vec3 to_light = sample_pos - shade_point;
        float dist2 = glm::dot(to_light, to_light);
        float d = std::sqrt(std::max(dist2, 1e-12f));
        glm::vec3 dir = to_light / d;

        float cos_light = std::max(0.0f, glm::dot(n, -dir));
        float hemi_area = 2.0f * PI * radius * radius;

        LightSample s;
        s.position = sample_pos;
        s.direction = dir;
        s.distance = d;
        s.intensity = radiance * (cos_light * hemi_area / (1.0f + falloff * dist2));
        s.emitter_object = emitter_ptr;
        return s;
    }

    glm::vec3 getPosition() const override { return center; }
    glm::vec3 getPower() const override { return radiance * (4.0f * PI * radius * radius) * PI; }
    const Object* getEmitterObject() const override { return emitter_ptr; }

private:
    mutable const Object* emitter_ptr = nullptr;
};

#endif /* LIGHTS_H */
