#ifndef SHAPES_H
#define SHAPES_H

#include "Core.h"
#include "Material.h"
#include "Texture.h"

#include <algorithm>
#include <cmath>
#include <vector>

class Object {
public:
    glm::vec3 color{1.0f};
    Material material;

    glm::mat4 transform{1.0f};
    glm::mat4 inv_transform{1.0f};
    glm::mat3 normal_matrix{1.0f};
    bool has_transform = false;

    virtual ~Object() = default;

    void setTransform(const glm::mat4& M) {
        transform = M;
        inv_transform = glm::inverse(M);
        normal_matrix = glm::transpose(glm::mat3(inv_transform));
        has_transform = true;
    }

    Material getMaterial() const { return material; }
    void setMaterial(const Material& m) { material = m; }

    virtual bool isInfinite() const { return false; }
    virtual AABB worldBounds() const = 0;
    virtual Hit intersect(const Ray& ray, float t_min = EPSILON, float t_max = INF) const = 0;
    virtual bool intersectAny(const Ray& ray, float t_min = EPSILON, float t_max = INF) const {
        return intersect(ray, t_min, t_max).hit;
    }
    virtual void collectIntervals(const Ray& ray, float t_max, std::vector<float>& out_t) const {
        (void)ray;
        (void)t_max;
        (void)out_t;
    }

    static glm::vec3 applyNormalMap(const Material& mat,
                                    const glm::vec2& uv,
                                    const glm::vec3& T_w,
                                    const glm::vec3& B_w,
                                    const glm::vec3& N_w) {
        if (!mat.normal_map || !mat.normal_map->valid()) return N_w;
        const glm::vec3 c = mat.normal_map->sample(uv * mat.uv_scale);
        glm::vec3 n_ts = 2.0f * c - 1.0f;
        n_ts.x *= mat.normal_strength;
        n_ts.y *= mat.normal_strength;
        const float len2 = glm::dot(n_ts, n_ts);
        if (len2 < 1e-12f) return N_w;
        n_ts /= std::sqrt(len2);
        const glm::vec3 world_n = T_w * n_ts.x + B_w * n_ts.y + N_w * n_ts.z;
        const float wlen2 = glm::dot(world_n, world_n);
        return (wlen2 > 1e-12f) ? (world_n / std::sqrt(wlen2)) : N_w;
    }

protected:
    struct LocalRayInfo {
        Ray ray;
        float scale_len;
        float t_min;
        float t_max;
    };

    LocalRayInfo toLocalRay(const Ray& r, float t_min, float t_max) const {
        if (!has_transform) {
            return {r, 1.0f, t_min, t_max};
        }
        const glm::vec3 o_local = glm::vec3(inv_transform * glm::vec4(r.origin, 1.0f));
        const glm::vec3 d_local_raw = glm::vec3(inv_transform * glm::vec4(r.direction, 0.0f));
        float scale_len = glm::length(d_local_raw);
        if (scale_len < 1e-12f) scale_len = 1e-12f;
        const glm::vec3 d_local = d_local_raw / scale_len;
        const float t_min_local = t_min * scale_len;
        const float t_max_local = (t_max >= INF * 0.5f) ? INF : (t_max * scale_len);
        return {Ray(o_local, d_local), scale_len, t_min_local, t_max_local};
    }

    AABB transformAABB(const AABB& local_box) const {
        if (!has_transform || !local_box.valid()) return local_box;
        AABB world_box;
        for (int ix = 0; ix < 2; ++ix) {
            for (int iy = 0; iy < 2; ++iy) {
                for (int iz = 0; iz < 2; ++iz) {
                    const glm::vec3 corner(
                        ix ? local_box.max_pt.x : local_box.min_pt.x,
                        iy ? local_box.max_pt.y : local_box.min_pt.y,
                        iz ? local_box.max_pt.z : local_box.min_pt.z
                    );
                    world_box.expand(glm::vec3(transform * glm::vec4(corner, 1.0f)));
                }
            }
        }
        return world_box;
    }

    static glm::vec3 safeNormalize(const glm::vec3& v, const glm::vec3& fallback) {
        const float l2 = glm::dot(v, v);
        return (l2 > 1e-12f) ? (v / std::sqrt(l2)) : fallback;
    }

    void finalizeHit(Hit& hit,
                     const Ray& world_ray,
                     float t_local,
                     float scale_len,
                     const glm::vec3& p_local,
                     const glm::vec3& geo_n_local,
                     const glm::vec3& shade_n_local,
                     const glm::vec3& T_local,
                     const glm::vec3& B_local,
                     const glm::vec2& uv,
                     const Material& mat) const {
        hit.hit = true;
        hit.distance = t_local / scale_len;
        hit.intersection = world_ray.at(hit.distance);
        hit.local_point = p_local;
        hit.uv = uv;
        hit.object = const_cast<Object*>(this);
        hit.material = &mat;

        const glm::vec3 N_geo_w = has_transform
            ? safeNormalize(normal_matrix * geo_n_local, glm::vec3(0.0f, 1.0f, 0.0f))
            : safeNormalize(geo_n_local, glm::vec3(0.0f, 1.0f, 0.0f));
        const glm::vec3 N_w = has_transform
            ? safeNormalize(normal_matrix * shade_n_local, N_geo_w)
            : safeNormalize(shade_n_local, N_geo_w);
        const glm::vec3 T_w_raw = has_transform
            ? glm::vec3(transform * glm::vec4(T_local, 0.0f))
            : T_local;
        const glm::vec3 B_w_raw = has_transform
            ? glm::vec3(transform * glm::vec4(B_local, 0.0f))
            : B_local;

        glm::vec3 T_w = T_w_raw - N_w * glm::dot(N_w, T_w_raw);
        if (glm::dot(T_w, T_w) < 1e-10f) {
            ONB onb(N_w);
            T_w = onb.u;
        } else {
            T_w = glm::normalize(T_w);
        }

        const float w = (glm::dot(glm::cross(N_w, T_w), B_w_raw) < 0.0f) ? -1.0f : 1.0f;
        const glm::vec3 B_w = w * glm::cross(N_w, T_w);

        hit.tangent = T_w;
        hit.bitangent = B_w;
        hit.handedness = w;

        const glm::vec3 mapped_N_w = applyNormalMap(mat, uv, T_w, B_w, N_w);
        hit.setNormals(world_ray, N_geo_w, mapped_N_w);
    }
};

class Sphere : public Object {
public:
    float radius = 1.0f;
    glm::vec3 center{0.0f};

    Sphere(float radius, glm::vec3 center, glm::vec3 color)
        : radius(radius), center(center) {
        this->color = color;
        this->material.diffuse = color;
    }

    Sphere(float radius, glm::vec3 center, Material mat)
        : radius(radius), center(center) {
        this->material = mat;
        this->color = mat.diffuse;
    }

    AABB worldBounds() const override {
        AABB local;
        local.min_pt = center - glm::vec3(radius);
        local.max_pt = center + glm::vec3(radius);
        return transformAABB(local);
    }

    Hit intersect(const Ray& ray, float t_min = EPSILON, float t_max = INF) const override {
        Hit hit;
        const LocalRayInfo info = toLocalRay(ray, t_min, t_max);

        const glm::vec3 oc = info.ray.origin - center;
        const float a = glm::dot(info.ray.direction, info.ray.direction);
        const float half_b = glm::dot(oc, info.ray.direction);
        const float c = glm::dot(oc, oc) - radius * radius;
        const float disc = half_b * half_b - a * c;
        if (disc < 0.0f) return hit;

        const float sqrt_d = std::sqrt(disc);
        const float inv_a = 1.0f / a;
        const float t0 = (-half_b - sqrt_d) * inv_a;
        const float t1 = (-half_b + sqrt_d) * inv_a;

        float t_local = -1.0f;
        if (t0 >= info.t_min && t0 <= info.t_max) {
            t_local = t0;
        } else if (t1 >= info.t_min && t1 <= info.t_max) {
            t_local = t1;
        } else {
            return hit;
        }

        const glm::vec3 p_local = info.ray.at(t_local);
        const glm::vec3 n_local = safeNormalize(p_local - center, glm::vec3(0.0f, 1.0f, 0.0f));

        // Spherical UVs: +v toward north pole (+Y), +u wraps counterclockwise around +Y (right when facing +Z)
        const float theta = std::acos(glm::clamp(n_local.y, -1.0f, 1.0f));
        const float phi = std::atan2(-n_local.z, n_local.x);
        const float u = (phi + PI) / (2.0f * PI);
        const float v = 1.0f - theta / PI;

        glm::vec3 T_local(n_local.z, 0.0f, -n_local.x);
        if (glm::dot(T_local, T_local) < 1e-10f) {
            T_local = glm::vec3(1.0f, 0.0f, 0.0f);
        } else {
            T_local = glm::normalize(T_local);
        }
        const glm::vec3 B_local = glm::cross(n_local, T_local);

        finalizeHit(hit, ray, t_local, info.scale_len, p_local, n_local, n_local, T_local, B_local, glm::vec2(u, v), material);
        return hit;
    }

    bool intersectAny(const Ray& ray, float t_min = EPSILON, float t_max = INF) const override {
        const LocalRayInfo info = toLocalRay(ray, t_min, t_max);
        const glm::vec3 oc = info.ray.origin - center;
        const float a = glm::dot(info.ray.direction, info.ray.direction);
        const float half_b = glm::dot(oc, info.ray.direction);
        const float c = glm::dot(oc, oc) - radius * radius;
        const float disc = half_b * half_b - a * c;
        if (disc < 0.0f) return false;
        const float sqrt_d = std::sqrt(disc);
        const float inv_a = 1.0f / a;
        const float t0 = (-half_b - sqrt_d) * inv_a;
        if (t0 >= info.t_min && t0 <= info.t_max) return true;
        const float t1 = (-half_b + sqrt_d) * inv_a;
        return (t1 >= info.t_min && t1 <= info.t_max);
    }

    void collectIntervals(const Ray& ray, float t_max, std::vector<float>& out_t) const override {
        const LocalRayInfo info = toLocalRay(ray, 0.0f, t_max);
        const glm::vec3 oc = info.ray.origin - center;
        const float a = glm::dot(info.ray.direction, info.ray.direction);
        const float half_b = glm::dot(oc, info.ray.direction);
        const float c = glm::dot(oc, oc) - radius * radius;
        const float disc = half_b * half_b - a * c;
        if (disc < 0.0f) return;

        const float sqrt_d = std::sqrt(disc);
        const float inv_a = 1.0f / a;
        const float t0 = (-half_b - sqrt_d) * inv_a;
        const float t1 = (-half_b + sqrt_d) * inv_a;

        if (t0 >= 0.0f && t0 <= info.t_max) {
            out_t.push_back(t0 / info.scale_len);
        }
        if (t1 >= 0.0f && t1 <= info.t_max && t1 > t0 + 1e-6f) {
            out_t.push_back(t1 / info.scale_len);
        }
    }
};

class Plane : public Object {
public:
    glm::vec3 point{0.0f};
    glm::vec3 normal{0.0f, 1.0f, 0.0f};
    glm::vec3 tangent{1.0f, 0.0f, 0.0f};
    glm::vec3 bitangent{0.0f, 0.0f, -1.0f};

    Plane(glm::vec3 point, glm::vec3 normal_in, Material mat)
        : point(point) {
        this->material = mat;
        this->color = mat.diffuse;
        this->normal = safeNormalize(normal_in, glm::vec3(0.0f, 1.0f, 0.0f));
        const glm::vec3 up_ref = (std::abs(this->normal.y) < 0.99f)
            ? glm::vec3(0.0f, 1.0f, 0.0f)
            : glm::vec3(0.0f, 0.0f, -1.0f);
        this->tangent = glm::normalize(glm::cross(up_ref, this->normal));
        this->bitangent = glm::cross(this->normal, this->tangent);
    }

    bool isInfinite() const override { return true; }

    AABB worldBounds() const override {
        return AABB{glm::vec3(-INF), glm::vec3(INF)};
    }

    Hit intersect(const Ray& ray, float t_min = EPSILON, float t_max = INF) const override {
        Hit hit;
        const LocalRayInfo info = toLocalRay(ray, t_min, t_max);

        const float denom = glm::dot(info.ray.direction, normal);
        if (std::abs(denom) < 1e-7f) return hit;

        const float t_local = glm::dot(point - info.ray.origin, normal) / denom;
        if (t_local < info.t_min || t_local > info.t_max) return hit;

        const glm::vec3 p_local = info.ray.at(t_local);
        const glm::vec3 rel = p_local - point;
        const glm::vec2 uv(glm::dot(rel, tangent), glm::dot(rel, bitangent));

        finalizeHit(hit, ray, t_local, info.scale_len, p_local, normal, normal, tangent, bitangent, uv, material);
        return hit;
    }

    bool intersectAny(const Ray& ray, float t_min = EPSILON, float t_max = INF) const override {
        const LocalRayInfo info = toLocalRay(ray, t_min, t_max);
        const float denom = glm::dot(info.ray.direction, normal);
        if (std::abs(denom) < 1e-7f) return false;
        const float t_local = glm::dot(point - info.ray.origin, normal) / denom;
        return (t_local >= info.t_min && t_local <= info.t_max);
    }
};

class Quad : public Object {
public:
    glm::vec3 corner{0.0f};
    glm::vec3 u_vec{1.0f, 0.0f, 0.0f};
    glm::vec3 v_vec{0.0f, 1.0f, 0.0f};
    glm::vec3 normal{0.0f, 0.0f, 1.0f};
    glm::vec3 tangent{1.0f, 0.0f, 0.0f};
    glm::vec3 bitangent{0.0f, 1.0f, 0.0f};
    glm::vec3 w_vec{0.0f, 0.0f, 1.0f};

    Quad(glm::vec3 corner, glm::vec3 u_vec, glm::vec3 v_vec, Material mat)
        : corner(corner), u_vec(u_vec), v_vec(v_vec) {
        this->material = mat;
        this->color = mat.diffuse;
        const glm::vec3 n_raw = glm::cross(u_vec, v_vec);
        const float n_len2 = glm::dot(n_raw, n_raw);
        if (n_len2 > 1e-12f) {
            normal = n_raw / std::sqrt(n_len2);
            w_vec = n_raw / n_len2;
        } else {
            normal = glm::vec3(0.0f, 0.0f, 1.0f);
            w_vec = normal;
        }
        tangent = safeNormalize(u_vec, glm::vec3(1.0f, 0.0f, 0.0f));
        bitangent = safeNormalize(v_vec, glm::vec3(0.0f, 1.0f, 0.0f));
    }

    AABB worldBounds() const override {
        AABB local;
        local.expand(corner);
        local.expand(corner + u_vec);
        local.expand(corner + v_vec);
        local.expand(corner + u_vec + v_vec);
        local.min_pt -= glm::vec3(1e-4f);
        local.max_pt += glm::vec3(1e-4f);
        return transformAABB(local);
    }

    Hit intersect(const Ray& ray, float t_min = EPSILON, float t_max = INF) const override {
        Hit hit;
        const LocalRayInfo info = toLocalRay(ray, t_min, t_max);

        const float denom = glm::dot(info.ray.direction, normal);
        if (std::abs(denom) < 1e-7f) return hit;

        const float t_local = glm::dot(corner - info.ray.origin, normal) / denom;
        if (t_local < info.t_min || t_local > info.t_max) return hit;

        const glm::vec3 p_local = info.ray.at(t_local);
        const glm::vec3 planar = p_local - corner;
        const float alpha = glm::dot(w_vec, glm::cross(planar, v_vec));
        const float beta = glm::dot(w_vec, glm::cross(u_vec, planar));

        if (alpha < 0.0f || alpha > 1.0f || beta < 0.0f || beta > 1.0f) {
            return hit;
        }

        finalizeHit(hit, ray, t_local, info.scale_len, p_local, normal, normal, tangent, bitangent, glm::vec2(alpha, beta), material);
        return hit;
    }

    bool intersectAny(const Ray& ray, float t_min = EPSILON, float t_max = INF) const override {
        const LocalRayInfo info = toLocalRay(ray, t_min, t_max);
        const float denom = glm::dot(info.ray.direction, normal);
        if (std::abs(denom) < 1e-7f) return false;
        const float t_local = glm::dot(corner - info.ray.origin, normal) / denom;
        if (t_local < info.t_min || t_local > info.t_max) return false;
        const glm::vec3 planar = info.ray.at(t_local) - corner;
        const float alpha = glm::dot(w_vec, glm::cross(planar, v_vec));
        const float beta = glm::dot(w_vec, glm::cross(u_vec, planar));
        return (alpha >= 0.0f && alpha <= 1.0f && beta >= 0.0f && beta <= 1.0f);
    }
};

class Box : public Object {
public:
    glm::vec3 bmin{0.0f};
    glm::vec3 bmax{1.0f};

    Box(glm::vec3 min_corner, glm::vec3 max_corner, Material mat) {
        this->bmin = glm::min(min_corner, max_corner);
        this->bmax = glm::max(min_corner, max_corner);
        this->material = mat;
        this->color = mat.diffuse;
    }

    AABB worldBounds() const override {
        return transformAABB(AABB{bmin, bmax});
    }

    Hit intersect(const Ray& ray, float t_min = EPSILON, float t_max = INF) const override {
        Hit hit;
        const LocalRayInfo info = toLocalRay(ray, t_min, t_max);

        float t_enter = -INF;
        float t_exit = INF;
        int enter_axis = 0;
        int enter_side = -1;
        int exit_axis = 0;
        int exit_side = 1;

        for (int axis = 0; axis < 3; ++axis) {
            const float inv_d = info.ray.inv_direction[axis];
            float t0 = (bmin[axis] - info.ray.origin[axis]) * inv_d;
            float t1 = (bmax[axis] - info.ray.origin[axis]) * inv_d;
            int s0 = -1;
            int s1 = 1;
            if (t0 > t1) {
                std::swap(t0, t1);
                std::swap(s0, s1);
            }
            if (t0 > t_enter) {
                t_enter = t0;
                enter_axis = axis;
                enter_side = s0;
            }
            if (t1 < t_exit) {
                t_exit = t1;
                exit_axis = axis;
                exit_side = s1;
            }
            if (t_enter > t_exit) return hit;
        }

        float t_local = -1.0f;
        int face_axis = 0;
        int face_side = 1;
        if (t_enter >= info.t_min && t_enter <= info.t_max) {
            t_local = t_enter;
            face_axis = enter_axis;
            face_side = enter_side;
        } else if (t_exit >= info.t_min && t_exit <= info.t_max) {
            t_local = t_exit;
            face_axis = exit_axis;
            face_side = exit_side;
        } else {
            return hit;
        }

        const glm::vec3 p_local = info.ray.at(t_local);
        const glm::vec3 ext = glm::max(bmax - bmin, glm::vec3(1e-6f));
        const glm::vec3 rel = glm::clamp((p_local - bmin) / ext, glm::vec3(0.0f), glm::vec3(1.0f));

        glm::vec3 N_local(0.0f);
        glm::vec3 T_local(1.0f, 0.0f, 0.0f);
        glm::vec3 B_local(0.0f, 1.0f, 0.0f);
        glm::vec2 uv(0.0f);

        if (face_axis == 0) {
            N_local = glm::vec3(static_cast<float>(face_side), 0.0f, 0.0f);
            T_local = glm::vec3(0.0f, 0.0f, static_cast<float>(-face_side));
            B_local = glm::vec3(0.0f, 1.0f, 0.0f);
            uv = (face_side > 0) ? glm::vec2(1.0f - rel.z, rel.y) : glm::vec2(rel.z, rel.y);
        } else if (face_axis == 1) {
            N_local = glm::vec3(0.0f, static_cast<float>(face_side), 0.0f);
            T_local = glm::vec3(1.0f, 0.0f, 0.0f);
            B_local = glm::vec3(0.0f, 0.0f, static_cast<float>(-face_side));
            uv = (face_side > 0) ? glm::vec2(rel.x, 1.0f - rel.z) : glm::vec2(rel.x, rel.z);
        } else {
            N_local = glm::vec3(0.0f, 0.0f, static_cast<float>(face_side));
            T_local = glm::vec3(static_cast<float>(face_side), 0.0f, 0.0f);
            B_local = glm::vec3(0.0f, 1.0f, 0.0f);
            uv = (face_side > 0) ? glm::vec2(rel.x, rel.y) : glm::vec2(1.0f - rel.x, rel.y);
        }

        finalizeHit(hit, ray, t_local, info.scale_len, p_local, N_local, N_local, T_local, B_local, uv, material);
        return hit;
    }

    bool intersectAny(const Ray& ray, float t_min = EPSILON, float t_max = INF) const override {
        const LocalRayInfo info = toLocalRay(ray, t_min, t_max);
        float t_enter = info.t_min;
        float t_exit = info.t_max;
        for (int axis = 0; axis < 3; ++axis) {
            const float inv_d = info.ray.inv_direction[axis];
            float t0 = (bmin[axis] - info.ray.origin[axis]) * inv_d;
            float t1 = (bmax[axis] - info.ray.origin[axis]) * inv_d;
            if (t0 > t1) std::swap(t0, t1);
            t_enter = std::max(t_enter, t0);
            t_exit = std::min(t_exit, t1);
            if (t_enter > t_exit) return false;
        }
        return true;
    }

    void collectIntervals(const Ray& ray, float t_max, std::vector<float>& out_t) const override {
        const LocalRayInfo info = toLocalRay(ray, 0.0f, t_max);
        float t_enter = -INF;
        float t_exit = INF;
        for (int axis = 0; axis < 3; ++axis) {
            const float inv_d = info.ray.inv_direction[axis];
            float t0 = (bmin[axis] - info.ray.origin[axis]) * inv_d;
            float t1 = (bmax[axis] - info.ray.origin[axis]) * inv_d;
            if (t0 > t1) std::swap(t0, t1);
            t_enter = std::max(t_enter, t0);
            t_exit = std::min(t_exit, t1);
            if (t_enter > t_exit) return;
        }
        if (t_enter >= 0.0f && t_enter <= info.t_max) {
            out_t.push_back(t_enter / info.scale_len);
        }
        if (t_exit >= 0.0f && t_exit <= info.t_max && t_exit > t_enter + 1e-6f) {
            out_t.push_back(t_exit / info.scale_len);
        }
    }
};

#endif // SHAPES_H
