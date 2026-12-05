#ifndef GAME_PHYSICS_H
#define GAME_PHYSICS_H

#include "Core.h"
#include "GpuSceneUploader.h"
#include "GpuTypes.h"
#include "MetalRenderer.h"
#include "Renderer.h"
#include "Scenes.h"

#include "glm/gtc/quaternion.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

namespace GamePhysics {

enum class ColliderShape : uint32_t {
    SPHERE = 0u,
    BOX    = 1u,
    PLANE  = 2u
};

enum class BodyMotionType : uint32_t {
    STATIC    = 0u,
    KINEMATIC = 1u,
    DYNAMIC   = 2u
};

struct RigidBody {
    ColliderShape shape = ColliderShape::SPHERE;
    BodyMotionType motion = BodyMotionType::DYNAMIC;

    glm::vec3 pos{0.0f};
    glm::vec3 prev_pos{0.0f};
    glm::vec3 vel{0.0f};
    glm::quat rot{1.0f, 0.0f, 0.0f, 0.0f};
    glm::quat prev_rot{1.0f, 0.0f, 0.0f, 0.0f};
    glm::vec3 ang_vel{0.0f};

    float radius = 0.25f;
    glm::vec3 half_extents{0.25f};
    glm::vec3 plane_normal{0.0f, 1.0f, 0.0f};

    glm::vec3 visual_scale{1.0f};
    glm::vec3 local_aabb_min{-0.5f};
    glm::vec3 local_aabb_max{0.5f};

    float mass = 1.0f;
    float inv_mass = 1.0f;
    glm::vec3 inv_inertia_local{1.0f};
    float restitution = 0.5f;
    float friction = 0.55f;
    float linear_damping = 0.04f;
    float angular_damping = 0.08f;

    int32_t obj_idx = -1;
    int32_t mesh_inst_idx = -1;
    int32_t light_idx = -1;
    std::shared_ptr<Object> obj_ptr;
    std::shared_ptr<Light> light_ptr;
    bool active = true;

    // Gameplay & animation tags
    bool is_projectile = false;
    bool is_target = false;
    bool is_collectible = false;
    bool is_hazard = false;
    bool is_shard = false;
    bool is_crate = false;
    bool is_orb = false;
    uint32_t platform_mode = 0u; // 0=none, 1=hslider, 2=vlift, 3=orbit_hazard

    float ttl = 0.0f;
    glm::vec3 base_color{1.0f};
    glm::vec3 anchor_pos{0.0f};
    float anim_phase = 0.0f;

    glm::mat4 prev_world_transform{1.0f};
    glm::mat4 curr_world_transform{1.0f};

    void recomputeInertia() {
        if (motion != BodyMotionType::DYNAMIC || mass <= 0.0f) {
            inv_mass = 0.0f;
            inv_inertia_local = glm::vec3(0.0f);
            return;
        }
        inv_mass = 1.0f / mass;
        if (shape == ColliderShape::SPHERE) {
            const float I = std::max(1e-5f, 0.4f * mass * radius * radius);
            inv_inertia_local = glm::vec3(1.0f / I);
        } else if (shape == ColliderShape::BOX) {
            const float wx = 2.0f * half_extents.x;
            const float wy = 2.0f * half_extents.y;
            const float wz = 2.0f * half_extents.z;
            const float Ix = std::max(1e-5f, (mass / 12.0f) * (wy * wy + wz * wz));
            const float Iy = std::max(1e-5f, (mass / 12.0f) * (wx * wx + wz * wz));
            const float Iz = std::max(1e-5f, (mass / 12.0f) * (wx * wx + wy * wy));
            inv_inertia_local = glm::vec3(1.0f / Ix, 1.0f / Iy, 1.0f / Iz);
        } else {
            inv_mass = 0.0f;
            inv_inertia_local = glm::vec3(0.0f);
        }
    }

    glm::mat3 worldInvInertia() const {
        if (inv_mass <= 0.0f) return glm::mat3(0.0f);
        const glm::mat3 R = glm::mat3_cast(rot);
        glm::mat3 D(0.0f);
        D[0][0] = inv_inertia_local.x;
        D[1][1] = inv_inertia_local.y;
        D[2][2] = inv_inertia_local.z;
        return R * D * glm::transpose(R);
    }

    glm::mat4 buildWorldMatrix() const {
        if (!active) {
            return glm::translate(glm::mat4(1.0f), glm::vec3(0.0f, -500.0f, 0.0f)) *
                   glm::scale(glm::mat4(1.0f), glm::vec3(0.001f));
        }
        return glm::translate(glm::mat4(1.0f), pos) *
               glm::mat4_cast(rot) *
               glm::scale(glm::mat4(1.0f), visual_scale);
    }
};

struct ContactPoint {
    glm::vec3 point{0.0f};
    float penetration = 0.0f;
    float normal_impulse = 0.0f;
    float restitution_bias = 0.0f;
};

struct ContactManifold {
    int a = -1;
    int b = -1;
    glm::vec3 normal{0.0f, 1.0f, 0.0f}; // points from B toward A
    ContactPoint points[4];
    int count = 0;
};

struct PlayerState {
    glm::vec3 feet_pos{0.0f, 0.0f, 5.2f};
    glm::vec3 vel{0.0f};
    float radius = 0.34f;
    float standing_eye_height = 1.45f;
    float crouch_eye_height = 0.90f;
    float current_eye_height = 1.45f;
    bool crouching = false;
    bool grounded = false;
    float coyote_timer = 0.0f;
    int32_t ground_body_idx = -1;

    float health = 100.0f;
    float max_health = 100.0f;
    float iframes = 0.0f;
    uint32_t score = 0u;
    uint32_t wave = 1u;
    uint32_t combo_streak = 0u;
    uint32_t combo_mult = 1u;
    float combo_timer = 0.0f;

    float blaster_cooldown = 0.0f;
    float blaster_interval = 0.14f;
    float hit_marker_alpha = 0.0f;
    float damage_flash_alpha = 0.0f;
    float pickup_flash_alpha = 0.0f;
    int32_t held_body_idx = -1;

    uint32_t shots_fired = 0u;
    uint32_t target_hits = 0u;

    glm::vec3 eyePos() const {
        return feet_pos + glm::vec3(0.0f, current_eye_height, 0.0f);
    }

    float totalHeight() const {
        return crouching ? 1.05f : 1.68f;
    }
};

struct ArenaAssetCache {
    std::shared_ptr<EnvironmentMap> env;
    std::shared_ptr<ImageTexture> slate_alb;
    std::shared_ptr<ImageTexture> slate_nrm;
    std::shared_ptr<ImageTexture> relief_alb;
    std::shared_ptr<ImageTexture> relief_nrm;
    std::shared_ptr<ImageTexture> runic_alb;
    std::shared_ptr<ImageTexture> runic_nrm;
    std::shared_ptr<MeshData> pedestal_mesh;
    std::shared_ptr<MeshData> goblet_mesh;
    std::shared_ptr<MeshData> bunny_mesh;
    std::shared_ptr<MeshData> medallion_mesh;
};

namespace detail {

inline void buildBoxAxes(const glm::quat& q, glm::vec3 out_axes[3]) {
    const glm::mat3 R = glm::mat3_cast(q);
    out_axes[0] = glm::normalize(R[0]);
    out_axes[1] = glm::normalize(R[1]);
    out_axes[2] = glm::normalize(R[2]);
}

inline void getBoxFaceVerts(const RigidBody& b,
                            const glm::vec3 axes[3],
                            int face_axis,
                            float face_sign,
                            glm::vec3 out_v[4]) {
    const int u = (face_axis + 1) % 3;
    const int v = (face_axis + 2) % 3;
    const glm::vec3 c = b.pos + face_sign * b.half_extents[face_axis] * axes[face_axis];
    const glm::vec3 eu = b.half_extents[u] * axes[u];
    const glm::vec3 ev = b.half_extents[v] * axes[v];
    // Order counter-clockwise around outward normal
    if (face_sign > 0.0f) {
        out_v[0] = c - eu - ev;
        out_v[1] = c + eu - ev;
        out_v[2] = c + eu + ev;
        out_v[3] = c - eu + ev;
    } else {
        out_v[0] = c - eu - ev;
        out_v[1] = c - eu + ev;
        out_v[2] = c + eu + ev;
        out_v[3] = c + eu - ev;
    }
}

inline int clipPolyAgainstPlane(const glm::vec3* in_pts,
                                int in_count,
                                const glm::vec3& plane_pt,
                                const glm::vec3& plane_n,
                                glm::vec3* out_pts) {
    if (in_count <= 0) return 0;
    int out_count = 0;
    for (int i = 0; i < in_count; ++i) {
        const glm::vec3& a = in_pts[i];
        const glm::vec3& b = in_pts[(i + 1) % in_count];
        const float da = glm::dot(a - plane_pt, plane_n);
        const float db = glm::dot(b - plane_pt, plane_n);
        const bool in_a = (da >= -1e-5f);
        const bool in_b = (db >= -1e-5f);
        if (in_a && in_b) {
            if (out_count < 8) out_pts[out_count++] = b;
        } else if (in_a && !in_b) {
            const float denom = da - db;
            const float t = (std::abs(denom) > 1e-7f) ? glm::clamp(da / denom, 0.0f, 1.0f) : 0.0f;
            if (out_count < 8) out_pts[out_count++] = a + t * (b - a);
        } else if (!in_a && in_b) {
            const float denom = da - db;
            const float t = (std::abs(denom) > 1e-7f) ? glm::clamp(da / denom, 0.0f, 1.0f) : 0.0f;
            if (out_count < 8) out_pts[out_count++] = a + t * (b - a);
            if (out_count < 8) out_pts[out_count++] = b;
        }
    }
    return out_count;
}

inline bool detectSpherePlane(const RigidBody& s, const RigidBody& pl, int idx_s, int idx_pl, ContactManifold& out) {
    const float d = glm::dot(s.pos - pl.pos, pl.plane_normal) - s.radius;
    if (d >= 0.0f) return false;
    out.a = idx_s;
    out.b = idx_pl;
    out.normal = pl.plane_normal; // from plane B toward sphere A
    out.count = 1;
    out.points[0] = ContactPoint{s.pos - s.radius * pl.plane_normal, -d, 0.0f};
    return true;
}

inline bool detectSphereSphere(const RigidBody& a, const RigidBody& b, int idx_a, int idx_b, ContactManifold& out) {
    const glm::vec3 d = a.pos - b.pos;
    const float r_sum = a.radius + b.radius;
    const float dist2 = glm::dot(d, d);
    if (dist2 >= r_sum * r_sum) return false;
    const float dist = std::sqrt(dist2);
    const glm::vec3 n = (dist > 1e-6f) ? (d / dist) : glm::vec3(0.0f, 1.0f, 0.0f);
    const float pen = r_sum - dist;
    out.a = idx_a;
    out.b = idx_b;
    out.normal = n;
    out.count = 1;
    out.points[0] = ContactPoint{b.pos + n * (b.radius - 0.5f * pen), pen, 0.0f};
    return true;
}

inline bool detectSphereBox(const RigidBody& s, const RigidBody& box, int idx_s, int idx_box, ContactManifold& out) {
    const glm::mat3 R = glm::mat3_cast(box.rot);
    const glm::vec3 p_local = glm::transpose(R) * (s.pos - box.pos);
    const glm::vec3 h = box.half_extents;
    const glm::vec3 q_local = glm::clamp(p_local, -h, h);
    const glm::vec3 diff = p_local - q_local;
    const float dist2 = glm::dot(diff, diff);
    if (dist2 >= s.radius * s.radius) return false;

    glm::vec3 n_local(0.0f, 1.0f, 0.0f);
    glm::vec3 cp_local = q_local;
    float pen = 0.0f;

    if (dist2 > 1e-8f) {
        const float dist = std::sqrt(dist2);
        n_local = diff / dist;
        pen = s.radius - dist;
    } else {
        // Sphere center lies inside the box; pick minimum-axis face normal
        int best_ax = 0;
        float min_clear = h.x - std::abs(p_local.x);
        for (int ax = 1; ax < 3; ++ax) {
            const float c = h[ax] - std::abs(p_local[ax]);
            if (c < min_clear) {
                min_clear = c;
                best_ax = ax;
            }
        }
        n_local = glm::vec3(0.0f);
        n_local[best_ax] = (p_local[best_ax] >= 0.0f) ? 1.0f : -1.0f;
        cp_local = p_local;
        cp_local[best_ax] = n_local[best_ax] * h[best_ax];
        pen = s.radius + min_clear;
    }

    out.a = idx_s;
    out.b = idx_box;
    out.normal = glm::normalize(R * n_local); // from box B toward sphere A
    out.count = 1;
    out.points[0] = ContactPoint{box.pos + R * cp_local, pen, 0.0f};
    return true;
}

inline bool detectBoxPlane(const RigidBody& box, const RigidBody& pl, int idx_box, int idx_pl, ContactManifold& out) {
    glm::vec3 axes[3];
    buildBoxAxes(box.rot, axes);
    const glm::vec3& h = box.half_extents;

    struct CandPt { glm::vec3 p; float depth; };
    CandPt cands[8];
    int n_cand = 0;

    for (int sx : {-1, 1}) {
        for (int sy : {-1, 1}) {
            for (int sz : {-1, 1}) {
                const glm::vec3 corner = box.pos +
                    (static_cast<float>(sx) * h.x) * axes[0] +
                    (static_cast<float>(sy) * h.y) * axes[1] +
                    (static_cast<float>(sz) * h.z) * axes[2];
                const float d = glm::dot(corner - pl.pos, pl.plane_normal);
                if (d < 0.002f) {
                    cands[n_cand++] = CandPt{corner, -d};
                }
            }
        }
    }
    if (n_cand == 0) return false;

    // Sort deepest first so top 4 deepest support points fill the manifold
    std::sort(cands, cands + n_cand, [](const CandPt& x, const CandPt& y) {
        return x.depth > y.depth;
    });

    out.a = idx_box;
    out.b = idx_pl;
    out.normal = pl.plane_normal; // from plane B toward box A
    out.count = std::min(4, n_cand);
    for (int i = 0; i < out.count; ++i) {
        out.points[i] = ContactPoint{cands[i].p, std::max(0.0f, cands[i].depth), 0.0f};
    }
    return true;
}

inline float projectBoxOnAxis(const glm::vec3 axes[3], const glm::vec3& h, const glm::vec3& axis) {
    return h.x * std::abs(glm::dot(axes[0], axis)) +
           h.y * std::abs(glm::dot(axes[1], axis)) +
           h.z * std::abs(glm::dot(axes[2], axis));
}

inline bool detectBoxBox(const RigidBody& A, const RigidBody& B, int idx_a, int idx_b, ContactManifold& out) {
    glm::vec3 axA[3], axB[3];
    buildBoxAxes(A.rot, axA);
    buildBoxAxes(B.rot, axB);
    const glm::vec3 delta = A.pos - B.pos;

    float min_pen = 1e30f;
    int best_id = -1;
    glm::vec3 best_n(0.0f, 1.0f, 0.0f);

    auto testAxis = [&](const glm::vec3& raw_axis, int id, float bias) -> bool {
        const float len2 = glm::dot(raw_axis, raw_axis);
        if (len2 < 1e-8f) return true;
        glm::vec3 n = raw_axis / std::sqrt(len2);
        if (glm::dot(n, delta) < 0.0f) n = -n; // n points from B toward A
        const float rA = projectBoxOnAxis(axA, A.half_extents, n);
        const float rB = projectBoxOnAxis(axB, B.half_extents, n);
        const float sep = std::abs(glm::dot(delta, n));
        const float pen = (rA + rB) - sep;
        if (pen <= 0.0f) return false;
        if (pen * bias < min_pen) {
            min_pen = pen;
            best_id = id;
            best_n = n;
        }
        return true;
    };

    for (int i = 0; i < 3; ++i) {
        if (!testAxis(axA[i], i, 1.0f)) return false;
    }
    for (int i = 0; i < 3; ++i) {
        if (!testAxis(axB[i], 3 + i, 1.0f)) return false;
    }
    // Slight preference (0.95 weight threshold => bias 1.05 on cross) to avoid flickering onto edge-edge axes
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            if (!testAxis(glm::cross(axA[i], axB[j]), 6 + i * 3 + j, 1.05f)) return false;
        }
    }
    if (best_id < 0) return false;

    out.a = idx_a;
    out.b = idx_b;
    out.normal = best_n;

    if (best_id < 6) {
        // Face contact: Reference Box vs Incident Box
        const bool ref_is_A = (best_id < 3);
        const RigidBody& refB = ref_is_A ? A : B;
        const RigidBody& incB = ref_is_A ? B : A;
        const glm::vec3* refAxes = ref_is_A ? axA : axB;
        const glm::vec3* incAxes = ref_is_A ? axB : axA;
        const int ref_axis = ref_is_A ? best_id : (best_id - 3);
        // Outward normal of reference face pointing toward incident box
        const glm::vec3 n_ref_out = ref_is_A ? (-best_n) : best_n;
        const float ref_sign = (glm::dot(refAxes[ref_axis], n_ref_out) >= 0.0f) ? 1.0f : -1.0f;

        // Incident face most anti-aligned with n_ref_out
        int inc_axis = 0;
        float inc_sign = 1.0f;
        float most_neg = 1e30f;
        for (int k = 0; k < 3; ++k) {
            const float d = glm::dot(incAxes[k], n_ref_out);
            if (d < most_neg) { most_neg = d; inc_axis = k; inc_sign = 1.0f; }
            if (-d < most_neg) { most_neg = -d; inc_axis = k; inc_sign = -1.0f; }
        }

        glm::vec3 poly0[8], poly1[8];
        getBoxFaceVerts(incB, incAxes, inc_axis, inc_sign, poly0);
        int cnt = 4;

        const glm::vec3 ref_face_center = refB.pos + ref_sign * refB.half_extents[ref_axis] * refAxes[ref_axis];
        const int u = (ref_axis + 1) % 3;
        const int v = (ref_axis + 2) % 3;

        cnt = clipPolyAgainstPlane(poly0, cnt, ref_face_center - refB.half_extents[u] * refAxes[u],  refAxes[u], poly1);
        cnt = clipPolyAgainstPlane(poly1, cnt, ref_face_center + refB.half_extents[u] * refAxes[u], -refAxes[u], poly0);
        cnt = clipPolyAgainstPlane(poly0, cnt, ref_face_center - refB.half_extents[v] * refAxes[v],  refAxes[v], poly1);
        cnt = clipPolyAgainstPlane(poly1, cnt, ref_face_center + refB.half_extents[v] * refAxes[v], -refAxes[v], poly0);

        struct Cand { glm::vec3 p; float pen; };
        Cand kept[8];
        int kept_cnt = 0;
        for (int i = 0; i < cnt; ++i) {
            const float pen = glm::dot(ref_face_center - poly0[i], n_ref_out);
            if (pen > -0.005f && kept_cnt < 8) {
                kept[kept_cnt++] = Cand{poly0[i], std::max(0.0f, pen)};
            }
        }
        if (kept_cnt == 0) {
            out.count = 1;
            out.points[0] = ContactPoint{0.5f * (A.pos + B.pos), min_pen, 0.0f};
            return true;
        }
        std::sort(kept, kept + kept_cnt, [](const Cand& x, const Cand& y) { return x.pen > y.pen; });
        out.count = std::min(4, kept_cnt);
        for (int i = 0; i < out.count; ++i) {
            out.points[i] = ContactPoint{kept[i].p, kept[i].pen, 0.0f};
        }
        return true;
    }

    // Edge-edge fallback: emit contact at midpoint scaled between A & B support points along best_n
    glm::vec3 supA = A.pos;
    glm::vec3 supB = B.pos;
    for (int k = 0; k < 3; ++k) {
        supA += ((glm::dot(axA[k], -best_n) >= 0.0f) ? 1.0f : -1.0f) * A.half_extents[k] * axA[k];
        supB += ((glm::dot(axB[k],  best_n) >= 0.0f) ? 1.0f : -1.0f) * B.half_extents[k] * axB[k];
    }
    out.count = 1;
    out.points[0] = ContactPoint{0.5f * (supA + supB), min_pen, 0.0f};
    return true;
}

inline bool detectCollision(const std::vector<RigidBody>& bodies, int i, int j, ContactManifold& out) {
    const RigidBody& a = bodies[i];
    const RigidBody& b = bodies[j];
    if (a.shape == ColliderShape::SPHERE && b.shape == ColliderShape::PLANE) {
        return detectSpherePlane(a, b, i, j, out);
    }
    if (a.shape == ColliderShape::PLANE && b.shape == ColliderShape::SPHERE) {
        return detectSpherePlane(b, a, j, i, out);
    }
    if (a.shape == ColliderShape::SPHERE && b.shape == ColliderShape::SPHERE) {
        return detectSphereSphere(a, b, i, j, out);
    }
    if (a.shape == ColliderShape::SPHERE && b.shape == ColliderShape::BOX) {
        return detectSphereBox(a, b, i, j, out);
    }
    if (a.shape == ColliderShape::BOX && b.shape == ColliderShape::SPHERE) {
        return detectSphereBox(b, a, j, i, out);
    }
    if (a.shape == ColliderShape::BOX && b.shape == ColliderShape::PLANE) {
        return detectBoxPlane(a, b, i, j, out);
    }
    if (a.shape == ColliderShape::PLANE && b.shape == ColliderShape::BOX) {
        return detectBoxPlane(b, a, j, i, out);
    }
    if (a.shape == ColliderShape::BOX && b.shape == ColliderShape::BOX) {
        return detectBoxBox(a, b, i, j, out);
    }
    return false;
}

inline glm::quat quatFromOrthonormalCols(glm::vec3 c0, glm::vec3 c1, glm::vec3 c2) {
    auto safeNorm = [](const glm::vec3& v, const glm::vec3& fb) {
        const float l = glm::length(v);
        return (l > 1e-6f) ? (v / l) : fb;
    };
    c0 = safeNorm(c0, glm::vec3(1.0f, 0.0f, 0.0f));
    c1 = safeNorm(c1 - glm::dot(c1, c0) * c0, glm::vec3(0.0f, 1.0f, 0.0f));
    c2 = safeNorm(glm::cross(c0, c1), glm::vec3(0.0f, 0.0f, 1.0f));
    if (glm::dot(glm::cross(c0, c1), c2) < 0.0f) c2 = -c2;
    return glm::normalize(glm::quat_cast(glm::mat3(c0, c1, c2)));
}

inline bool sphereVsBox(const glm::vec3& center,
                        float radius,
                        const RigidBody& box,
                        glm::vec3& out_n_world,
                        float& out_pen) {
    const glm::mat3 R = glm::mat3_cast(box.rot);
    const glm::vec3 p_l = glm::transpose(R) * (center - box.pos);
    const glm::vec3 h = box.half_extents;
    const glm::vec3 q_l = glm::clamp(p_l, -h, h);
    const glm::vec3 diff = p_l - q_l;
    const float d2 = glm::dot(diff, diff);
    if (d2 >= radius * radius) return false;

    glm::vec3 n_l(0.0f, 1.0f, 0.0f);
    if (d2 > 1e-8f) {
        const float dist = std::sqrt(d2);
        n_l = diff / dist;
        out_pen = radius - dist;
    } else {
        const float dx = h.x - std::abs(p_l.x);
        const float dy = h.y - std::abs(p_l.y);
        const float dz = h.z - std::abs(p_l.z);
        if (dx <= dy && dx <= dz) {
            n_l = glm::vec3((p_l.x >= 0.0f) ? 1.0f : -1.0f, 0.0f, 0.0f);
            out_pen = radius + dx;
        } else if (dy <= dz) {
            n_l = glm::vec3(0.0f, (p_l.y >= 0.0f) ? 1.0f : -1.0f, 0.0f);
            out_pen = radius + dy;
        } else {
            n_l = glm::vec3(0.0f, 0.0f, (p_l.z >= 0.0f) ? 1.0f : -1.0f);
            out_pen = radius + dz;
        }
    }
    out_n_world = glm::normalize(R * n_l);
    return true;
}

inline bool capsuleVsBox(const glm::vec3& cap_a,
                         const glm::vec3& cap_b,
                         float radius,
                         const RigidBody& box,
                         glm::vec3& out_n_world,
                         float& out_pen) {
    const glm::mat3 R = glm::mat3_cast(box.rot);
    const glm::mat3 Rt = glm::transpose(R);
    const glm::vec3 Al = Rt * (cap_a - box.pos);
    const glm::vec3 Bl = Rt * (cap_b - box.pos);
    const glm::vec3 AB = Bl - Al;
    const glm::vec3 h = box.half_extents;

    auto segDist2 = [&](float t) -> float {
        const glm::vec3 p = Al + t * AB;
        const glm::vec3 d = p - glm::clamp(p, -h, h);
        return glm::dot(d, d);
    };

    // Sample candidate points along [0, 1] + 12-step golden section refinement
    float best_t = 0.0f;
    float best_f = segDist2(0.0f);
    for (int k = 1; k <= 4; ++k) {
        const float tk = 0.25f * static_cast<float>(k);
        const float fk = segDist2(tk);
        if (fk < best_f) { best_f = fk; best_t = tk; }
    }
    float lo = std::max(0.0f, best_t - 0.25f);
    float hi = std::min(1.0f, best_t + 0.25f);
    constexpr float kPhi = 0.38196601125f;
    float m1 = lo + kPhi * (hi - lo);
    float m2 = hi - kPhi * (hi - lo);
    float f1 = segDist2(m1);
    float f2 = segDist2(m2);
    for (int it = 0; it < 12; ++it) {
        if (f1 < f2) {
            hi = m2; m2 = m1; f2 = f1;
            m1 = lo + kPhi * (hi - lo); f1 = segDist2(m1);
        } else {
            lo = m1; m1 = m2; f1 = f2;
            m2 = hi - kPhi * (hi - lo); f2 = segDist2(m2);
        }
    }
    const float t_mid = 0.5f * (lo + hi);
    const float f_mid = segDist2(t_mid);
    if (f1 < best_f) { best_f = f1; best_t = m1; }
    if (f2 < best_f) { best_f = f2; best_t = m2; }
    if (f_mid < best_f) { best_f = f_mid; best_t = t_mid; }

    const glm::vec3 cap_pt_w = cap_a + best_t * (cap_b - cap_a);
    return sphereVsBox(cap_pt_w, radius, box, out_n_world, out_pen);
}

inline bool capsuleVsSphere(const glm::vec3& cap_a,
                            const glm::vec3& cap_b,
                            float radius,
                            const RigidBody& sph,
                            glm::vec3& out_n_world,
                            float& out_pen) {
    const glm::vec3 ab = cap_b - cap_a;
    const float ab2 = glm::dot(ab, ab);
    const float t = (ab2 > 1e-8f) ? glm::clamp(glm::dot(sph.pos - cap_a, ab) / ab2, 0.0f, 1.0f) : 0.0f;
    const glm::vec3 cap_pt = cap_a + t * ab;
    const glm::vec3 diff = cap_pt - sph.pos;
    const float sum_r = radius + sph.radius;
    const float d2 = glm::dot(diff, diff);
    if (d2 >= sum_r * sum_r) return false;
    const float dist = std::sqrt(d2);
    out_n_world = (dist > 1e-6f) ? (diff / dist) : glm::vec3(0.0f, 1.0f, 0.0f);
    out_pen = sum_r - dist;
    return true;
}

inline bool capsuleVsPlane(const glm::vec3& cap_a,
                           const glm::vec3& cap_b,
                           float radius,
                           const RigidBody& pl,
                           glm::vec3& out_n_world,
                           float& out_pen) {
    const float dA = glm::dot(cap_a - pl.pos, pl.plane_normal) - radius;
    const float dB = glm::dot(cap_b - pl.pos, pl.plane_normal) - radius;
    const float min_d = std::min(dA, dB);
    if (min_d >= 0.0f) return false;
    out_n_world = pl.plane_normal;
    out_pen = -min_d;
    return true;
}

inline bool sweptSphereVsBox(const glm::vec3& origin,
                             const glm::vec3& dir,
                             float max_dist,
                             float radius,
                             const RigidBody& box,
                             float& out_t,
                             glm::vec3& out_n) {
    const glm::mat3 R = glm::mat3_cast(box.rot);
    const glm::mat3 Rt = glm::transpose(R);
    const glm::vec3 o_l = Rt * (origin - box.pos);
    const glm::vec3 d_l = Rt * dir;
    const glm::vec3 ext = box.half_extents + glm::vec3(radius);

    float t_min = 0.0f;
    float t_max = max_dist;
    int hit_axis = -1;
    float hit_sign = 1.0f;

    for (int ax = 0; ax < 3; ++ax) {
        if (std::abs(d_l[ax]) < 1e-7f) {
            if (o_l[ax] < -ext[ax] || o_l[ax] > ext[ax]) return false;
        } else {
            const float inv = 1.0f / d_l[ax];
            float t0 = (-ext[ax] - o_l[ax]) * inv;
            float t1 = ( ext[ax] - o_l[ax]) * inv;
            float s0 = -1.0f;
            if (t0 > t1) {
                std::swap(t0, t1);
                s0 = 1.0f;
            }
            if (t0 > t_min) {
                t_min = t0;
                hit_axis = ax;
                hit_sign = s0;
            }
            t_max = std::min(t_max, t1);
            if (t_min > t_max) return false;
        }
    }

    if (t_min > max_dist || t_max < 0.0f) return false;
    glm::vec3 n_l(0.0f);
    if (hit_axis >= 0) {
        n_l[hit_axis] = hit_sign;
    } else {
        // Started intersecting Minkowski box
        int min_ax = 0;
        float best_d = ext.x - std::abs(o_l.x);
        for (int ax = 1; ax < 3; ++ax) {
            const float d = ext[ax] - std::abs(o_l[ax]);
            if (d < best_d) { best_d = d; min_ax = ax; }
        }
        n_l[min_ax] = (o_l[min_ax] >= 0.0f) ? 1.0f : -1.0f;
        t_min = 0.0f;
    }
    out_t = t_min;
    out_n = glm::normalize(R * n_l);
    return true;
}

inline bool sweptSphereVsSphere(const glm::vec3& origin,
                                const glm::vec3& dir,
                                float max_dist,
                                float r_sum,
                                const glm::vec3& center,
                                float& out_t,
                                glm::vec3& out_n) {
    const glm::vec3 oc = origin - center;
    const float b = glm::dot(oc, dir);
    const float c = glm::dot(oc, oc) - r_sum * r_sum;
    if (c <= 0.0f) {
        out_t = 0.0f;
        const float l2 = glm::dot(oc, oc);
        out_n = (l2 > 1e-8f) ? glm::normalize(oc) : (-dir);
        return true;
    }
    if (b > 0.0f) return false;
    const float disc = b * b - c;
    if (disc < 0.0f) return false;
    const float t = -b - std::sqrt(disc);
    if (t < 0.0f || t > max_dist) return false;
    out_t = t;
    const glm::vec3 p = origin + t * dir;
    out_n = glm::normalize(p - center);
    return true;
}

inline AABB transformLocalAABB(const glm::vec3& bmin, const glm::vec3& bmax, const glm::mat4& M) {
    AABB wb;
    for (int ix = 0; ix < 2; ++ix) {
        for (int iy = 0; iy < 2; ++iy) {
            for (int iz = 0; iz < 2; ++iz) {
                const glm::vec3 corner(
                    ix ? bmax.x : bmin.x,
                    iy ? bmax.y : bmin.y,
                    iz ? bmax.z : bmin.z
                );
                wb.expand(glm::vec3(M * glm::vec4(corner, 1.0f)));
            }
        }
    }
    return wb;
}

inline ArenaAssetCache& assetCache() {
    static ArenaAssetCache cache;
    static bool loaded = false;
    if (!loaded) {
        loaded = true;
        cache.env = Scenes::loadEnvSafe("assets/env/studio.hdr", 0.34f, 0.0f, 10.0f);
        cache.slate_alb = Scenes::loadTexSafe("assets/textures/slate_tiles_albedo.png", true);
        cache.slate_nrm = Scenes::loadTexSafe("assets/textures/slate_tiles_normal.png", false);
        cache.relief_alb = Scenes::loadTexSafe("assets/textures/ornate_relief_albedo.png", true);
        cache.relief_nrm = Scenes::loadTexSafe("assets/textures/ornate_relief_normal.png", false);
        cache.runic_alb = Scenes::loadTexSafe("assets/textures/runic_seal_albedo.png", true);
        cache.runic_nrm = Scenes::loadTexSafe("assets/textures/runic_seal_normal.png", false);
        cache.pedestal_mesh = Scenes::loadMeshSafe("assets/meshes/fluted_pedestal.obj", true);
        cache.goblet_mesh = Scenes::loadMeshSafe("assets/meshes/alchemist_goblet.obj", true);
        cache.bunny_mesh = Scenes::loadMeshSafe("assets/meshes/stanford_bunny.obj", true);
        cache.medallion_mesh = Scenes::loadMeshSafe("assets/meshes/runic_medallion.obj", true);
    }
    return cache;
}

} // namespace detail

class GameWorld {
public:
    std::vector<RigidBody> bodies;
    PlayerState player;
    bool is_arena = false;
    bool initialized = false;
    float ground_y = 0.0f;
    float time_sec = 0.0f;

    std::vector<int> projectile_pool;
    std::vector<int> shard_pool;
    std::vector<int> orb_pool;
    std::vector<int> target_indices;
    std::vector<int> collectible_indices;
    int proj_cursor = 0;
    int shard_cursor = 0;
    int orb_cursor = 0;

    // Preserved initial transforms/anchors for clean resets (`R`)
    std::vector<glm::vec3> init_pos;
    std::vector<glm::quat> init_rot;

    static constexpr float kGravity = -16.0f;
    static constexpr float kJumpVel = 6.6f;
    static constexpr float kCoyoteMax = 0.10f;

    Scene buildArenaScene(int width, int height) {
        clear();
        is_arena = true;
        ArenaAssetCache& assets = detail::assetCache();

        Scene scene;
        scene.ambient_light = glm::vec3(0.055f, 0.058f, 0.068f);
        scene.background_color = glm::vec3(0.03f, 0.035f, 0.05f);
        scene.env_map = assets.env;
        scene.enable_photons = false;

        player = PlayerState{};
        player.feet_pos = glm::vec3(0.0f, 0.0f, 5.2f);
        const glm::vec3 eye_pos = player.eyePos();
        const glm::vec3 altar_pos(0.0f, 1.35f, 0.0f);
        scene.camera = Camera(
            eye_pos,
            altar_pos,
            glm::vec3(0.0f, 1.0f, 0.0f),
            55.0f, width, height,
            0.025f, glm::length(altar_pos - eye_pos)
        );

        // 1. Floor (infinite analytic Plane at y=0 + tiled slate court Quad)
        Material floor_mat;
        floor_mat.diffuse = glm::vec3(0.75f, 0.76f, 0.80f);
        floor_mat.specular = glm::vec3(0.18f);
        floor_mat.shininess = 28.0f;
        floor_mat.reflectivity = 0.10f;
        floor_mat.roughness = 0.16f;
        floor_mat.albedo_map = assets.slate_alb;
        floor_mat.normal_map = assets.slate_nrm;
        floor_mat.normal_strength = 0.85f;
        floor_mat.uv_scale = glm::vec2(6.0f, 6.0f);

        auto floor_quad = std::make_shared<Quad>(
            glm::vec3(-8.0f, 0.0f, 8.0f),
            glm::vec3(16.0f, 0.0f, 0.0f),
            glm::vec3(0.0f, 0.0f, -16.0f),
            floor_mat
        );
        scene.addObject(floor_quad);
        addStaticPlane(glm::vec3(0.0f), glm::vec3(0.0f, 1.0f, 0.0f), 0.55f, 0.65f, nullptr);

        // 2. Perimeter Arena Walls & Pillars
        Material wall_mat;
        wall_mat.diffuse = glm::vec3(0.72f, 0.70f, 0.66f);
        wall_mat.specular = glm::vec3(0.12f);
        wall_mat.shininess = 20.0f;
        wall_mat.albedo_map = assets.relief_alb;
        wall_mat.normal_map = assets.relief_nrm;
        wall_mat.normal_strength = 0.9f;
        wall_mat.uv_scale = glm::vec2(4.0f, 1.0f);

        auto addBoxColliderObj = [&](const glm::vec3& center, const glm::vec3& half_ext,
                                     const Material& mat, BodyMotionType mt, float mass,
                                     float rest, float fric) -> int {
            auto obj = std::make_shared<Box>(glm::vec3(-0.5f), glm::vec3(0.5f), mat);
            const glm::mat4 M = glm::translate(glm::mat4(1.0f), center) *
                                glm::scale(glm::mat4(1.0f), 2.0f * half_ext);
            obj->setTransform(M);
            scene.addObject(obj);

            RigidBody b;
            b.shape = ColliderShape::BOX;
            b.motion = mt;
            b.pos = b.prev_pos = b.anchor_pos = center;
            b.half_extents = half_ext;
            b.visual_scale = 2.0f * half_ext;
            b.local_aabb_min = glm::vec3(-0.5f);
            b.local_aabb_max = glm::vec3(0.5f);
            b.mass = mass;
            b.restitution = rest;
            b.friction = fric;
            b.obj_ptr = obj;
            b.prev_world_transform = b.curr_world_transform = M;
            b.recomputeInertia();
            const int idx = static_cast<int>(bodies.size());
            bodies.push_back(b);
            return idx;
        };

        auto addSphereColliderObj = [&](const glm::vec3& center, float r,
                                        const Material& mat, BodyMotionType mt, float mass,
                                        float rest, float fric) -> int {
            auto obj = std::make_shared<Sphere>(1.0f, glm::vec3(0.0f), mat);
            const glm::mat4 M = glm::translate(glm::mat4(1.0f), center) *
                                glm::scale(glm::mat4(1.0f), glm::vec3(r));
            obj->setTransform(M);
            scene.addObject(obj);

            RigidBody b;
            b.shape = ColliderShape::SPHERE;
            b.motion = mt;
            b.pos = b.prev_pos = b.anchor_pos = center;
            b.radius = r;
            b.visual_scale = glm::vec3(r);
            b.local_aabb_min = glm::vec3(-1.0f);
            b.local_aabb_max = glm::vec3(1.0f);
            b.mass = mass;
            b.restitution = rest;
            b.friction = fric;
            b.obj_ptr = obj;
            b.prev_world_transform = b.curr_world_transform = M;
            b.recomputeInertia();
            const int idx = static_cast<int>(bodies.size());
            bodies.push_back(b);
            return idx;
        };

        // 4 outer boundary parapet walls (visual 1.5m stone parapet, 3.4m perimeter wall colliders)
        auto addVisualWall = [&](const glm::vec3& center, const glm::vec3& half_ext) {
            auto obj = std::make_shared<Box>(glm::vec3(-0.5f), glm::vec3(0.5f), wall_mat);
            obj->setTransform(glm::translate(glm::mat4(1.0f), center) *
                              glm::scale(glm::mat4(1.0f), 2.0f * half_ext));
            scene.addObject(obj);
        };
        addVisualWall(glm::vec3(0.0f, 0.75f, -7.25f), glm::vec3(7.5f, 0.75f, 0.25f));
        addVisualWall(glm::vec3(0.0f, 0.75f,  7.25f), glm::vec3(7.5f, 0.75f, 0.25f));
        addVisualWall(glm::vec3(-7.25f, 0.75f, 0.0f), glm::vec3(0.25f, 0.75f, 7.0f));
        addVisualWall(glm::vec3( 7.25f, 0.75f, 0.0f), glm::vec3(0.25f, 0.75f, 7.0f));

        addStaticBox(glm::vec3(0.0f, 1.7f, -7.25f), glm::vec3(7.5f, 1.7f, 0.25f), 0.5f, 0.6f);
        addStaticBox(glm::vec3(0.0f, 1.7f,  7.25f), glm::vec3(7.5f, 1.7f, 0.25f), 0.5f, 0.6f);
        addStaticBox(glm::vec3(-7.25f, 1.7f, 0.0f), glm::vec3(0.25f, 1.7f, 7.0f), 0.5f, 0.6f);
        addStaticBox(glm::vec3( 7.25f, 1.7f, 0.0f), glm::vec3(0.25f, 1.7f, 7.0f), 0.5f, 0.6f);

        // 4 Stone Corner Pillars (marble Perlin)
        Material pillar_mat;
        pillar_mat.procedural_type = ProceduralType::MARBLE;
        pillar_mat.noise_seed = 42u;
        pillar_mat.noise_scale = 2.2f;
        pillar_mat.turbulence_strength = 4.5f;
        pillar_mat.color_a = glm::vec3(0.84f, 0.82f, 0.78f);
        pillar_mat.color_b = glm::vec3(0.45f, 0.48f, 0.55f);
        pillar_mat.vein_color = glm::vec3(0.20f, 0.24f, 0.30f);
        pillar_mat.specular = glm::vec3(0.25f);
        pillar_mat.shininess = 48.0f;
        pillar_mat.reflectivity = 0.08f;

        const glm::vec2 pillar_xz[4] = {
            {-5.6f, -5.6f}, {5.6f, -5.6f}, {-5.6f, 5.6f}, {5.6f, 5.6f}
        };
        for (const auto& p : pillar_xz) {
            addBoxColliderObj(glm::vec3(p.x, 1.6f, p.y), glm::vec3(0.42f, 1.6f, 0.42f), pillar_mat, BodyMotionType::STATIC, 0.0f, 0.5f, 0.6f);
        }

        // Central Tiered Sanctum Altar (step-up friendly 0.26m step + plinth)
        Material altar_mat;
        altar_mat.diffuse = glm::vec3(0.65f, 0.62f, 0.58f);
        altar_mat.albedo_map = assets.runic_alb;
        altar_mat.normal_map = assets.runic_nrm;
        altar_mat.normal_strength = 0.9f;
        altar_mat.specular = glm::vec3(0.22f);
        altar_mat.shininess = 32.0f;
        addBoxColliderObj(glm::vec3(0.0f, 0.13f, 0.0f), glm::vec3(1.50f, 0.13f, 1.50f), altar_mat, BodyMotionType::STATIC, 0.0f, 0.5f, 0.6f);
        addBoxColliderObj(glm::vec3(0.0f, 0.38f, 0.0f), glm::vec3(0.90f, 0.12f, 0.90f), altar_mat, BodyMotionType::STATIC, 0.0f, 0.5f, 0.6f);

        // Decorative static OBJ meshes on altar & alcoves
        if (assets.pedestal_mesh) {
            Material ped_mat;
            ped_mat.diffuse = glm::vec3(0.80f, 0.78f, 0.72f);
            ped_mat.specular = glm::vec3(0.3f);
            ped_mat.shininess = 48.0f;
            auto ped = std::make_shared<Mesh>(assets.pedestal_mesh, ped_mat, false);
            ped->setTransform(Scenes::makeXform(glm::vec3(0.0f, 0.82f, 0.0f), glm::vec3(0.65f)));
            scene.addObject(ped);
            addMeshTieredColliders(ped, 4);
        }
        if (assets.goblet_mesh) {
            Material gold_mat;
            gold_mat.diffuse = glm::vec3(0.92f, 0.74f, 0.34f);
            gold_mat.specular = glm::vec3(0.95f, 0.85f, 0.55f);
            gold_mat.shininess = 128.0f;
            gold_mat.reflectivity = 0.55f;
            gold_mat.roughness = 0.08f;
            auto gob = std::make_shared<Mesh>(assets.goblet_mesh, gold_mat, false);
            gob->setTransform(Scenes::makeXform(glm::vec3(0.0f, 1.38f, 0.0f), glm::vec3(0.45f)));
            scene.addObject(gob);
            addMeshTieredColliders(gob, 4);
        }
        if (assets.bunny_mesh) {
            Material jade_mat;
            jade_mat.is_dielectric = true;
            jade_mat.ior = 1.54f;
            jade_mat.absorption_sigma = glm::vec3(1.1f, 0.15f, 0.55f);
            jade_mat.cast_caustic = false;
            auto bun = std::make_shared<Mesh>(assets.bunny_mesh, jade_mat, false);
            bun->setTransform(Scenes::makeXform(glm::vec3(-4.8f, 0.46f, 0.0f), glm::vec3(0.9f), 35.0f));
            scene.addObject(bun);
            addMeshTieredColliders(bun, 4);
        }
        if (assets.medallion_mesh) {
            Material med_mat;
            med_mat.diffuse = glm::vec3(0.85f, 0.72f, 0.42f);
            med_mat.reflectivity = 0.45f;
            med_mat.roughness = 0.12f;
            auto med = std::make_shared<Mesh>(assets.medallion_mesh, med_mat, true);
            med->setTransform(Scenes::makeXform(glm::vec3(0.0f, 1.35f, -6.92f), glm::vec3(0.85f)));
            scene.addObject(med);
            addMeshTieredColliders(med, 4);
        }

        // 3. Kinematic Moving Platforms (Horizontal Slider & Vertical Elevator)
        Material slider_mat = pillar_mat;
        slider_mat.color_a = glm::vec3(0.55f, 0.78f, 0.92f);
        slider_mat.emission = glm::vec3(0.06f, 0.16f, 0.28f);
        int hsl = addBoxColliderObj(glm::vec3(0.0f, 0.90f, -3.5f), glm::vec3(1.05f, 0.14f, 0.75f), slider_mat, BodyMotionType::KINEMATIC, 0.0f, 0.4f, 0.8f);
        bodies[hsl].platform_mode = 1u;
        bodies[hsl].anim_phase = 0.0f;

        Material lift_mat;
        lift_mat.procedural_type = ProceduralType::WOOD;
        lift_mat.noise_seed = 77u;
        lift_mat.noise_scale = 4.0f;
        lift_mat.color_a = glm::vec3(0.68f, 0.46f, 0.25f);
        lift_mat.color_b = glm::vec3(0.35f, 0.20f, 0.09f);
        lift_mat.specular = glm::vec3(0.25f);
        lift_mat.shininess = 32.0f;
        int vlf = addBoxColliderObj(glm::vec3(4.1f, 0.45f, -1.0f), glm::vec3(0.90f, 0.14f, 0.90f), lift_mat, BodyMotionType::KINEMATIC, 0.0f, 0.4f, 0.8f);
        bodies[vlf].platform_mode = 2u;
        bodies[vlf].anim_phase = 0.0f;

        // 4. Orbiting Sentinel Hazards (2 animated crimson orbs + PointLights)
        Material hazard_mat;
        hazard_mat.diffuse = glm::vec3(0.95f, 0.15f, 0.15f);
        hazard_mat.specular = glm::vec3(0.8f);
        hazard_mat.shininess = 96.0f;
        hazard_mat.emission = glm::vec3(2.8f, 0.35f, 0.18f);
        hazard_mat.reflectivity = 0.35f;

        for (int h = 0; h < 2; ++h) {
            const float ph = static_cast<float>(h) * PI;
            const glm::vec3 hp(2.4f * std::cos(ph), 1.25f, 2.4f * std::sin(ph));
            int bi = addSphereColliderObj(hp, 0.34f, hazard_mat, BodyMotionType::KINEMATIC, 0.0f, 0.7f, 0.3f);
            bodies[bi].is_hazard = true;
            bodies[bi].platform_mode = 3u;
            bodies[bi].anchor_pos = glm::vec3(0.0f, 1.25f, 0.0f);
            bodies[bi].anim_phase = ph;
            bodies[bi].base_color = glm::vec3(2.6f, 0.35f, 0.20f);
            auto hl = std::make_shared<PointLight>(hp, glm::vec3(2.4f, 0.35f, 0.20f), glm::vec3(20.0f), 0.35f);
            scene.addLight(hl);
            bodies[bi].light_ptr = hl;
        }

        // 5. Collectible Arcane Gems (4 glowing cyan/emerald orbs + PointLights)
        Material gem_mat;
        gem_mat.diffuse = glm::vec3(0.15f, 0.95f, 0.75f);
        gem_mat.specular = glm::vec3(0.9f);
        gem_mat.shininess = 128.0f;
        gem_mat.emission = glm::vec3(0.35f, 2.6f, 1.8f);
        gem_mat.reflectivity = 0.30f;

        const glm::vec3 gem_pos[4] = {
            { 0.0f, 1.85f,  0.0f},
            { 0.0f, 1.45f, -3.5f},
            { 4.1f, 2.55f, -1.0f},
            {-4.2f, 0.75f,  3.5f}
        };
        for (int g = 0; g < 4; ++g) {
            int bi = addSphereColliderObj(gem_pos[g], 0.24f, gem_mat, BodyMotionType::KINEMATIC, 0.0f, 0.5f, 0.3f);
            bodies[bi].is_collectible = true;
            bodies[bi].anim_phase = static_cast<float>(g) * 1.4f;
            bodies[bi].base_color = glm::vec3(0.45f, 2.6f, 1.85f);
            auto gl = std::make_shared<PointLight>(gem_pos[g], glm::vec3(0.45f, 2.6f, 1.85f), glm::vec3(22.0f), 0.35f);
            scene.addLight(gl);
            bodies[bi].light_ptr = gl;
            collectible_indices.push_back(bi);
        }

        // 6. Destructible Runic Crystal Targets (4 ruby targets)
        Material target_mat;
        target_mat.diffuse = glm::vec3(0.95f, 0.22f, 0.65f);
        target_mat.specular = glm::vec3(0.95f);
        target_mat.shininess = 128.0f;
        target_mat.emission = glm::vec3(2.2f, 0.32f, 1.4f);
        target_mat.reflectivity = 0.35f;

        const glm::vec3 target_pos[4] = {
            {-3.4f, 1.65f, -4.6f},
            { 3.4f, 1.65f, -4.6f},
            {-4.8f, 1.35f,  0.0f},
            { 5.6f, 3.65f,  5.6f}
        };
        for (int t = 0; t < 4; ++t) {
            int bi = addBoxColliderObj(target_pos[t], glm::vec3(0.28f, 0.38f, 0.28f), target_mat, BodyMotionType::KINEMATIC, 0.0f, 0.5f, 0.4f);
            bodies[bi].is_target = true;
            bodies[bi].anim_phase = static_cast<float>(t) * 1.1f;
            bodies[bi].base_color = glm::vec3(2.2f, 0.32f, 1.4f);
            target_indices.push_back(bi);
        }

        // 7. Stable Physics Crate & Sphere Stacks
        Material crate_mat;
        crate_mat.procedural_type = ProceduralType::WOOD;
        crate_mat.noise_seed = 91u;
        crate_mat.noise_scale = 3.2f;
        crate_mat.color_a = glm::vec3(0.72f, 0.52f, 0.30f);
        crate_mat.color_b = glm::vec3(0.42f, 0.26f, 0.12f);
        crate_mat.specular = glm::vec3(0.18f);
        crate_mat.shininess = 24.0f;

        // 3-Box Stack 1 (-3.8, ..., -1.8)
        for (int s = 0; s < 3; ++s) {
            int bi = addBoxColliderObj(glm::vec3(-3.8f, 0.30f + s * 0.60f, -1.8f), glm::vec3(0.30f),
                                       crate_mat, BodyMotionType::DYNAMIC, 2.0f, 0.20f, 0.72f);
            bodies[bi].is_crate = true;
        }
        // 3-Box Stack 2 (2.4, ..., 2.8)
        for (int s = 0; s < 3; ++s) {
            int bi = addBoxColliderObj(glm::vec3(2.4f, 0.30f + s * 0.60f, 2.8f), glm::vec3(0.30f),
                                       crate_mat, BodyMotionType::DYNAMIC, 2.0f, 0.20f, 0.72f);
            bodies[bi].is_crate = true;
        }

        // Chrome & Glass Dynamic Spheres
        Material chrome_mat;
        chrome_mat.diffuse = glm::vec3(0.88f, 0.90f, 0.94f);
        chrome_mat.specular = glm::vec3(0.95f);
        chrome_mat.shininess = 196.0f;
        chrome_mat.reflectivity = 0.85f;
        chrome_mat.roughness = 0.03f;

        Material emerald_glass;
        emerald_glass.is_dielectric = true;
        emerald_glass.ior = 1.52f;
        emerald_glass.absorption_sigma = glm::vec3(1.1f, 0.08f, 0.65f);

        addSphereColliderObj(glm::vec3(-2.3f, 0.32f, 2.4f), 0.32f, chrome_mat, BodyMotionType::DYNAMIC, 1.6f, 0.75f, 0.45f);
        addSphereColliderObj(glm::vec3(-1.4f, 0.32f, 2.4f), 0.32f, emerald_glass, BodyMotionType::DYNAMIC, 1.4f, 0.75f, 0.40f);

        // 8. Pre-Allocated Pooled Projectiles (12 slots + PointLights)
        Material proj_mat;
        proj_mat.diffuse = glm::vec3(0.35f, 0.85f, 1.0f);
        proj_mat.specular = glm::vec3(0.9f);
        proj_mat.shininess = 128.0f;
        proj_mat.emission = glm::vec3(2.5f, 5.2f, 7.5f);

        for (int p = 0; p < 12; ++p) {
            int bi = addSphereColliderObj(glm::vec3(0.0f, -500.0f, 0.0f), 0.14f, proj_mat,
                                          BodyMotionType::DYNAMIC, 0.35f, 0.82f, 0.20f);
            bodies[bi].active = false;
            bodies[bi].is_projectile = true;
            bodies[bi].linear_damping = 0.01f;
            bodies[bi].base_color = glm::vec3(1.2f, 2.8f, 4.2f);
            auto pl = std::make_shared<PointLight>(glm::vec3(0.0f, -500.0f, 0.0f), glm::vec3(0.0f), glm::vec3(0.0f), 0.45f);
            scene.addLight(pl);
            bodies[bi].light_ptr = pl;
            projectile_pool.push_back(bi);
        }

        // 9. Pre-Allocated Pooled Crystal Shards (24 slots, 12 with PointLights)
        Material shard_mat;
        shard_mat.diffuse = glm::vec3(1.0f, 0.35f, 0.75f);
        shard_mat.specular = glm::vec3(0.9f);
        shard_mat.shininess = 128.0f;
        shard_mat.emission = glm::vec3(3.2f, 0.75f, 2.1f);

        for (int sh = 0; sh < 24; ++sh) {
            int bi = addBoxColliderObj(glm::vec3(0.0f, -500.0f, 0.0f), glm::vec3(0.09f), shard_mat,
                                       BodyMotionType::DYNAMIC, 0.20f, 0.72f, 0.40f);
            bodies[bi].active = false;
            bodies[bi].is_shard = true;
            bodies[bi].base_color = glm::vec3(1.4f, 0.35f, 0.95f);
            if (sh < 12) {
                auto sl = std::make_shared<PointLight>(glm::vec3(0.0f, -500.0f, 0.0f), glm::vec3(0.0f), glm::vec3(0.0f), 0.55f);
                scene.addLight(sl);
                bodies[bi].light_ptr = sl;
            }
            shard_pool.push_back(bi);
        }

        // 10. Pre-Allocated Bonus Arcane Orbs for `K` shower (160 slots for large dynamic TLAS stress)
        Material orb_mat;
        orb_mat.diffuse = glm::vec3(0.95f, 0.72f, 0.25f);
        orb_mat.specular = glm::vec3(0.95f);
        orb_mat.shininess = 128.0f;
        orb_mat.reflectivity = 0.65f;
        orb_mat.roughness = 0.05f;
        orb_mat.emission = glm::vec3(0.45f, 0.28f, 0.08f);

        for (int o = 0; o < 160; ++o) {
            int bi = addSphereColliderObj(glm::vec3(0.0f, -500.0f, 0.0f), 0.22f, orb_mat,
                                          BodyMotionType::DYNAMIC, 0.8f, 0.85f, 0.35f);
            bodies[bi].active = false;
            bodies[bi].is_orb = true;
            orb_pool.push_back(bi);
        }

        // 11. Overhead Arena QuadAreaLight + 2 Fill PointLights
        scene.addAreaLight(std::make_shared<QuadAreaLight>(
            glm::vec3(-2.4f, 6.4f, 2.4f),
            glm::vec3(4.8f, 0.0f, 0.0f),
            glm::vec3(0.0f, 0.0f, -4.8f),
            glm::vec3(2.8f, 2.6f, 2.3f),
            glm::vec3(4.2f, 3.9f, 3.5f),
            true,
            0.16f
        ));
        scene.addLight(std::make_shared<PointLight>(
            glm::vec3(-4.2f, 4.2f, 3.5f),
            glm::vec3(1.1f, 1.3f, 1.8f),
            glm::vec3(40.0f), 0.20f
        ));
        scene.addLight(std::make_shared<PointLight>(
            glm::vec3(4.2f, 4.2f, -3.5f),
            glm::vec3(1.7f, 1.25f, 0.95f),
            glm::vec3(40.0f), 0.20f
        ));

        return scene;
    }

    void bindSceneMappings(const GPUSceneData& packed) {
        init_pos.resize(bodies.size());
        init_rot.resize(bodies.size());
        for (size_t i = 0; i < bodies.size(); ++i) {
            RigidBody& b = bodies[i];
            if (b.obj_ptr) {
                auto it = packed.obj_ptr_to_idx.find(b.obj_ptr.get());
                if (it != packed.obj_ptr_to_idx.end()) {
                    b.obj_idx = static_cast<int32_t>(it->second);
                    if (it->second < packed.obj_to_mesh_inst.size()) {
                        b.mesh_inst_idx = packed.obj_to_mesh_inst[it->second];
                    }
                }
            }
            if (b.light_ptr) {
                auto it = packed.light_ptr_to_idx.find(b.light_ptr.get());
                if (it != packed.light_ptr_to_idx.end()) {
                    b.light_idx = static_cast<int32_t>(it->second);
                }
            }
            b.curr_world_transform = b.buildWorldMatrix();
            b.prev_world_transform = b.curr_world_transform;
            init_pos[i] = b.pos;
            init_rot[i] = b.rot;
        }
        initialized = true;
    }

    void addMeshTieredColliders(const std::shared_ptr<Mesh>& mesh, int num_slabs = 4) {
        if (!mesh || !mesh->data || mesh->data->vertices.empty()) return;
        const bool has_xf = mesh->has_transform;
        const glm::mat4 M = mesh->transform;

        float min_y = INF;
        float max_y = -INF;
        std::vector<glm::vec3> wpts;
        wpts.reserve(mesh->data->vertices.size());
        for (const MeshVertex& v : mesh->data->vertices) {
            const glm::vec3 wp = has_xf ? glm::vec3(M * glm::vec4(v.pos, 1.0f)) : v.pos;
            wpts.push_back(wp);
            min_y = std::min(min_y, wp.y);
            max_y = std::max(max_y, wp.y);
        }
        const float height_y = max_y - min_y;
        const int S = (height_y < 0.08f) ? 1 : std::clamp(num_slabs, 1, 6);
        const float step_y = std::max(height_y, 0.04f) / static_cast<float>(S);

        for (int s = 0; s < S; ++s) {
            const float y_lo = min_y + static_cast<float>(s) * step_y - 1e-4f;
            const float y_hi = (s + 1 == S) ? (max_y + 1e-4f) : (min_y + static_cast<float>(s + 1) * step_y + 1e-4f);
            glm::vec3 bmin(INF), bmax(-INF);
            int count = 0;
            if (!mesh->data->triangles.empty()) {
                auto expandEdgeClip = [&](const glm::vec3& a, const glm::vec3& b) {
                    if (a.y >= y_lo && a.y <= y_hi) { bmin = glm::min(bmin, a); bmax = glm::max(bmax, a); ++count; }
                    if (b.y >= y_lo && b.y <= y_hi) { bmin = glm::min(bmin, b); bmax = glm::max(bmax, b); ++count; }
                    const float dy = b.y - a.y;
                    if (std::abs(dy) > 1e-6f) {
                        for (float y_cut : {y_lo, y_hi}) {
                            const float t = (y_cut - a.y) / dy;
                            if (t >= 0.0f && t <= 1.0f) {
                                const glm::vec3 p = a + t * (b - a);
                                bmin = glm::min(bmin, p);
                                bmax = glm::max(bmax, p);
                                ++count;
                            }
                        }
                    }
                };
                for (const MeshTriangle& tri : mesh->data->triangles) {
                    const glm::vec3& p0 = wpts[tri.i0];
                    const glm::vec3& p1 = wpts[tri.i1];
                    const glm::vec3& p2 = wpts[tri.i2];
                    const float tmin_y = std::min({p0.y, p1.y, p2.y});
                    const float tmax_y = std::max({p0.y, p1.y, p2.y});
                    if (tmax_y < y_lo || tmin_y > y_hi) continue;
                    expandEdgeClip(p0, p1);
                    expandEdgeClip(p1, p2);
                    expandEdgeClip(p2, p0);
                }
            } else {
                for (const glm::vec3& wp : wpts) {
                    if (wp.y >= y_lo && wp.y <= y_hi) {
                        bmin = glm::min(bmin, wp);
                        bmax = glm::max(bmax, wp);
                        ++count;
                    }
                }
            }
            if (count == 0) continue;
            const glm::vec3 center = 0.5f * (bmin + bmax);
            const glm::vec3 half_ext = glm::max(0.5f * (bmax - bmin), glm::vec3(0.035f));
            addStaticBox(center, half_ext, 0.45f, 0.65f);
        }
    }

    void initFromExistingScene(const Scene& scene, const GPUSceneData& packed) {
        clear();
        is_arena = false;

        bool has_floor_plane = false;
        float lowest_floor_y = 0.0f;
        for (const auto& obj : scene.infinite_objects) {
            if (!obj) continue;
            if (const auto* pl = dynamic_cast<const Plane*>(obj.get())) {
                const glm::vec3 pw = pl->has_transform
                    ? glm::vec3(pl->transform * glm::vec4(pl->point, 1.0f))
                    : pl->point;
                glm::vec3 nw = pl->has_transform ? (pl->normal_matrix * pl->normal) : pl->normal;
                const float nlen = glm::length(nw);
                nw = (nlen > 1e-6f) ? (nw / nlen) : glm::vec3(0.0f, 1.0f, 0.0f);
                addStaticPlane(pw, nw, 0.5f, 0.6f, obj);
                if (nw.y > 0.7f) {
                    lowest_floor_y = has_floor_plane ? std::min(lowest_floor_y, pw.y) : pw.y;
                    has_floor_plane = true;
                }
            }
        }
        ground_y = has_floor_plane ? lowest_floor_y : 0.0f;
        if (!has_floor_plane) {
            addStaticPlane(glm::vec3(0.0f, ground_y, 0.0f), glm::vec3(0.0f, 1.0f, 0.0f), 0.5f, 0.6f, nullptr);
        }

        auto bindIdx = [&](RigidBody& b, const std::shared_ptr<Object>& obj) {
            auto it = packed.obj_ptr_to_idx.find(obj.get());
            if (it != packed.obj_ptr_to_idx.end()) {
                b.obj_idx = static_cast<int32_t>(it->second);
                if (it->second < packed.obj_to_mesh_inst.size()) {
                    b.mesh_inst_idx = packed.obj_to_mesh_inst[it->second];
                }
            }
        };

        for (const auto& obj : scene.bounded_objects) {
            if (!obj) continue;
            if (const auto* bx = dynamic_cast<const Box*>(obj.get())) {
                const glm::vec3 c_l = 0.5f * (bx->bmin + bx->bmax);
                const glm::vec3 h_l = glm::max(0.5f * (bx->bmax - bx->bmin), glm::vec3(0.02f));
                RigidBody b;
                b.shape = ColliderShape::BOX;
                b.motion = BodyMotionType::STATIC;
                if (bx->has_transform) {
                    const glm::mat4& M = bx->transform;
                    const glm::vec3 col0(M[0]);
                    const glm::vec3 col1(M[1]);
                    const glm::vec3 col2(M[2]);
                    const float sx = std::max(1e-4f, glm::length(col0));
                    const float sy = std::max(1e-4f, glm::length(col1));
                    const float sz = std::max(1e-4f, glm::length(col2));
                    b.pos = b.prev_pos = b.anchor_pos = glm::vec3(M * glm::vec4(c_l, 1.0f));
                    b.half_extents = glm::max(glm::vec3(h_l.x * sx, h_l.y * sy, h_l.z * sz), glm::vec3(0.02f));
                    b.rot = b.prev_rot = detail::quatFromOrthonormalCols(col0 / sx, col1 / sy, col2 / sz);
                } else {
                    b.pos = b.prev_pos = b.anchor_pos = c_l;
                    b.half_extents = h_l;
                }
                b.visual_scale = 2.0f * b.half_extents;
                b.restitution = 0.5f;
                b.friction = 0.6f;
                b.recomputeInertia();
                bindIdx(b, obj);
                bodies.push_back(b);
            } else if (const auto* sp = dynamic_cast<const Sphere*>(obj.get())) {
                RigidBody b;
                b.shape = ColliderShape::SPHERE;
                b.motion = BodyMotionType::STATIC;
                if (sp->has_transform) {
                    const glm::mat4& M = sp->transform;
                    const float sx = glm::length(glm::vec3(M[0]));
                    const float sy = glm::length(glm::vec3(M[1]));
                    const float sz = glm::length(glm::vec3(M[2]));
                    const float s_max = std::max({sx, sy, sz, 1e-4f});
                    b.pos = b.prev_pos = b.anchor_pos = glm::vec3(M * glm::vec4(sp->center, 1.0f));
                    b.radius = std::max(0.03f, sp->radius * s_max);
                } else {
                    b.pos = b.prev_pos = b.anchor_pos = sp->center;
                    b.radius = std::max(0.03f, sp->radius);
                }
                b.visual_scale = glm::vec3(b.radius);
                b.restitution = 0.5f;
                b.friction = 0.6f;
                b.recomputeInertia();
                bindIdx(b, obj);
                bodies.push_back(b);
            } else if (const auto* qd = dynamic_cast<const Quad*>(obj.get())) {
                const glm::vec3 c_w = qd->has_transform
                    ? glm::vec3(qd->transform * glm::vec4(qd->corner, 1.0f))
                    : qd->corner;
                const glm::vec3 u_w = qd->has_transform
                    ? glm::vec3(qd->transform * glm::vec4(qd->u_vec, 0.0f))
                    : qd->u_vec;
                const glm::vec3 v_w = qd->has_transform
                    ? glm::vec3(qd->transform * glm::vec4(qd->v_vec, 0.0f))
                    : qd->v_vec;
                const float lu = glm::length(u_w);
                const float lv = glm::length(v_w);
                const glm::vec3 n_raw = glm::cross(u_w, v_w);
                const float ln = glm::length(n_raw);
                if (lu > 1e-5f && lv > 1e-5f && ln > 1e-6f) {
                    const glm::vec3 e_u = u_w / lu;
                    const glm::vec3 e_n = n_raw / ln;
                    const glm::vec3 e_v = glm::normalize(glm::cross(e_n, e_u));
                    RigidBody b;
                    b.shape = ColliderShape::BOX;
                    b.motion = BodyMotionType::STATIC;
                    b.pos = b.prev_pos = b.anchor_pos = c_w + 0.5f * (u_w + v_w);
                    b.half_extents = glm::vec3(
                        std::max(0.04f, 0.5f * lu),
                        std::max(0.04f, 0.5f * std::abs(glm::dot(v_w, e_v))),
                        0.04f
                    );
                    b.rot = b.prev_rot = detail::quatFromOrthonormalCols(e_u, e_v, e_n);
                    b.visual_scale = 2.0f * b.half_extents;
                    b.restitution = 0.5f;
                    b.friction = 0.6f;
                    b.recomputeInertia();
                    bindIdx(b, obj);
                    bodies.push_back(b);
                }
            } else if (auto mesh = std::dynamic_pointer_cast<Mesh>(obj)) {
                addMeshTieredColliders(mesh, 4);
            }
        }

        player = PlayerState{};
        player.feet_pos = glm::vec3(
            scene.camera.getEye().x,
            std::max(ground_y, scene.camera.getEye().y - 1.45f),
            scene.camera.getEye().z
        );
        init_pos.resize(bodies.size());
        init_rot.resize(bodies.size());
        for (size_t i = 0; i < bodies.size(); ++i) {
            init_pos[i] = bodies[i].pos;
            init_rot[i] = bodies[i].rot;
        }
        initialized = true;
    }

    void resolveFreeFlyCamera(glm::vec3& eye, float cam_radius = 0.24f) const {
        if (!initialized) return;
        for (int iter = 0; iter < 4; ++iter) {
            for (const RigidBody& b : bodies) {
                if (!b.active) continue;
                if (b.is_collectible || b.is_projectile || b.is_shard || b.is_orb) continue;

                if (b.shape == ColliderShape::SPHERE) {
                    const glm::vec3 diff = eye - b.pos;
                    const float sum_r = cam_radius + b.radius;
                    const float d2 = glm::dot(diff, diff);
                    if (d2 < sum_r * sum_r) {
                        const float dist = std::sqrt(d2);
                        const glm::vec3 n = (dist > 1e-6f) ? (diff / dist) : glm::vec3(0.0f, 1.0f, 0.0f);
                        eye += n * (sum_r - dist);
                    }
                } else if (b.shape == ColliderShape::BOX) {
                    glm::vec3 n_w(0.0f);
                    float pen = 0.0f;
                    if (detail::sphereVsBox(eye, cam_radius, b, n_w, pen)) {
                        eye += n_w * pen;
                    }
                } else if (b.shape == ColliderShape::PLANE) {
                    const float d = glm::dot(eye - b.pos, b.plane_normal) - cam_radius;
                    if (d < 0.0f) {
                        eye += b.plane_normal * (-d);
                    }
                }
            }
            if (eye.y < ground_y + cam_radius) {
                eye.y = ground_y + cam_radius;
            }
        }
    }

    bool hasCapsuleOverlap(const glm::vec3& feet_pos, float radius, float height) const {
        const glm::vec3 cap_a = feet_pos + glm::vec3(0.0f, radius, 0.0f);
        const glm::vec3 cap_b = feet_pos + glm::vec3(0.0f, std::max(radius, height - radius), 0.0f);
        for (const RigidBody& b : bodies) {
            if (!b.active) continue;
            if (b.is_collectible || b.is_projectile || b.is_shard || b.is_orb) continue;
            glm::vec3 n_w(0.0f);
            float pen = 0.0f;
            if (b.shape == ColliderShape::BOX) {
                if (detail::capsuleVsBox(cap_a, cap_b, radius - 1e-3f, b, n_w, pen) && pen > 2e-3f) return true;
            } else if (b.shape == ColliderShape::SPHERE) {
                if (detail::capsuleVsSphere(cap_a, cap_b, radius - 1e-3f, b, n_w, pen) && pen > 2e-3f) return true;
            }
        }
        return false;
    }

    void resetGame(CameraState& cam) {
        if (!initialized) return;
        time_sec = 0.0f;
        for (size_t i = 0; i < bodies.size(); ++i) {
            RigidBody& b = bodies[i];
            b.pos = b.prev_pos = init_pos[i];
            b.rot = b.prev_rot = init_rot[i];
            b.vel = glm::vec3(0.0f);
            b.ang_vel = glm::vec3(0.0f);
            b.ttl = 0.0f;
            b.active = !(b.is_projectile || b.is_shard || b.is_orb);
            b.curr_world_transform = b.buildWorldMatrix();
            b.prev_world_transform = b.curr_world_transform;
        }
        player = PlayerState{};
        if (is_arena) {
            player.feet_pos = glm::vec3(0.0f, 0.0f, 5.2f);
            cam.eye = player.eyePos();
            cam.yaw_rad = -PI * 0.5f;
            cam.pitch_rad = 0.0f;
            cam.updateBasisFromYawPitch();
        }
    }

    void clear() {
        bodies.clear();
        projectile_pool.clear();
        shard_pool.clear();
        orb_pool.clear();
        target_indices.clear();
        collectible_indices.clear();
        init_pos.clear();
        init_rot.clear();
        proj_cursor = 0;
        shard_cursor = 0;
        orb_cursor = 0;
        time_sec = 0.0f;
        ground_y = 0.0f;
        is_arena = false;
        initialized = false;
    }

    int addStaticPlane(const glm::vec3& pt, const glm::vec3& normal, float rest, float fric, std::shared_ptr<Object> obj) {
        RigidBody b;
        b.shape = ColliderShape::PLANE;
        b.motion = BodyMotionType::STATIC;
        b.pos = b.prev_pos = pt;
        b.plane_normal = glm::normalize(normal);
        b.restitution = rest;
        b.friction = fric;
        b.obj_ptr = std::move(obj);
        b.recomputeInertia();
        const int idx = static_cast<int>(bodies.size());
        bodies.push_back(b);
        return idx;
    }

    int addDynamicSphere(const glm::vec3& pos, float radius, float mass, float rest, float fric) {
        RigidBody b;
        b.shape = ColliderShape::SPHERE;
        b.motion = BodyMotionType::DYNAMIC;
        b.pos = b.prev_pos = pos;
        b.radius = radius;
        b.visual_scale = glm::vec3(radius);
        b.mass = mass;
        b.restitution = rest;
        b.friction = fric;
        b.recomputeInertia();
        const int idx = static_cast<int>(bodies.size());
        bodies.push_back(b);
        return idx;
    }

    int addDynamicBox(const glm::vec3& pos, const glm::vec3& half_ext, float mass, float rest, float fric) {
        RigidBody b;
        b.shape = ColliderShape::BOX;
        b.motion = BodyMotionType::DYNAMIC;
        b.pos = b.prev_pos = pos;
        b.half_extents = half_ext;
        b.visual_scale = 2.0f * half_ext;
        b.mass = mass;
        b.restitution = rest;
        b.friction = fric;
        b.recomputeInertia();
        const int idx = static_cast<int>(bodies.size());
        bodies.push_back(b);
        return idx;
    }

    int addStaticBox(const glm::vec3& pos, const glm::vec3& half_ext, float rest, float fric) {
        RigidBody b;
        b.shape = ColliderShape::BOX;
        b.motion = BodyMotionType::STATIC;
        b.pos = b.prev_pos = pos;
        b.half_extents = half_ext;
        b.visual_scale = 2.0f * half_ext;
        b.mass = 0.0f;
        b.restitution = rest;
        b.friction = fric;
        b.recomputeInertia();
        const int idx = static_cast<int>(bodies.size());
        bodies.push_back(b);
        return idx;
    }

    bool fireBlaster(const CameraState& cam) {
        // Throw held telekinesis object if holding
        if (player.held_body_idx >= 0 && player.held_body_idx < static_cast<int>(bodies.size())) {
            RigidBody& held = bodies[player.held_body_idx];
            if (held.active) {
                held.vel = cam.forward * 19.0f;
                held.ang_vel = glm::vec3(2.0f, 3.0f, -1.5f);
            }
            player.held_body_idx = -1;
            player.blaster_cooldown = player.blaster_interval;
            return true;
        }
        if (projectile_pool.empty() || player.blaster_cooldown > 0.0f) return false;

        const int pidx = projectile_pool[static_cast<size_t>(proj_cursor) % projectile_pool.size()];
        ++proj_cursor;

        RigidBody& pr = bodies[pidx];
        pr.active = true;
        pr.pos = pr.prev_pos = cam.eye + cam.forward * 0.65f - cam.up * 0.12f;
        pr.vel = cam.forward * 17.0f;
        pr.rot = pr.prev_rot = glm::quat(1.0f, 0.0f, 0.0f, 0.0f);
        pr.ang_vel = glm::vec3(0.0f);
        pr.ttl = 2.6f;

        player.blaster_cooldown = player.blaster_interval;
        ++player.shots_fired;
        return true;
    }

    bool toggleTelekinesis(const CameraState& cam) {
        if (player.held_body_idx >= 0) {
            player.held_body_idx = -1;
            return false;
        }
        int best_idx = -1;
        float best_score = 1e30f;
        for (size_t i = 0; i < bodies.size(); ++i) {
            const RigidBody& b = bodies[i];
            if (!b.active || b.motion != BodyMotionType::DYNAMIC || b.is_projectile || b.is_shard) continue;
            const glm::vec3 to_b = b.pos - cam.eye;
            const float d = glm::length(to_b);
            if (d < 0.4f || d > 4.5f) continue;
            const float align = glm::dot(to_b / d, cam.forward);
            if (align < 0.78f) continue;
            const float s = d - 2.0f * align;
            if (s < best_score) {
                best_score = s;
                best_idx = static_cast<int>(i);
            }
        }
        if (best_idx >= 0) {
            player.held_body_idx = best_idx;
            return true;
        }
        return false;
    }

    void spawnOrbShower() {
        if (orb_pool.empty()) return;
        for (int k = 0; k < 12; ++k) {
            const int idx = orb_pool[static_cast<size_t>(orb_cursor) % orb_pool.size()];
            ++orb_cursor;
            RigidBody& b = bodies[idx];
            const float angle = time_sec * 2.1f + static_cast<float>(k) * (2.0f * PI / 12.0f);
            b.active = true;
            b.pos = b.prev_pos = glm::vec3(1.6f * std::cos(angle), 3.4f + 0.18f * k, 1.6f * std::sin(angle));
            b.vel = glm::vec3(-1.4f * std::cos(angle), 0.5f, -1.4f * std::sin(angle));
            b.ang_vel = glm::vec3(1.5f, -2.0f, 1.0f);
            b.ttl = 18.0f;
        }
    }

    void shatterTarget(int target_idx) {
        RigidBody& tgt = bodies[target_idx];
        if (!tgt.active) return;
        tgt.active = false;
        tgt.ttl = 0.0f;

        ++player.target_hits;
        ++player.combo_streak;
        player.combo_timer = 4.5f;
        player.combo_mult = std::clamp(1u + player.combo_streak / 2u, 1u, 8u);
        player.score += 150u * player.combo_mult;
        player.hit_marker_alpha = 1.0f;
        player.pickup_flash_alpha = std::max(player.pickup_flash_alpha, 0.45f);

        for (int s = 0; s < 6; ++s) {
            if (shard_pool.empty()) break;
            const int sidx = shard_pool[static_cast<size_t>(shard_cursor) % shard_pool.size()];
            ++shard_cursor;
            RigidBody& sh = bodies[sidx];
            const float a = static_cast<float>(s) * (2.0f * PI / 6.0f) + time_sec * 3.1f;
            const glm::vec3 dir = glm::normalize(glm::vec3(std::cos(a), 0.55f + 0.12f * (s % 3), std::sin(a)));
            sh.active = true;
            sh.pos = sh.prev_pos = tgt.pos + dir * 0.18f;
            sh.vel = dir * (4.2f + 1.1f * static_cast<float>(s % 3));
            sh.ang_vel = glm::vec3(6.0f * std::sin(a), 8.0f, 6.0f * std::cos(a));
            sh.ttl = 2.2f;
        }
    }

    void checkWaveProgression() {
        if (!is_arena || (target_indices.empty() && collectible_indices.empty())) return;
        int alive_targets = 0;
        int alive_gems = 0;
        for (int idx : target_indices) {
            if (bodies[idx].active) ++alive_targets;
        }
        for (int idx : collectible_indices) {
            if (bodies[idx].active) ++alive_gems;
        }
        if (alive_targets == 0 && alive_gems == 0) {
            ++player.wave;
            player.health = std::min(player.max_health, player.health + 25.0f);
            player.pickup_flash_alpha = 0.8f;
            for (int idx : target_indices) {
                bodies[idx].active = true;
                bodies[idx].pos = bodies[idx].prev_pos = init_pos[idx];
            }
            for (int idx : collectible_indices) {
                bodies[idx].active = true;
                bodies[idx].pos = bodies[idx].prev_pos = init_pos[idx];
            }
        }
    }

    void runBotAI(float dt, CameraState& cam) {
        // Aim smoothly toward nearest active crystal target or collectible gem, orbit/jump, fire blaster
        int aim_idx = -1;
        float best_d = 1e30f;
        for (int idx : target_indices) {
            if (!bodies[idx].active) continue;
            const float d = glm::length(bodies[idx].pos - cam.eye);
            if (d < best_d) { best_d = d; aim_idx = idx; }
        }
        if (aim_idx < 0) {
            for (int idx : collectible_indices) {
                if (!bodies[idx].active) continue;
                const float d = glm::length(bodies[idx].pos - cam.eye);
                if (d < best_d) { best_d = d; aim_idx = idx; }
            }
        }

        if (aim_idx >= 0) {
            const glm::vec3 to_tgt = glm::normalize(bodies[aim_idx].pos - cam.eye);
            const float target_yaw = std::atan2(to_tgt.z, to_tgt.x);
            const float target_pitch = std::asin(glm::clamp(to_tgt.y, -0.95f, 0.95f));
            float dyaw = target_yaw - cam.yaw_rad;
            while (dyaw > PI) dyaw -= 2.0f * PI;
            while (dyaw < -PI) dyaw += 2.0f * PI;
            const float blend = std::min(1.0f, dt * 8.0f);
            cam.yaw_rad += dyaw * blend;
            cam.pitch_rad += (target_pitch - cam.pitch_rad) * blend;
            cam.updateBasisFromYawPitch();

            if (bodies[aim_idx].is_target && std::abs(dyaw) < 0.22f && player.blaster_cooldown <= 0.0f) {
                fireBlaster(cam);
            }
        }
    }

    void step(float dt,
              bool game_mode,
              const glm::vec3& wish_move_xz,
              bool jump_pressed,
              bool crouch_held,
              bool sprint_held,
              CameraState& cam,
              bool bot_ai_active = false) {
        if (dt <= 0.0f) return;
        const float clamped_dt = std::min(dt, 0.05f);
        time_sec += clamped_dt;

        if (bot_ai_active && game_mode) {
            runBotAI(clamped_dt, cam);
        }

        // Decay HUD timers
        player.blaster_cooldown = std::max(0.0f, player.blaster_cooldown - clamped_dt);
        player.iframes = std::max(0.0f, player.iframes - clamped_dt);
        player.hit_marker_alpha = std::max(0.0f, player.hit_marker_alpha - clamped_dt * 3.0f);
        player.damage_flash_alpha = std::max(0.0f, player.damage_flash_alpha - clamped_dt * 2.2f);
        player.pickup_flash_alpha = std::max(0.0f, player.pickup_flash_alpha - clamped_dt * 2.5f);
        if (player.combo_timer > 0.0f) {
            player.combo_timer = std::max(0.0f, player.combo_timer - clamped_dt);
            if (player.combo_timer <= 0.0f) {
                player.combo_streak = 0u;
                player.combo_mult = 1u;
            }
        }

        // Update TTLs for pooled projectiles/shards/orbs
        for (RigidBody& b : bodies) {
            if (!b.active) continue;
            if (b.ttl > 0.0f) {
                b.ttl -= clamped_dt;
                if (b.ttl <= 0.0f) {
                    b.active = false;
                    b.vel = glm::vec3(0.0f);
                    b.ang_vel = glm::vec3(0.0f);
                }
            }
        }

        // Telekinesis spring-damper hold
        if (player.held_body_idx >= 0 && player.held_body_idx < static_cast<int>(bodies.size())) {
            RigidBody& held = bodies[player.held_body_idx];
            if (!held.active || held.motion != BodyMotionType::DYNAMIC) {
                player.held_body_idx = -1;
            } else {
                const glm::vec3 hold_pt = cam.eye + cam.forward * 1.8f;
                const glm::vec3 err = hold_pt - held.pos;
                held.vel = err * 16.0f;
                held.ang_vel *= 0.85f;
            }
        }

        // 4-substep rigid-body + player simulation (dt_sub <= 1/240s)
        const int num_substeps = 4;
        const float dt_sub = clamped_dt / static_cast<float>(num_substeps);

        for (int sub = 0; sub < num_substeps; ++sub) {
            const float sub_t = time_sec - clamped_dt + (static_cast<float>(sub) + 1.0f) * dt_sub;

            // 1. Update kinematic animations & store prev transforms
            for (RigidBody& b : bodies) {
                b.prev_pos = b.pos;
                b.prev_rot = b.rot;
                if (!b.active) continue;

                if (b.platform_mode == 1u) {
                    // Horizontal Slider
                    b.pos.x = b.anchor_pos.x + std::sin(sub_t * 1.1f + b.anim_phase) * 2.6f;
                    b.vel = (b.pos - b.prev_pos) / dt_sub;
                } else if (b.platform_mode == 2u) {
                    // Vertical Elevator Lift
                    b.pos.y = b.anchor_pos.y + (0.5f + 0.5f * std::sin(sub_t * 1.3f + b.anim_phase)) * 1.85f;
                    b.vel = (b.pos - b.prev_pos) / dt_sub;
                } else if (b.platform_mode == 3u) {
                    // Orbiting Sentinel Hazard
                    const float a = sub_t * 1.35f + b.anim_phase;
                    b.pos = b.anchor_pos + glm::vec3(2.45f * std::cos(a), 0.22f * std::sin(a * 2.0f), 2.45f * std::sin(a));
                    b.vel = (b.pos - b.prev_pos) / dt_sub;
                } else if (b.is_collectible) {
                    b.pos.y = b.anchor_pos.y + 0.14f * std::sin(sub_t * 2.6f + b.anim_phase);
                    b.rot = glm::angleAxis(sub_t * 1.8f + b.anim_phase, glm::vec3(0.0f, 1.0f, 0.0f));
                } else if (b.is_target) {
                    b.pos.y = b.anchor_pos.y + 0.10f * std::sin(sub_t * 2.0f + b.anim_phase);
                    b.rot = glm::angleAxis(sub_t * 1.2f + b.anim_phase, glm::vec3(0.0f, 1.0f, 0.0f));
                }
            }

            // 2. Integrate dynamic bodies + Swept Sphere CCD for fast projectiles
            for (size_t i = 0; i < bodies.size(); ++i) {
                RigidBody& b = bodies[i];
                if (!b.active || b.motion != BodyMotionType::DYNAMIC) continue;

                const bool is_held = (static_cast<int>(i) == player.held_body_idx);
                if (!b.is_projectile && !is_held) {
                    b.vel.y += kGravity * dt_sub;
                }
                if (!is_held) {
                    b.vel *= std::max(0.0f, 1.0f - b.linear_damping * dt_sub);
                    b.ang_vel *= std::max(0.0f, 1.0f - b.angular_damping * dt_sub);
                }

                const float travel = glm::length(b.vel) * dt_sub;
                if (b.is_projectile && b.shape == ColliderShape::SPHERE && travel > 0.45f * b.radius && travel > 1e-6f) {
                    const glm::vec3 dir = glm::normalize(b.vel);
                    float best_t = travel + 1.0f;
                    glm::vec3 best_n(0.0f, 1.0f, 0.0f);
                    int hit_body = -1;

                    for (size_t j = 0; j < bodies.size(); ++j) {
                        if (j == i || !bodies[j].active) continue;
                        const RigidBody& other = bodies[j];
                        if (other.is_shard || other.is_collectible) continue;

                        float t_hit = 0.0f;
                        glm::vec3 n_hit(0.0f);
                        bool got = false;
                        if (other.shape == ColliderShape::PLANE) {
                            const float denom = glm::dot(dir, other.plane_normal);
                            if (denom < -1e-6f) {
                                const float dist = glm::dot(b.pos - other.pos, other.plane_normal) - b.radius;
                                const float t = (dist <= 0.0f) ? 0.0f : (-dist / denom);
                                if (t >= 0.0f && t <= travel) {
                                    t_hit = t;
                                    n_hit = other.plane_normal;
                                    got = true;
                                }
                            }
                        } else if (other.shape == ColliderShape::BOX) {
                            got = detail::sweptSphereVsBox(b.pos, dir, travel, b.radius, other, t_hit, n_hit);
                        } else if (other.shape == ColliderShape::SPHERE) {
                            got = detail::sweptSphereVsSphere(b.pos, dir, travel, b.radius + other.radius, other.pos, t_hit, n_hit);
                        }
                        if (got && t_hit < best_t) {
                            best_t = t_hit;
                            best_n = n_hit;
                            hit_body = static_cast<int>(j);
                        }
                    }

                    if (hit_body >= 0) {
                        b.pos += dir * std::max(0.0f, best_t - 1e-4f);
                        RigidBody& tgt = bodies[hit_body];
                        if (tgt.is_target) {
                            shatterTarget(hit_body);
                            b.active = false;
                            b.vel = glm::vec3(0.0f);
                            continue;
                        }
                        if (tgt.motion == BodyMotionType::DYNAMIC) {
                            tgt.vel += b.vel * 0.45f;
                            tgt.ang_vel += glm::vec3(3.0f, -4.0f, 2.5f);
                        }
                        const float e = std::max(b.restitution, tgt.restitution);
                        const float vn = glm::dot(b.vel, best_n);
                        if (vn < 0.0f) {
                            b.vel -= (1.0f + e) * vn * best_n;
                        }
                        continue;
                    }
                }

                b.pos += b.vel * dt_sub;
                const float w_len = glm::length(b.ang_vel);
                if (w_len > 1e-6f) {
                    const glm::quat dq = glm::angleAxis(w_len * dt_sub, b.ang_vel / w_len);
                    b.rot = glm::normalize(dq * b.rot);
                }
            }

            // 3. Narrowphase Collision Detection
            std::vector<ContactManifold> manifolds;
            manifolds.reserve(64);
            const int n_b = static_cast<int>(bodies.size());
            for (int i = 0; i < n_b; ++i) {
                if (!bodies[i].active) continue;
                for (int j = i + 1; j < n_b; ++j) {
                    if (!bodies[j].active) continue;
                    if (bodies[i].motion != BodyMotionType::DYNAMIC && bodies[j].motion != BodyMotionType::DYNAMIC) continue;
                    if (bodies[i].is_shard && bodies[j].is_shard) continue;
                    if ((bodies[i].is_projectile && bodies[j].is_shard) ||
                        (bodies[j].is_projectile && bodies[i].is_shard)) continue;

                    ContactManifold m;
                    if (detail::detectCollision(bodies, i, j, m)) {
                        RigidBody& ba = bodies[m.a];
                        RigidBody& bb = bodies[m.b];
                        if ((ba.is_projectile && bb.is_target) || (bb.is_projectile && ba.is_target)) {
                            const int tidx = ba.is_target ? m.a : m.b;
                            const int pidx = ba.is_projectile ? m.a : m.b;
                            shatterTarget(tidx);
                            bodies[pidx].active = false;
                            bodies[pidx].vel = glm::vec3(0.0f);
                            continue;
                        }
                        manifolds.push_back(m);
                    }
                }
            }

            // 4. Precompute restitution bias once, then run 6 Sequential Impulse iterations
            for (ContactManifold& m : manifolds) {
                const RigidBody& A = bodies[m.a];
                const RigidBody& B = bodies[m.b];
                const float e_max = std::max(A.restitution, B.restitution);
                for (int c = 0; c < m.count; ++c) {
                    ContactPoint& cp = m.points[c];
                    const glm::vec3 rA = cp.point - A.pos;
                    const glm::vec3 rB = cp.point - B.pos;
                    const glm::vec3 v_rel = (A.vel + glm::cross(A.ang_vel, rA)) -
                                            (B.vel + glm::cross(B.ang_vel, rB));
                    const float vn0 = glm::dot(v_rel, m.normal);
                    cp.restitution_bias = (vn0 < -0.55f) ? (e_max * vn0) : 0.0f;
                }
            }

            for (int iter = 0; iter < 6; ++iter) {
                for (ContactManifold& m : manifolds) {
                    RigidBody& A = bodies[m.a];
                    RigidBody& B = bodies[m.b];
                    const float inv_m_sum = A.inv_mass + B.inv_mass;
                    if (inv_m_sum <= 0.0f) continue;

                    const glm::mat3 invIA = A.worldInvInertia();
                    const glm::mat3 invIB = B.worldInvInertia();
                    const float mu = std::sqrt(std::max(0.0f, A.friction * B.friction));

                    for (int c = 0; c < m.count; ++c) {
                        ContactPoint& cp = m.points[c];
                        const glm::vec3 rA = cp.point - A.pos;
                        const glm::vec3 rB = cp.point - B.pos;

                        const glm::vec3 vA = A.vel + glm::cross(A.ang_vel, rA);
                        const glm::vec3 vB = B.vel + glm::cross(B.ang_vel, rB);
                        const glm::vec3 v_rel = vA - vB;

                        const float vn = glm::dot(v_rel, m.normal);

                        const glm::vec3 rnA = glm::cross(invIA * glm::cross(rA, m.normal), rA);
                        const glm::vec3 rnB = glm::cross(invIB * glm::cross(rB, m.normal), rB);
                        const float k_n = inv_m_sum + glm::dot(rnA + rnB, m.normal);
                        if (k_n <= 1e-8f) continue;

                        const float djn = -(vn + cp.restitution_bias) / k_n;
                        const float prev_sum = cp.normal_impulse;
                        cp.normal_impulse = std::max(0.0f, prev_sum + djn);
                        const float apply_jn = cp.normal_impulse - prev_sum;

                        const glm::vec3 imp_n = apply_jn * m.normal;
                        if (A.inv_mass > 0.0f) {
                            A.vel += A.inv_mass * imp_n;
                            A.ang_vel += invIA * glm::cross(rA, imp_n);
                        }
                        if (B.inv_mass > 0.0f) {
                            B.vel -= B.inv_mass * imp_n;
                            B.ang_vel -= invIB * glm::cross(rB, imp_n);
                        }

                        // Tangential Coulomb friction
                        const glm::vec3 v_rel2 = (A.vel + glm::cross(A.ang_vel, rA)) - (B.vel + glm::cross(B.ang_vel, rB));
                        glm::vec3 tang = v_rel2 - glm::dot(v_rel2, m.normal) * m.normal;
                        const float t_len2 = glm::dot(tang, tang);
                        if (t_len2 > 1e-8f) {
                            tang /= std::sqrt(t_len2);
                            const glm::vec3 rtA = glm::cross(invIA * glm::cross(rA, tang), rA);
                            const glm::vec3 rtB = glm::cross(invIB * glm::cross(rB, tang), rB);
                            const float k_t = inv_m_sum + glm::dot(rtA + rtB, tang);
                            if (k_t > 1e-8f) {
                                float jt = -glm::dot(v_rel2, tang) / k_t;
                                const float max_jt = mu * cp.normal_impulse;
                                jt = glm::clamp(jt, -max_jt, max_jt);
                                const glm::vec3 imp_t = jt * tang;
                                if (A.inv_mass > 0.0f) {
                                    A.vel += A.inv_mass * imp_t;
                                    A.ang_vel += invIA * glm::cross(rA, imp_t);
                                }
                                if (B.inv_mass > 0.0f) {
                                    B.vel -= B.inv_mass * imp_t;
                                    B.ang_vel -= invIB * glm::cross(rB, imp_t);
                                }
                            }
                        }
                    }
                }
            }

            // 5. Split Positional Depenetration + micro-sleep damping for clean stacks
            for (const ContactManifold& m : manifolds) {
                RigidBody& A = bodies[m.a];
                RigidBody& B = bodies[m.b];
                const float inv_m_sum = A.inv_mass + B.inv_mass;
                if (inv_m_sum <= 0.0f) continue;

                float max_pen = 0.0f;
                for (int c = 0; c < m.count; ++c) {
                    max_pen = std::max(max_pen, m.points[c].penetration);
                }
                const float corr = std::max(0.0f, max_pen - 0.001f) * 0.65f / inv_m_sum;
                if (A.inv_mass > 0.0f) A.pos += (corr * A.inv_mass) * m.normal;
                if (B.inv_mass > 0.0f) B.pos -= (corr * B.inv_mass) * m.normal;

                // Subtle resting angular stabilization when nearly still on flat surfaces
                if (m.normal.y > 0.85f && m.count >= 2) {
                    if (A.inv_mass > 0.0f && glm::length(A.vel) < 0.06f && glm::length(A.ang_vel) < 0.12f) {
                        A.vel *= 0.85f;
                        A.ang_vel *= 0.75f;
                    }
                    if (B.inv_mass > 0.0f && glm::length(B.vel) < 0.06f && glm::length(B.ang_vel) < 0.12f) {
                        B.vel *= 0.85f;
                        B.ang_vel *= 0.75f;
                    }
                }
            }

            // 6. Player Controller (when Game Mode is active)
            if (game_mode) {
                stepPlayerSubstep(dt_sub, wish_move_xz, jump_pressed, crouch_held, sprint_held);
            }
        }

        if (game_mode) {
            checkWaveProgression();
            cam.eye = player.eyePos();
            if (is_arena && player.health <= 0.0f) {
                resetGame(cam);
            }
        }
    }

    void syncToGPUScene(GPUSceneData& dyn_packed) {
        if (!initialized) return;
        for (RigidBody& b : bodies) {
            const glm::mat4 curr = b.buildWorldMatrix();
            b.curr_world_transform = curr;

            if (b.obj_idx >= 0 && b.obj_idx < static_cast<int32_t>(dyn_packed.objects.size())) {
                GPUObject& go = dyn_packed.objects[b.obj_idx];
                const glm::mat4 inv_curr = glm::inverse(curr);
                go.transform = curr;
                go.inv_transform = inv_curr;
                go.normal_matrix = glm::transpose(glm::mat4(glm::mat3(inv_curr)));
                go.prev_world_from_curr = b.prev_world_transform * inv_curr;
                go.meta.y = 1u;

                if (b.active) {
                    const AABB wb = detail::transformLocalAABB(b.local_aabb_min, b.local_aabb_max, curr);
                    go.aabb_min = glm::vec4(wb.min_pt, 0.0f);
                    go.aabb_max = glm::vec4(wb.max_pt, 0.0f);
                } else {
                    go.aabb_min = glm::vec4(1e30f);
                    go.aabb_max = glm::vec4(-1e30f);
                }
            }

            if (b.mesh_inst_idx >= 0 && b.mesh_inst_idx < static_cast<int32_t>(dyn_packed.mesh_instances.size())) {
                GPUMeshInstanceDesc& inst = dyn_packed.mesh_instances[b.mesh_inst_idx];
                inst.transform = curr * inst.base_local_transform;
                inst.rt_mask = b.active ? inst.base_rt_mask : 0u;
            }

            if (b.light_idx >= 0 && b.light_idx < static_cast<int32_t>(dyn_packed.lights.size())) {
                GPULight& gl = dyn_packed.lights[b.light_idx];
                gl.pos_or_corner = glm::vec4(b.active ? b.pos : glm::vec3(0.0f, -500.0f, 0.0f), gl.pos_or_corner.w);
                float pulse = 1.0f;
                if (b.is_collectible || b.is_hazard) {
                    pulse = 0.85f + 0.25f * std::sin(time_sec * 4.0f + b.anim_phase);
                }
                const glm::vec3 rad = b.active ? (b.base_color * pulse) : glm::vec3(0.0f);
                gl.color_or_radiance = glm::vec4(rad, gl.color_or_radiance.w);
            }

            b.prev_world_transform = curr;
        }

        // Recompute mesh glass union AABB if any mesh glass moved
        glm::vec3 gbmin(1e30f), gbmax(-1e30f);
        bool has_mg = false;
        for (const GPUObject& go : dyn_packed.objects) {
            if (go.meta.x == GPU_SHAPE_MESH && (go.mesh_info.w & GPU_RT_MASK_TRANS_GLASS) != 0u) {
                if (go.aabb_min.x <= go.aabb_max.x) {
                    gbmin = glm::min(gbmin, glm::vec3(go.aabb_min));
                    gbmax = glm::max(gbmax, glm::vec3(go.aabb_max));
                    has_mg = true;
                }
            }
        }
        dyn_packed.has_mesh_glass = has_mg;
        dyn_packed.mesh_glass_bmin = gbmin;
        dyn_packed.mesh_glass_bmax = gbmax;

        GpuSceneUploader::rebuildAliasTable(dyn_packed.lights, dyn_packed.alias_table);
    }

    bool raycastWorld(const Ray& ray, float& out_dist) const {
        if (!initialized) return false;
        float best_t = INF;
        for (const RigidBody& b : bodies) {
            if (!b.active) continue;
            if (b.shape == ColliderShape::SPHERE) {
                const glm::vec3 oc = ray.origin - b.pos;
                const float half_b = glm::dot(oc, ray.direction);
                const float c = glm::dot(oc, oc) - b.radius * b.radius;
                const float disc = half_b * half_b - c;
                if (disc >= 0.0f) {
                    const float sd = std::sqrt(disc);
                    float t = -half_b - sd;
                    if (t <= EPSILON) t = -half_b + sd;
                    if (t > EPSILON && t < best_t) best_t = t;
                }
            } else if (b.shape == ColliderShape::BOX) {
                const glm::mat3 Rt = glm::transpose(glm::mat3_cast(b.rot));
                const glm::vec3 ro = Rt * (ray.origin - b.pos);
                const glm::vec3 rd = Rt * ray.direction;
                const glm::vec3 h = b.half_extents;
                float tmin = EPSILON;
                float tmax = best_t;
                bool ok = true;
                for (int ax = 0; ax < 3; ++ax) {
                    if (std::abs(rd[ax]) < 1e-8f) {
                        if (ro[ax] < -h[ax] || ro[ax] > h[ax]) { ok = false; break; }
                    } else {
                        const float inv_d = 1.0f / rd[ax];
                        float t0 = (-h[ax] - ro[ax]) * inv_d;
                        float t1 = ( h[ax] - ro[ax]) * inv_d;
                        if (t0 > t1) std::swap(t0, t1);
                        tmin = std::max(tmin, t0);
                        tmax = std::min(tmax, t1);
                        if (tmin > tmax) { ok = false; break; }
                    }
                }
                if (ok && tmin > EPSILON && tmin < best_t) {
                    best_t = tmin;
                }
            } else if (b.shape == ColliderShape::PLANE) {
                const float denom = glm::dot(ray.direction, b.plane_normal);
                if (std::abs(denom) > 1e-6f) {
                    const float t = glm::dot(b.pos - ray.origin, b.plane_normal) / denom;
                    if (t > EPSILON && t < best_t) best_t = t;
                }
            }
        }
        if (best_t < INF) {
            out_dist = best_t;
            return true;
        }
        return false;
    }

    GPUHudUniforms buildHudUniforms(int w, int h, bool enabled, const CameraState& cam) const {
        GPUHudUniforms hud{};
        hud.dims_flags = glm::uvec4(
            static_cast<uint32_t>(std::max(1, w)),
            static_cast<uint32_t>(std::max(1, h)),
            enabled ? 1u : 0u,
            0u
        );

        // Determine crosshair mode (0=default, 1=target, 2=grabbable, 3=holding)
        uint32_t xhair = 0u;
        if (player.held_body_idx >= 0) {
            xhair = 3u;
        } else {
            float best_t = 35.0f;
            for (const RigidBody& b : bodies) {
                if (!b.active) continue;
                float t_hit = 0.0f;
                glm::vec3 n_hit(0.0f);
                bool hit = false;
                if (b.is_target) {
                    if (b.shape == ColliderShape::BOX) {
                        hit = detail::sweptSphereVsBox(cam.eye, cam.forward, best_t, 0.08f, b, t_hit, n_hit);
                    } else if (b.shape == ColliderShape::SPHERE) {
                        hit = detail::sweptSphereVsSphere(cam.eye, cam.forward, best_t, b.radius + 0.08f, b.pos, t_hit, n_hit);
                    }
                    if (hit && t_hit < best_t) {
                        best_t = t_hit;
                        xhair = 1u;
                    }
                } else if (b.motion == BodyMotionType::DYNAMIC && !b.is_projectile && !b.is_shard) {
                    const float d = glm::length(b.pos - cam.eye);
                    if (d <= 4.5f && d > 0.35f && glm::dot((b.pos - cam.eye) / d, cam.forward) >= 0.85f && xhair != 1u) {
                        xhair = 2u;
                    }
                }
            }
        }
        hud.dims_flags.w = xhair;

        uint32_t total_wave_items = static_cast<uint32_t>(target_indices.size() + collectible_indices.size());
        uint32_t left_items = 0u;
        for (int idx : target_indices) if (bodies[idx].active) ++left_items;
        for (int idx : collectible_indices) if (bodies[idx].active) ++left_items;
        const float wave_prog = (total_wave_items > 0u)
            ? (1.0f - static_cast<float>(left_items) / static_cast<float>(total_wave_items))
            : 1.0f;

        hud.stats0 = glm::vec4(
            glm::clamp(player.health / std::max(1.0f, player.max_health), 0.0f, 1.0f),
            glm::clamp(wave_prog, 0.0f, 1.0f),
            glm::clamp(player.combo_timer / 4.5f, 0.0f, 1.0f),
            glm::clamp(player.hit_marker_alpha, 0.0f, 1.0f)
        );
        hud.stats1 = glm::vec4(
            glm::clamp(player.damage_flash_alpha, 0.0f, 1.0f),
            glm::clamp(player.pickup_flash_alpha, 0.0f, 1.0f),
            glm::clamp(1.0f - (player.blaster_cooldown / std::max(1e-4f, player.blaster_interval)), 0.0f, 1.0f),
            time_sec
        );
        hud.counters = glm::uvec4(player.score, player.wave, player.combo_mult, left_items);
        return hud;
    }

    static bool runSelfTests() {
        int fails = 0;
        auto check = [&](bool cond, const char* name, const std::string& detail_str) {
            std::cout << "[Physics Self-Test] " << name << ": " << (cond ? "PASS" : "FAIL")
                      << " (" << detail_str << ")\n";
            if (!cond) ++fails;
        };

        // Test 1: Sphere-Plane restitution
        {
            GameWorld w;
            w.addStaticPlane(glm::vec3(0.0f), glm::vec3(0.0f, 1.0f, 0.0f), 0.8f, 0.0f, nullptr);
            int s = w.addDynamicSphere(glm::vec3(0.0f, 2.0f, 0.0f), 0.25f, 1.0f, 0.8f, 0.0f);
            w.bodies[s].linear_damping = 0.0f;
            float max_vy_after_bounce = -10.0f;
            bool bounced = false;
            CameraState cam;
            for (int f = 0; f < 90; ++f) {
                const float prev_vy = w.bodies[s].vel.y;
                w.step(1.0f / 60.0f, false, glm::vec3(0.0f), false, false, false, cam);
                if (prev_vy < -1.0f && w.bodies[s].vel.y > 0.5f) {
                    bounced = true;
                    max_vy_after_bounce = std::max(max_vy_after_bounce, w.bodies[s].vel.y);
                }
            }
            // Expected impact speed from dy=1.75: sqrt(2*16*1.75) = 7.483; e=0.8 -> bounce ~5.98 m/s
            std::ostringstream oss;
            oss << "bounced=" << (bounced ? 1 : 0) << ", max_bounce_vy=" << max_vy_after_bounce;
            check(bounced && max_vy_after_bounce > 4.8f && max_vy_after_bounce < 6.5f,
                  "1. Sphere-Plane restitution", oss.str());
        }

        // Test 2: Elastic Sphere-Sphere momentum conservation
        {
            GameWorld w;
            int a = w.addDynamicSphere(glm::vec3(-0.6f, 10.0f, 0.0f), 0.3f, 2.0f, 1.0f, 0.0f);
            int b = w.addDynamicSphere(glm::vec3( 0.6f, 10.0f, 0.0f), 0.3f, 1.0f, 1.0f, 0.0f);
            w.bodies[a].vel = glm::vec3(4.0f, 0.0f, 0.0f);
            w.bodies[b].vel = glm::vec3(-2.0f, 0.0f, 0.0f);
            w.bodies[a].linear_damping = w.bodies[b].linear_damping = 0.0f;
            const glm::vec3 p0 = w.bodies[a].mass * w.bodies[a].vel + w.bodies[b].mass * w.bodies[b].vel;

            CameraState cam;
            for (int f = 0; f < 30; ++f) {
                // Cancel gravity effect in XZ check by comparing X momentum
                w.step(1.0f / 60.0f, false, glm::vec3(0.0f), false, false, false, cam);
            }
            const glm::vec3 p1 = w.bodies[a].mass * w.bodies[a].vel + w.bodies[b].mass * w.bodies[b].vel;
            const float px_err = std::abs(p1.x - p0.x);
            const bool separated = (w.bodies[b].vel.x > w.bodies[a].vel.x + 3.0f);
            std::ostringstream oss;
            oss << "px_before=" << p0.x << ", px_after=" << p1.x << ", err=" << px_err;
            check(separated && px_err < 1e-3f, "2. Elastic Sphere-Sphere momentum", oss.str());
        }

        // Test 3: High-speed Swept Sphere CCD vs thin wall (no tunneling)
        {
            GameWorld w;
            w.addStaticBox(glm::vec3(0.0f, 1.0f, 0.0f), glm::vec3(2.0f, 2.0f, 0.025f), 0.8f, 0.1f);
            int pr = w.addDynamicSphere(glm::vec3(0.0f, 1.0f, 0.6f), 0.10f, 0.3f, 0.8f, 0.0f);
            w.bodies[pr].is_projectile = true;
            w.bodies[pr].linear_damping = 0.0f;
            w.bodies[pr].vel = glm::vec3(0.0f, 0.0f, -40.0f); // 0.667m per frame (>6x wall thickness & radius)
            CameraState cam;
            bool tunneled = false;
            bool reflected = false;
            for (int f = 0; f < 10; ++f) {
                w.step(1.0f / 60.0f, false, glm::vec3(0.0f), false, false, false, cam);
                if (w.bodies[pr].pos.z < 0.0f) tunneled = true;
                if (w.bodies[pr].vel.z > 5.0f) reflected = true;
            }
            std::ostringstream oss;
            oss << "tunneled=" << (tunneled ? 1 : 0) << ", reflected=" << (reflected ? 1 : 0)
                << ", final_z=" << w.bodies[pr].pos.z << ", vz=" << w.bodies[pr].vel.z;
            check(!tunneled && reflected, "3. Swept Sphere CCD vs thin wall", oss.str());
        }

        // Test 4: 3-Box stacked tower resting stability over 240 steps
        {
            GameWorld w;
            w.addStaticPlane(glm::vec3(0.0f), glm::vec3(0.0f, 1.0f, 0.0f), 0.1f, 0.7f, nullptr);
            int b0 = w.addDynamicBox(glm::vec3(0.0f, 0.30f, 0.0f), glm::vec3(0.30f), 2.0f, 0.1f, 0.75f);
            w.addDynamicBox(glm::vec3(0.0f, 0.90f, 0.0f), glm::vec3(0.30f), 2.0f, 0.1f, 0.75f);
            int b2 = w.addDynamicBox(glm::vec3(0.0f, 1.50f, 0.0f), glm::vec3(0.30f), 2.0f, 0.1f, 0.75f);
            CameraState cam;
            for (int f = 0; f < 240; ++f) {
                w.step(1.0f / 60.0f, false, glm::vec3(0.0f), false, false, false, cam);
            }
            const float drift0 = glm::length(glm::vec2(w.bodies[b0].pos.x, w.bodies[b0].pos.z));
            const float drift2 = glm::length(glm::vec2(w.bodies[b2].pos.x, w.bodies[b2].pos.z));
            const float top_y = w.bodies[b2].pos.y;
            std::ostringstream oss;
            oss << "top_y=" << top_y << " (expected ~1.50), xz_drift=" << std::max(drift0, drift2);
            check(top_y > 1.42f && top_y < 1.58f && drift0 < 0.05f && drift2 < 0.08f,
                  "4. 3-Box tower 240-step stability", oss.str());
        }

        // Test 5: Player gravity + jump + moving-platform ride + wall-slide
        {
            GameWorld w;
            w.is_arena = false;
            w.addStaticPlane(glm::vec3(0.0f), glm::vec3(0.0f, 1.0f, 0.0f), 0.4f, 0.6f, nullptr);
            // Kinematic platform right at (0, 0.30, 0) moving in +X
            int plat = w.addStaticBox(glm::vec3(0.0f, 0.30f, 0.0f), glm::vec3(1.2f, 0.15f, 1.2f), 0.3f, 0.8f);
            w.bodies[plat].motion = BodyMotionType::KINEMATIC;
            w.bodies[plat].platform_mode = 1u;
            w.bodies[plat].anchor_pos = glm::vec3(0.0f, 0.30f, 0.0f);

            w.player.feet_pos = glm::vec3(0.0f, 0.50f, 0.0f);
            CameraState cam;
            for (int f = 0; f < 30; ++f) {
                w.step(1.0f / 60.0f, true, glm::vec3(0.0f), false, false, false, cam);
            }
            const bool landed_on_plat = w.player.grounded && (w.player.ground_body_idx == plat);
            const float rode_x = w.player.feet_pos.x;

            // Test jump
            w.step(1.0f / 60.0f, true, glm::vec3(0.0f), true, false, false, cam);
            const bool jumped = (w.player.vel.y > 4.0f);

            // Test wall-slide (static wall at z = -2.0, player pushes forward-left diagonally)
            GameWorld w2;
            w2.addStaticPlane(glm::vec3(0.0f), glm::vec3(0.0f, 1.0f, 0.0f), 0.4f, 0.6f, nullptr);
            w2.addStaticBox(glm::vec3(0.0f, 1.0f, -2.0f), glm::vec3(3.0f, 1.0f, 0.25f), 0.3f, 0.6f);
            w2.player.feet_pos = glm::vec3(0.0f, 0.0f, -1.2f);
            for (int f = 0; f < 45; ++f) {
                w2.step(1.0f / 60.0f, true, glm::normalize(glm::vec3(1.0f, 0.0f, -1.0f)), false, false, false, cam);
            }
            const bool slid_along_wall = (w2.player.feet_pos.x > 1.0f && w2.player.feet_pos.z >= -1.75f - 0.35f);

            std::ostringstream oss;
            oss << "plat_land=" << landed_on_plat << ", rode_x=" << rode_x
                << ", jumped=" << jumped << ", wall_slide_x=" << w2.player.feet_pos.x;
            check(landed_on_plat && std::abs(rode_x) > 0.2f && jumped && slid_along_wall,
                  "5. Player gravity/jump/platform/wall-slide", oss.str());
        }

        // Test 6: Projectile impact crystal shatter + score/wave increment
        {
            GameWorld w;
            Scene sc = w.buildArenaScene(1280, 720);
            GPUSceneData packed = GpuSceneUploader::packScene(sc);
            w.bindSceneMappings(packed);

            // Collect 3 gems, fire at 3 targets, fire at last target to verify crystal shatter + wave advance
            CameraState cam;
            for (size_t g = 0; g < w.collectible_indices.size(); ++g) {
                w.bodies[w.collectible_indices[g]].active = false;
            }
            for (size_t t = 1; t < w.target_indices.size(); ++t) {
                w.bodies[w.target_indices[t]].active = false;
            }
            const int tgt0 = w.target_indices[0];
            const glm::vec3 tgt_p = w.bodies[tgt0].pos;
            cam.eye = tgt_p + glm::vec3(0.0f, 0.0f, 1.5f);
            cam.forward = glm::vec3(0.0f, 0.0f, -1.0f);
            w.player.feet_pos = cam.eye - glm::vec3(0.0f, 1.45f, 0.0f);

            w.fireBlaster(cam);
            for (int f = 0; f < 30; ++f) {
                w.step(1.0f / 60.0f, true, glm::vec3(0.0f), false, false, false, cam);
            }
            int active_shards = 0;
            for (int sidx : w.shard_pool) {
                if (w.bodies[sidx].active) ++active_shards;
            }
            std::ostringstream oss;
            oss << "score=" << w.player.score << ", wave=" << w.player.wave
                << ", active_shards=" << active_shards << ", hits=" << w.player.target_hits;
            check(w.player.score >= 150u && w.player.wave == 2u && active_shards >= 6 && w.player.target_hits >= 1u,
                  "6. Projectile shatter & wave progression", oss.str());
        }

        // Test 7: Capsule blocked by sphere, target, cornered crate + standing on dynamic crate
        {
            GameWorld w;
            w.addStaticPlane(glm::vec3(0.0f), glm::vec3(0.0f, 1.0f, 0.0f), 0.3f, 0.6f, nullptr);
            int sp = w.addStaticBox(glm::vec3(0.0f), glm::vec3(0.0f), 0.3f, 0.6f); // replace below cleanly
            w.bodies.pop_back();
            (void)sp;
            RigidBody s_static;
            s_static.shape = ColliderShape::SPHERE;
            s_static.motion = BodyMotionType::STATIC;
            s_static.pos = s_static.prev_pos = glm::vec3(0.0f, 0.55f, -2.0f);
            s_static.radius = 0.55f;
            s_static.recomputeInertia();
            w.bodies.push_back(s_static);

            RigidBody t_solid;
            t_solid.shape = ColliderShape::SPHERE;
            t_solid.motion = BodyMotionType::KINEMATIC;
            t_solid.is_target = true;
            t_solid.pos = t_solid.prev_pos = t_solid.anchor_pos = glm::vec3(3.0f, 0.55f, -2.0f);
            t_solid.radius = 0.45f;
            t_solid.recomputeInertia();
            w.bodies.push_back(t_solid);

            // Cornered dynamic crate backed against static wall
            w.addStaticBox(glm::vec3(-4.0f, 1.0f, -2.65f), glm::vec3(1.5f, 1.0f, 0.25f), 0.3f, 0.6f);
            w.addDynamicBox(glm::vec3(-4.0f, 0.30f, -2.10f), glm::vec3(0.30f), 2.0f, 0.2f, 0.7f);
            w.initialized = true;

            CameraState cam;
            w.player.feet_pos = glm::vec3(0.0f, 0.0f, -0.5f);
            for (int f = 0; f < 40; ++f) {
                w.step(1.0f / 60.0f, true, glm::vec3(0.0f, 0.0f, -1.0f), false, false, false, cam);
            }
            const bool blocked_sphere = (w.player.feet_pos.z >= -2.0f + 0.55f + w.player.radius - 0.03f);

            w.player.feet_pos = glm::vec3(3.0f, 0.0f, -0.5f);
            w.player.vel = glm::vec3(0.0f);
            for (int f = 0; f < 40; ++f) {
                w.step(1.0f / 60.0f, true, glm::vec3(0.0f, 0.0f, -1.0f), false, false, false, cam);
            }
            const bool blocked_target = (w.player.feet_pos.z >= -2.0f + 0.45f + w.player.radius - 0.03f);

            w.player.feet_pos = glm::vec3(-4.0f, 0.0f, -0.8f);
            w.player.vel = glm::vec3(0.0f);
            for (int f = 0; f < 45; ++f) {
                w.step(1.0f / 60.0f, true, glm::vec3(0.0f, 0.0f, -1.0f), false, false, false, cam);
            }
            const bool blocked_crate = (w.player.feet_pos.z >= -1.80f + w.player.radius - 0.04f);

            // Stand on top of dynamic crate
            w.player.feet_pos = glm::vec3(-4.0f, 0.85f, -2.10f);
            w.player.vel = glm::vec3(0.0f);
            for (int f = 0; f < 30; ++f) {
                w.step(1.0f / 60.0f, true, glm::vec3(0.0f), false, false, false, cam);
            }
            const bool stood_on_crate = w.player.grounded && (w.player.feet_pos.y >= 0.55f && w.player.feet_pos.y <= 0.65f);

            std::ostringstream oss;
            oss << "sphere=" << blocked_sphere << ", target=" << blocked_target
                << ", crate=" << blocked_crate << ", top_crate=" << stood_on_crate;
            check(blocked_sphere && blocked_target && blocked_crate && stood_on_crate,
                  "7. Capsule blocked by sphere/target/crate & stand on crate", oss.str());
        }

        // Test 8: Arena mesh colliders block capsule, spawn overlap-free, raycast hits pedestal
        {
            GameWorld w;
            Scene sc = w.buildArenaScene(1280, 720);
            GPUSceneData packed = GpuSceneUploader::packScene(sc);
            w.bindSceneMappings(packed);

            const bool spawn_clean_36 = !w.hasCapsuleOverlap(glm::vec3(0.0f, 0.0f, 3.6f), w.player.radius, w.player.totalHeight());
            const bool spawn_clean_init = !w.hasCapsuleOverlap(w.player.feet_pos, w.player.radius, w.player.totalHeight());

            // Try walking straight through altar/pedestal from (0, 0, 2.2) toward (0, 0, 0)
            CameraState cam;
            w.player.feet_pos = glm::vec3(0.0f, 0.0f, 2.2f);
            for (int f = 0; f < 90; ++f) {
                w.step(1.0f / 60.0f, true, glm::vec3(0.0f, 0.0f, -1.0f), false, false, false, cam);
            }
            const float dist_from_center = glm::length(glm::vec2(w.player.feet_pos.x, w.player.feet_pos.z));
            const bool blocked_ped = (dist_from_center > 0.35f);

            // Walk toward jade bunny at (-4.8, 0.46, 0.0)
            w.player.feet_pos = glm::vec3(-3.3f, 0.0f, 0.0f);
            w.player.vel = glm::vec3(0.0f);
            for (int f = 0; f < 60; ++f) {
                w.step(1.0f / 60.0f, true, glm::vec3(-1.0f, 0.0f, 0.0f), false, false, false, cam);
            }
            const bool blocked_bunny = (glm::length(glm::vec2(w.player.feet_pos.x + 4.8f, w.player.feet_pos.z)) > 0.35f);

            // Raycast directly at pedestal
            float hit_d = 0.0f;
            const bool ped_ray = w.raycastWorld(Ray(glm::vec3(0.0f, 1.0f, 3.0f), glm::vec3(0.0f, 0.0f, -1.0f)), hit_d);

            std::ostringstream oss;
            oss << "spawn36=" << spawn_clean_36 << ", spawnInit=" << spawn_clean_init
                << ", ped_r=" << dist_from_center << ", bunny_ok=" << blocked_bunny
                << ", ray_d=" << (ped_ray ? hit_d : -1.0f);
            check(spawn_clean_36 && spawn_clean_init && blocked_ped && blocked_bunny && ped_ray && hit_d > 1.5f && hit_d < 3.1f,
                  "8. Arena mesh colliders & overlap-free spawn", oss.str());
        }

        // Test 9: initFromExistingScene('hero') overlap-free camera & Free-Fly collision
        {
            int rw = 640, rh = 360;
            Scene hero = Scenes::buildSceneByName("hero", rw, rh);
            RenderConfig cfg; cfg.width = rw; cfg.height = rh; cfg.show_progress = false;
            hero.buildAcceleration(cfg);
            GPUSceneData packed = GpuSceneUploader::packScene(hero);
            GameWorld w;
            w.initFromExistingScene(hero, packed);

            glm::vec3 eye0 = hero.camera.getEye();
            glm::vec3 eye_after0 = eye0;
            w.resolveFreeFlyCamera(eye_after0, 0.24f);
            const float start_shift = glm::length(eye_after0 - eye0);

            // Try flying Free-Fly camera into the ground and into a scene sphere
            glm::vec3 eye_floor(0.0f, -0.5f, 2.0f);
            w.resolveFreeFlyCamera(eye_floor, 0.24f);
            const bool blocked_floor = (eye_floor.y >= w.ground_y + 0.239f);

            glm::vec3 sphere_c(0.0f);
            float sphere_r = 0.3f;
            bool found_sph = false;
            for (const RigidBody& b : w.bodies) {
                if (b.shape == ColliderShape::SPHERE) {
                    sphere_c = b.pos;
                    sphere_r = b.radius;
                    found_sph = true;
                    break;
                }
            }
            glm::vec3 eye_sph = sphere_c + glm::vec3(0.01f, 0.0f, 0.0f);
            w.resolveFreeFlyCamera(eye_sph, 0.24f);
            const float sph_dist = glm::length(eye_sph - sphere_c);
            const bool blocked_sph = !found_sph || (sph_dist >= sphere_r + 0.239f);

            std::ostringstream oss;
            oss << "bodies=" << w.bodies.size() << ", start_shift=" << start_shift
                << ", floor_y=" << eye_floor.y << ", sph_dist=" << sph_dist;
            check(start_shift < 1e-4f && blocked_floor && blocked_sph,
                  "9. Existing scene Free-Fly collision & clean start", oss.str());
        }

        std::cout << "[Physics Self-Test] Summary: " << fails << " failure(s)\n";
        return fails == 0;
    }

private:
    void stepPlayerSubstep(float dt_sub,
                           const glm::vec3& wish_move_xz,
                           bool jump_pressed,
                           bool crouch_held,
                           bool sprint_held) {
        player.crouching = crouch_held;
        const float target_eye_h = crouch_held ? player.crouch_eye_height : player.standing_eye_height;
        player.current_eye_height += (target_eye_h - player.current_eye_height) * std::min(1.0f, dt_sub * 14.0f);

        // Moving-platform riding
        if (player.grounded && player.ground_body_idx >= 0 &&
            player.ground_body_idx < static_cast<int32_t>(bodies.size())) {
            const RigidBody& plat = bodies[player.ground_body_idx];
            if (plat.active && plat.motion == BodyMotionType::KINEMATIC) {
                player.feet_pos += (plat.pos - plat.prev_pos);
            }
        }

        // Coyote time & jump
        if (player.grounded) {
            player.coyote_timer = kCoyoteMax;
        } else {
            player.coyote_timer = std::max(0.0f, player.coyote_timer - dt_sub);
        }
        if (jump_pressed && player.coyote_timer > 0.0f) {
            player.vel.y = kJumpVel;
            player.grounded = false;
            player.ground_body_idx = -1;
            player.coyote_timer = 0.0f;
        }

        const float move_speed = sprint_held ? 7.5f : (crouch_held ? 2.6f : 4.4f);
        glm::vec2 wish_xz(wish_move_xz.x, wish_move_xz.z);
        const float wlen = glm::length(wish_xz);
        if (wlen > 1e-5f) wish_xz /= wlen;
        const float target_vx = wish_xz.x * move_speed;
        const float target_vz = wish_xz.y * move_speed;
        const float accel = player.grounded ? 18.0f : 7.0f;
        player.vel.x += (target_vx - player.vel.x) * std::min(1.0f, accel * dt_sub);
        player.vel.z += (target_vz - player.vel.z) * std::min(1.0f, accel * dt_sub);
        player.vel.y += kGravity * dt_sub;

        player.feet_pos += player.vel * dt_sub;

        player.grounded = false;
        player.ground_body_idx = -1;

        const float p_height = player.totalHeight();
        auto clampGround = [&]() {
            if (player.feet_pos.y <= ground_y) {
                player.feet_pos.y = ground_y;
                if (player.vel.y < 0.0f) player.vel.y = 0.0f;
                player.grounded = true;
                player.ground_body_idx = 0;
            }
        };
        clampGround();

        // Collectibles & hazard orb triggers once per substep
        for (size_t i = 0; i < bodies.size(); ++i) {
            RigidBody& b = bodies[i];
            if (!b.active) continue;
            if (b.is_collectible) {
                const glm::vec3 p_mid = player.feet_pos + glm::vec3(0.0f, 0.85f, 0.0f);
                if (glm::length(b.pos - p_mid) < 0.95f) {
                    b.active = false;
                    ++player.combo_streak;
                    player.combo_timer = 4.5f;
                    player.combo_mult = std::clamp(1u + player.combo_streak / 2u, 1u, 8u);
                    player.score += 100u * player.combo_mult;
                    player.pickup_flash_alpha = 0.7f;
                }
            } else if (b.is_hazard) {
                const glm::vec3 p_mid = player.feet_pos + glm::vec3(0.0f, 0.85f, 0.0f);
                const glm::vec3 d = p_mid - b.pos;
                if (glm::length(d) < player.radius + b.radius + 0.10f && player.iframes <= 0.0f) {
                    player.health = std::max(0.0f, player.health - 20.0f);
                    player.iframes = 1.0f;
                    player.damage_flash_alpha = 0.95f;
                    const glm::vec3 kb = (glm::length(d) > 1e-4f) ? glm::normalize(glm::vec3(d.x, 0.0f, d.z)) : glm::vec3(0.0f, 0.0f, 1.0f);
                    player.vel += kb * 6.0f + glm::vec3(0.0f, 3.5f, 0.0f);
                    player.grounded = false;
                }
            }
        }

        // 4-iteration capsule solver against STATIC/KINEMATIC/DYNAMIC BOX + SPHERE + PLANE
        for (int iter = 0; iter < 4; ++iter) {
            for (size_t i = 0; i < bodies.size(); ++i) {
                RigidBody& b = bodies[i];
                if (!b.active) continue;
                if (b.is_collectible || b.is_projectile || b.is_shard || b.is_orb) continue;
                if (b.motion == BodyMotionType::DYNAMIC && static_cast<int>(i) == player.held_body_idx) continue;

                const glm::vec3 cap_a = player.feet_pos + glm::vec3(0.0f, player.radius, 0.0f);
                const glm::vec3 cap_b = player.feet_pos + glm::vec3(0.0f, std::max(player.radius, p_height - player.radius), 0.0f);

                // Upright step-up check (<= 0.32m) on first iteration for STATIC/KINEMATIC boxes
                if (iter == 0 && b.shape == ColliderShape::BOX &&
                    (b.motion == BodyMotionType::STATIC || b.motion == BodyMotionType::KINEMATIC) &&
                    player.vel.y <= 0.5f) {
                    const glm::mat3 R = glm::mat3_cast(b.rot);
                    if (std::abs(R[1][1]) > 0.90f) {
                        const glm::vec3 h = b.half_extents;
                        const float box_top = b.pos.y + h.y;
                        const float step_dh = box_top - player.feet_pos.y;
                        if (step_dh >= -0.06f && step_dh <= 0.32f) {
                            const glm::vec3 rel = glm::transpose(R) * (player.feet_pos + glm::vec3(0.0f, 0.5f * p_height, 0.0f) - b.pos);
                            const float dx_xz = std::max(0.0f, std::abs(rel.x) - h.x);
                            const float dz_xz = std::max(0.0f, std::abs(rel.z) - h.z);
                            if (dx_xz * dx_xz + dz_xz * dz_xz < player.radius * player.radius) {
                                const glm::vec3 cand_feet(player.feet_pos.x, box_top, player.feet_pos.z);
                                if (step_dh <= 0.02f || !hasCapsuleOverlap(cand_feet + glm::vec3(0.0f, 0.02f, 0.0f), player.radius * 0.92f, p_height)) {
                                    player.feet_pos.y = box_top;
                                    if (player.vel.y < 0.0f) player.vel.y = 0.0f;
                                    player.grounded = true;
                                    player.ground_body_idx = static_cast<int32_t>(i);
                                    continue;
                                }
                            }
                        }
                    }
                }

                glm::vec3 n_w(0.0f);
                float pen = 0.0f;
                bool hit = false;
                if (b.shape == ColliderShape::BOX) {
                    hit = detail::capsuleVsBox(cap_a, cap_b, player.radius, b, n_w, pen);
                } else if (b.shape == ColliderShape::SPHERE) {
                    hit = detail::capsuleVsSphere(cap_a, cap_b, player.radius, b, n_w, pen);
                } else if (b.shape == ColliderShape::PLANE) {
                    hit = detail::capsuleVsPlane(cap_a, cap_b, player.radius, b, n_w, pen);
                }
                if (!hit || pen <= 1e-6f) continue;

                if (n_w.y > 0.55f) {
                    // Landing / standing on top
                    player.feet_pos += n_w * pen;
                    if (player.vel.y <= 0.5f) {
                        player.vel.y = std::max(0.0f, player.vel.y);
                        player.grounded = true;
                        player.ground_body_idx = static_cast<int32_t>(i);
                    }
                    const float vn = glm::dot(player.vel, n_w);
                    if (vn < 0.0f) player.vel -= vn * n_w;
                } else if (n_w.y < -0.55f) {
                    // Ceiling / head-bonk + floor-pinch horizontal escape
                    if (player.feet_pos.y + n_w.y * pen < ground_y + 0.01f) {
                        const glm::vec2 h_esc(player.feet_pos.x - b.pos.x, player.feet_pos.z - b.pos.z);
                        const float hlen = glm::length(h_esc);
                        const glm::vec3 dir_xz = (hlen > 1e-5f)
                            ? glm::vec3(h_esc.x / hlen, 0.0f, h_esc.y / hlen)
                            : glm::vec3(1.0f, 0.0f, 0.0f);
                        player.feet_pos += dir_xz * std::max(pen, 0.04f);
                    } else {
                        player.feet_pos += n_w * pen;
                    }
                    if (player.vel.y > 0.0f) player.vel.y = 0.0f;
                } else if (b.motion == BodyMotionType::DYNAMIC) {
                    // Two-way dynamic crate/sphere push: 40%/60% early iterations, 100% player final iteration
                    if (iter == 0) {
                        const glm::vec3 push_dir(-n_w.x, 0.0f, -n_w.z);
                        const float p_len = glm::length(push_dir);
                        if (p_len > 1e-5f) {
                            b.vel += (push_dir / p_len) * (3.2f / std::max(0.6f, b.mass)) * (dt_sub * 10.0f);
                        }
                    }
                    if (iter < 3) {
                        player.feet_pos += n_w * (0.40f * pen);
                        b.pos -= glm::vec3(n_w.x, 0.0f, n_w.z) * (0.60f * pen);
                    } else {
                        player.feet_pos += n_w * pen;
                    }
                    const float vn = glm::dot(player.vel, n_w);
                    if (vn < 0.0f) player.vel -= vn * n_w;
                } else {
                    // Side wall / sphere / plane push-out & slide
                    player.feet_pos += n_w * pen;
                    const float vn = glm::dot(player.vel, n_w);
                    if (vn < 0.0f) player.vel -= vn * n_w;
                }
            }
            clampGround();
        }
    }
};

} // namespace GamePhysics

#endif // GAME_PHYSICS_H
