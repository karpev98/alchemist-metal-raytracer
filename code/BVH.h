#ifndef BVH_H
#define BVH_H

#include "Core.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <type_traits>
#include <vector>

struct alignas(32) BVHNode {
    glm::vec3 bbox_min{INF};
    uint32_t left_or_first = 0; // Interior: left child idx (right is left+1); Leaf: first primitive idx
    glm::vec3 bbox_max{-INF};
    uint32_t count = 0;         // 0 = interior node; >0 = number of primitives in leaf
};
static_assert(sizeof(BVHNode) == 32, "BVHNode must be 32 bytes");

class SAHBVH {
public:
    std::vector<BVHNode> nodes;
    std::vector<uint32_t> prim_indices;

    void build(const std::vector<AABB>& prim_bounds) {
        nodes.clear();
        prim_indices.clear();
        if (prim_bounds.empty()) return;

        const uint32_t n = static_cast<uint32_t>(prim_bounds.size());
        prim_indices.resize(n);
        std::vector<glm::vec3> centroids(n);
        for (uint32_t i = 0; i < n; ++i) {
            prim_indices[i] = i;
            centroids[i] = prim_bounds[i].centroid();
        }

        nodes.reserve(2 * n);
        nodes.emplace_back();
        buildRecursive(0, 0, n, 0, prim_bounds, centroids);
    }

    template <typename LeafClosestFn>
    bool intersectClosest(const Ray& ray, float t_min, float& inout_t_max, LeafClosestFn&& test_prim) const {
        if (nodes.empty()) return false;

        float root_entry = 0.0f;
        if (!nodeIntersect(nodes[0], ray, t_min, inout_t_max, root_entry)) {
            return false;
        }

        uint32_t stack[64];
        float stack_t[64];
        int sp = 0;
        stack[sp] = 0;
        stack_t[sp] = root_entry;
        ++sp;

        bool any_hit = false;
        while (sp > 0) {
            --sp;
            const uint32_t idx = stack[sp];
            const float entry_t = stack_t[sp];
            if (entry_t > inout_t_max) continue;

            const BVHNode& node = nodes[idx];
            if (node.count > 0) {
                for (uint32_t i = 0; i < node.count; ++i) {
                    const uint32_t prim_idx = prim_indices[node.left_or_first + i];
                    if (test_prim(prim_idx, t_min, inout_t_max)) {
                        any_hit = true;
                    }
                }
            } else {
                const uint32_t c0 = node.left_or_first;
                const uint32_t c1 = c0 + 1;
                float t0 = 0.0f;
                float t1 = 0.0f;
                const bool h0 = nodeIntersect(nodes[c0], ray, t_min, inout_t_max, t0);
                const bool h1 = nodeIntersect(nodes[c1], ray, t_min, inout_t_max, t1);

                if (h0 && h1) {
                    // Push farther child first so nearer child is popped and visited first
                    if (t0 <= t1) {
                        if (sp < 64) { stack[sp] = c1; stack_t[sp] = t1; ++sp; }
                        if (sp < 64) { stack[sp] = c0; stack_t[sp] = t0; ++sp; }
                    } else {
                        if (sp < 64) { stack[sp] = c0; stack_t[sp] = t0; ++sp; }
                        if (sp < 64) { stack[sp] = c1; stack_t[sp] = t1; ++sp; }
                    }
                } else if (h0) {
                    if (sp < 64) { stack[sp] = c0; stack_t[sp] = t0; ++sp; }
                } else if (h1) {
                    if (sp < 64) { stack[sp] = c1; stack_t[sp] = t1; ++sp; }
                }
            }
        }
        return any_hit;
    }

    template <typename LeafAnyFn>
    bool intersectAny(const Ray& ray, float t_min, float t_max, LeafAnyFn&& test_prim_any) const {
        if (nodes.empty()) return false;

        float root_entry = 0.0f;
        if (!nodeIntersect(nodes[0], ray, t_min, t_max, root_entry)) {
            return false;
        }

        uint32_t stack[64];
        int sp = 0;
        stack[sp++] = 0;

        while (sp > 0) {
            const uint32_t idx = stack[--sp];
            const BVHNode& node = nodes[idx];
            if (node.count > 0) {
                for (uint32_t i = 0; i < node.count; ++i) {
                    const uint32_t prim_idx = prim_indices[node.left_or_first + i];
                    if constexpr (std::is_invocable_v<LeafAnyFn&, uint32_t, float, float>) {
                        if (test_prim_any(prim_idx, t_min, t_max)) return true;
                    } else {
                        if (test_prim_any(prim_idx)) return true;
                    }
                }
            } else {
                const uint32_t c0 = node.left_or_first;
                const uint32_t c1 = c0 + 1;
                float t0 = 0.0f;
                float t1 = 0.0f;
                const bool h0 = nodeIntersect(nodes[c0], ray, t_min, t_max, t0);
                const bool h1 = nodeIntersect(nodes[c1], ray, t_min, t_max, t1);

                if (h0 && h1) {
                    if (t0 <= t1) {
                        if (sp < 64) stack[sp++] = c1;
                        if (sp < 64) stack[sp++] = c0;
                    } else {
                        if (sp < 64) stack[sp++] = c0;
                        if (sp < 64) stack[sp++] = c1;
                    }
                } else if (h0) {
                    if (sp < 64) stack[sp++] = c0;
                } else if (h1) {
                    if (sp < 64) stack[sp++] = c1;
                }
            }
        }
        return false;
    }

    template <typename LeafCollectFn>
    void collectAll(const Ray& ray, float t_min, float t_max, LeafCollectFn&& collect_prim) const {
        if (nodes.empty()) return;

        float root_entry = 0.0f;
        if (!nodeIntersect(nodes[0], ray, t_min, t_max, root_entry)) {
            return;
        }

        uint32_t stack[64];
        int sp = 0;
        stack[sp++] = 0;

        while (sp > 0) {
            const uint32_t idx = stack[--sp];
            const BVHNode& node = nodes[idx];
            if (node.count > 0) {
                for (uint32_t i = 0; i < node.count; ++i) {
                    const uint32_t prim_idx = prim_indices[node.left_or_first + i];
                    if constexpr (std::is_invocable_v<LeafCollectFn&, uint32_t, float, float>) {
                        collect_prim(prim_idx, t_min, t_max);
                    } else {
                        collect_prim(prim_idx);
                    }
                }
            } else {
                const uint32_t c0 = node.left_or_first;
                const uint32_t c1 = c0 + 1;
                float t0 = 0.0f;
                float t1 = 0.0f;
                if (nodeIntersect(nodes[c0], ray, t_min, t_max, t0) && sp < 64) {
                    stack[sp++] = c0;
                }
                if (nodeIntersect(nodes[c1], ray, t_min, t_max, t1) && sp < 64) {
                    stack[sp++] = c1;
                }
            }
        }
    }

private:
    static inline bool nodeIntersect(const BVHNode& n, const Ray& ray, float t_min, float t_max, float& t_entry) {
        const float tx1 = (n.bbox_min.x - ray.origin.x) * ray.inv_direction.x;
        const float tx2 = (n.bbox_max.x - ray.origin.x) * ray.inv_direction.x;
        float tmin = std::max(t_min, std::min(tx1, tx2));
        float tmax = std::min(t_max, std::max(tx1, tx2));

        const float ty1 = (n.bbox_min.y - ray.origin.y) * ray.inv_direction.y;
        const float ty2 = (n.bbox_max.y - ray.origin.y) * ray.inv_direction.y;
        tmin = std::max(tmin, std::min(ty1, ty2));
        tmax = std::min(tmax, std::max(ty1, ty2));

        const float tz1 = (n.bbox_min.z - ray.origin.z) * ray.inv_direction.z;
        const float tz2 = (n.bbox_max.z - ray.origin.z) * ray.inv_direction.z;
        tmin = std::max(tmin, std::min(tz1, tz2));
        tmax = std::min(tmax, std::max(tz1, tz2));

        t_entry = tmin;
        return tmin <= tmax;
    }

    void buildRecursive(uint32_t node_idx,
                        uint32_t first,
                        uint32_t count,
                        int depth,
                        const std::vector<AABB>& prim_bounds,
                        const std::vector<glm::vec3>& centroids) {
        AABB node_box;
        AABB centroid_box;
        for (uint32_t i = first; i < first + count; ++i) {
            const uint32_t p = prim_indices[i];
            node_box.expand(prim_bounds[p]);
            centroid_box.expand(centroids[p]);
        }

        nodes[node_idx].bbox_min = node_box.min_pt;
        nodes[node_idx].bbox_max = node_box.max_pt;

        if (count <= 1 || depth >= 60) {
            nodes[node_idx].left_or_first = first;
            nodes[node_idx].count = count;
            return;
        }

        constexpr int NUM_BINS = 16;
        constexpr float C_TRAV = 1.0f;
        constexpr float C_ISECT = 1.0f;

        const float parent_sa = node_box.surfaceArea();
        float best_cost = INF;
        int best_axis = -1;
        int best_bin = -1;
        float best_cmin = 0.0f;
        float best_scale = 0.0f;

        if (parent_sa > 1e-12f) {
            for (int axis = 0; axis < 3; ++axis) {
                const float cmin = centroid_box.min_pt[axis];
                const float cmax = centroid_box.max_pt[axis];
                const float extent = cmax - cmin;
                if (extent < 1e-6f) continue;

                AABB bin_box[NUM_BINS];
                uint32_t bin_count[NUM_BINS] = {};
                const float scale = static_cast<float>(NUM_BINS) / extent;

                for (uint32_t i = first; i < first + count; ++i) {
                    const uint32_t p = prim_indices[i];
                    int b = static_cast<int>((centroids[p][axis] - cmin) * scale);
                    if (b < 0) b = 0;
                    if (b >= NUM_BINS) b = NUM_BINS - 1;
                    ++bin_count[b];
                    bin_box[b].expand(prim_bounds[p]);
                }

                float left_area[NUM_BINS - 1];
                uint32_t left_cnt[NUM_BINS - 1];
                AABB cur_left;
                uint32_t cur_left_cnt = 0;
                for (int k = 0; k < NUM_BINS - 1; ++k) {
                    if (bin_count[k] > 0) cur_left.expand(bin_box[k]);
                    cur_left_cnt += bin_count[k];
                    left_cnt[k] = cur_left_cnt;
                    left_area[k] = (cur_left_cnt > 0) ? cur_left.surfaceArea() : 0.0f;
                }

                AABB cur_right;
                uint32_t cur_right_cnt = 0;
                for (int k = NUM_BINS - 2; k >= 0; --k) {
                    if (bin_count[k + 1] > 0) cur_right.expand(bin_box[k + 1]);
                    cur_right_cnt += bin_count[k + 1];
                    if (left_cnt[k] == 0 || cur_right_cnt == 0) continue;

                    const float right_area = cur_right.surfaceArea();
                    const float cost = C_TRAV + C_ISECT *
                        (static_cast<float>(left_cnt[k]) * left_area[k] +
                         static_cast<float>(cur_right_cnt) * right_area) / parent_sa;
                    if (cost < best_cost) {
                        best_cost = cost;
                        best_axis = axis;
                        best_bin = k;
                        best_cmin = cmin;
                        best_scale = scale;
                    }
                }
            }
        }

        const float leaf_cost = C_ISECT * static_cast<float>(count);
        if (count <= 4 && (best_axis == -1 || best_cost >= leaf_cost)) {
            nodes[node_idx].left_or_first = first;
            nodes[node_idx].count = count;
            return;
        }

        uint32_t mid = first + count / 2;
        if (best_axis != -1 && (best_cost < leaf_cost || count > 4)) {
            auto it_begin = prim_indices.begin() + first;
            auto it_end = it_begin + count;
            auto it_mid = std::partition(it_begin, it_end, [&](uint32_t p) {
                int b = static_cast<int>((centroids[p][best_axis] - best_cmin) * best_scale);
                if (b < 0) b = 0;
                if (b >= NUM_BINS) b = NUM_BINS - 1;
                return b <= best_bin;
            });
            mid = static_cast<uint32_t>(it_mid - prim_indices.begin());
            if (mid == first || mid == first + count) {
                mid = first + count / 2;
                std::nth_element(it_begin, it_begin + (count / 2), it_end,
                    [&](uint32_t a, uint32_t b) {
                        return centroids[a][best_axis] < centroids[b][best_axis];
                    });
            }
        } else {
            // Fallback median split when centroid bounds are tiny and count > 4
            const glm::vec3 ext = node_box.max_pt - node_box.min_pt;
            int axis = 0;
            if (ext.y > ext.x && ext.y >= ext.z) axis = 1;
            else if (ext.z > ext.x && ext.z > ext.y) axis = 2;

            auto it_begin = prim_indices.begin() + first;
            auto it_end = it_begin + count;
            mid = first + count / 2;
            std::nth_element(it_begin, it_begin + (count / 2), it_end,
                [&](uint32_t a, uint32_t b) {
                    return centroids[a][axis] < centroids[b][axis];
                });
        }

        const uint32_t left_idx = static_cast<uint32_t>(nodes.size());
        nodes.emplace_back();
        nodes.emplace_back();
        nodes[node_idx].left_or_first = left_idx;
        nodes[node_idx].count = 0;

        buildRecursive(left_idx, first, mid - first, depth + 1, prim_bounds, centroids);
        buildRecursive(left_idx + 1, mid, first + count - mid, depth + 1, prim_bounds, centroids);
    }
};

#endif // BVH_H
