#ifndef MESH_H
#define MESH_H

#include "Shapes.h"
#include "BVH.h"
#include "PerlinNoise.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <memory>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

struct MeshVertex {
    glm::vec3 pos{0.0f};
    glm::vec3 normal{0.0f, 1.0f, 0.0f};
    glm::vec2 uv{0.0f};
    glm::vec3 tangent{1.0f, 0.0f, 0.0f};
    glm::vec3 bitangent{0.0f, 1.0f, 0.0f};
    float handedness = 1.0f;
};

struct MeshTriangle {
    uint32_t i0 = 0;
    uint32_t i1 = 0;
    uint32_t i2 = 0;
    int mat_idx = -1;
    glm::vec3 geo_normal{0.0f, 1.0f, 0.0f};
};

struct TriAccel {
    glm::vec3 p0{0.0f};
    glm::vec3 e1{0.0f};
    glm::vec3 e2{0.0f};
};
static_assert(sizeof(TriAccel) == 36, "TriAccel must be 36 bytes");

class MeshData {
public:
    std::vector<MeshVertex> vertices;
    std::vector<MeshTriangle> triangles;
    std::vector<TriAccel> tri_accels;
    std::vector<Material> sub_materials;
    SAHBVH blas;
    AABB local_bounds;

    bool intersectTriangleLocal(uint32_t tri_idx,
                                const Ray& local_ray,
                                float t_min,
                                float t_max,
                                float& out_t,
                                float& out_u,
                                float& out_v) const {
        const TriAccel& tri = tri_accels[tri_idx];
        const glm::vec3 pvec = glm::cross(local_ray.direction, tri.e2);
        const float det = glm::dot(tri.e1, pvec);
        if (std::abs(det) < 1e-10f) return false;

        const float inv_det = 1.0f / det;
        const glm::vec3 tvec = local_ray.origin - tri.p0;
        const float u = glm::dot(tvec, pvec) * inv_det;
        if (u < 0.0f || u > 1.0f) return false;

        const glm::vec3 qvec = glm::cross(tvec, tri.e1);
        const float v = glm::dot(local_ray.direction, qvec) * inv_det;
        if (v < 0.0f || (u + v) > 1.0f) return false;

        const float t = glm::dot(tri.e2, qvec) * inv_det;
        if (t < t_min || t > t_max) return false;

        out_t = t;
        out_u = u;
        out_v = v;
        return true;
    }

    Hit intersectBruteForce(const Ray& local_ray,
                            float t_min,
                            float t_max,
                            const Material* fallback_mat) const {
        Hit hit;
        float best_t = t_max;
        int best_tri = -1;
        float best_u = 0.0f;
        float best_v = 0.0f;

        for (uint32_t i = 0; i < static_cast<uint32_t>(triangles.size()); ++i) {
            float t = 0.0f, u = 0.0f, v = 0.0f;
            if (intersectTriangleLocal(i, local_ray, t_min, best_t, t, u, v)) {
                best_t = t;
                best_tri = static_cast<int>(i);
                best_u = u;
                best_v = v;
            }
        }

        if (best_tri < 0) return hit;

        const MeshTriangle& tri = triangles[best_tri];
        const MeshVertex& v0 = vertices[tri.i0];
        const MeshVertex& v1 = vertices[tri.i1];
        const MeshVertex& v2 = vertices[tri.i2];
        const float w0 = 1.0f - best_u - best_v;

        const glm::vec3 N = safeNormalize(w0 * v0.normal + best_u * v1.normal + best_v * v2.normal, tri.geo_normal);
        const glm::vec2 uv = w0 * v0.uv + best_u * v1.uv + best_v * v2.uv;
        glm::vec3 T = w0 * v0.tangent + best_u * v1.tangent + best_v * v2.tangent;
        T = T - N * glm::dot(N, T);
        if (glm::dot(T, T) < 1e-10f) {
            ONB onb(N);
            T = onb.u;
        } else {
            T = glm::normalize(T);
        }
        const glm::vec3 B_interp = w0 * v0.bitangent + best_u * v1.bitangent + best_v * v2.bitangent;
        const float handedness = (glm::dot(glm::cross(N, T), B_interp) < 0.0f) ? -1.0f : 1.0f;
        const glm::vec3 B = handedness * glm::cross(N, T);

        glm::vec3 shade_n = N;
        if (fallback_mat) {
            shade_n = Object::applyNormalMap(*fallback_mat, uv, T, B, N);
        }

        hit.hit = true;
        hit.distance = best_t;
        hit.intersection = local_ray.at(best_t);
        hit.local_point = hit.intersection;
        hit.uv = uv;
        hit.tangent = T;
        hit.bitangent = B;
        hit.handedness = handedness;
        hit.material = fallback_mat;
        hit.setNormals(local_ray, tri.geo_normal, shade_n);
        return hit;
    }

    static std::shared_ptr<MeshData> loadOBJ(const std::string& obj_path,
                                            bool normalize_to_unit_box = false) {
        auto mesh = std::make_shared<MeshData>();
        std::ifstream file(obj_path);
        if (!file.is_open()) {
            return mesh;
        }

        const std::string base_dir = directoryOf(obj_path);
        std::vector<glm::vec3> positions;
        std::vector<glm::vec2> texcoords;
        std::vector<glm::vec3> normals;
        std::unordered_map<std::string, int> mtl_map;

        struct RawCorner {
            int p = -1;
            int uv = -1;
            int n = -1;
        };
        struct RawTri {
            RawCorner c[3];
            int mat_idx = -1;
        };
        std::vector<RawTri> raw_tris;
        int current_mat = -1;

        std::string line;
        while (std::getline(file, line)) {
            if (!line.empty() && line.back() == '\r') line.pop_back();
            std::string trimmed = trimCopy(line);
            if (trimmed.empty() || trimmed[0] == '#') continue;

            std::istringstream iss(trimmed);
            std::string tag;
            iss >> tag;

            if (tag == "v") {
                glm::vec3 p(0.0f);
                if (iss >> p.x >> p.y >> p.z) {
                    positions.push_back(p);
                }
            } else if (tag == "vt") {
                glm::vec2 uv(0.0f);
                if (iss >> uv.x >> uv.y) {
                    texcoords.push_back(uv);
                }
            } else if (tag == "vn") {
                glm::vec3 n(0.0f, 1.0f, 0.0f);
                if (iss >> n.x >> n.y >> n.z) {
                    normals.push_back(safeNormalize(n, glm::vec3(0.0f, 1.0f, 0.0f)));
                }
            } else if (tag == "mtllib") {
                std::string rest;
                std::getline(iss, rest);
                rest = trimCopy(rest);
                if (!rest.empty()) {
                    parseMTL(resolvePath(base_dir, rest), base_dir, mesh->sub_materials, mtl_map);
                }
            } else if (tag == "usemtl") {
                std::string name;
                std::getline(iss, name);
                name = trimCopy(name);
                auto it = mtl_map.find(name);
                current_mat = (it != mtl_map.end()) ? it->second : -1;
            } else if (tag == "f") {
                std::vector<RawCorner> poly;
                std::string tok;
                while (iss >> tok) {
                    RawCorner rc;
                    if (parseFaceToken(tok,
                                       static_cast<int>(positions.size()),
                                       static_cast<int>(texcoords.size()),
                                       static_cast<int>(normals.size()),
                                       rc.p, rc.uv, rc.n)) {
                        poly.push_back(rc);
                    }
                }
                if (poly.size() >= 3) {
                    for (size_t k = 1; k + 1 < poly.size(); ++k) {
                        RawTri rt;
                        rt.c[0] = poly[0];
                        rt.c[1] = poly[k];
                        rt.c[2] = poly[k + 1];
                        rt.mat_idx = current_mat;
                        raw_tris.push_back(rt);
                    }
                }
            }
        }

        if (raw_tris.empty() || positions.empty()) {
            return mesh;
        }

        // Normalize to unit box if requested: center X/Z at 0, bottom min_y at 0, max extent = 1
        if (normalize_to_unit_box) {
            AABB bounds;
            for (const auto& rt : raw_tris) {
                for (int k = 0; k < 3; ++k) {
                    bounds.expand(positions[rt.c[k].p]);
                }
            }
            if (bounds.valid()) {
                const glm::vec3 ext = bounds.max_pt - bounds.min_pt;
                const float max_ext = std::max(ext.x, std::max(ext.y, ext.z));
                const float scale = (max_ext > 1e-8f) ? (1.0f / max_ext) : 1.0f;
                const glm::vec3 shift(
                    0.5f * (bounds.min_pt.x + bounds.max_pt.x),
                    bounds.min_pt.y,
                    0.5f * (bounds.min_pt.z + bounds.max_pt.z)
                );
                for (auto& p : positions) {
                    p = (p - shift) * scale;
                }
            }
        }

        // Compute smooth area-weighted vertex normals across shared positions for missing vn
        std::vector<glm::vec3> smooth_normals(positions.size(), glm::vec3(0.0f));
        for (const auto& rt : raw_tris) {
            const glm::vec3& p0 = positions[rt.c[0].p];
            const glm::vec3& p1 = positions[rt.c[1].p];
            const glm::vec3& p2 = positions[rt.c[2].p];
            const glm::vec3 area_n = glm::cross(p1 - p0, p2 - p0);
            for (int k = 0; k < 3; ++k) {
                smooth_normals[rt.c[k].p] += area_n;
            }
        }
        for (auto& sn : smooth_normals) {
            sn = safeNormalize(sn, glm::vec3(0.0f, 1.0f, 0.0f));
        }

        // Step 1 & Step 2 of exact normal mapping TBN spec:
        // Compute per-triangle T_tri, B_tri and deduplicate onto unique (pos, normal, uv, handedness_sign)
        struct VertexKey {
            int p;
            int n;
            int uv;
            int8_t hand;
            bool operator==(const VertexKey& o) const {
                return p == o.p && n == o.n && uv == o.uv && hand == o.hand;
            }
        };
        struct VertexKeyHash {
            size_t operator()(const VertexKey& k) const {
                size_t h = static_cast<size_t>(k.p) * 73856093u;
                h ^= static_cast<size_t>(k.n + 1) * 19349663u;
                h ^= static_cast<size_t>(k.uv + 1) * 83492791u;
                h ^= static_cast<size_t>(k.hand + 2) * 2971215073u;
                return h;
            }
        };

        std::unordered_map<VertexKey, uint32_t, VertexKeyHash> vert_map;
        vert_map.reserve(raw_tris.size() * 2);
        std::vector<glm::vec3> accum_T;
        std::vector<glm::vec3> accum_B;

        mesh->triangles.reserve(raw_tris.size());

        for (const auto& rt : raw_tris) {
            const glm::vec3& p0 = positions[rt.c[0].p];
            const glm::vec3& p1 = positions[rt.c[1].p];
            const glm::vec3& p2 = positions[rt.c[2].p];
            const glm::vec3 dp1 = p1 - p0;
            const glm::vec3 dp2 = p2 - p0;
            const glm::vec3 geo_n = safeNormalize(glm::cross(dp1, dp2), glm::vec3(0.0f, 1.0f, 0.0f));

            const bool has_uv = (rt.c[0].uv >= 0 && rt.c[1].uv >= 0 && rt.c[2].uv >= 0);
            glm::vec3 T_tri(1.0f, 0.0f, 0.0f);
            glm::vec3 B_tri(0.0f, 1.0f, 0.0f);
            int8_t hand_sign = 1;

            if (has_uv) {
                const glm::vec2& uv0 = texcoords[rt.c[0].uv];
                const glm::vec2& uv1 = texcoords[rt.c[1].uv];
                const glm::vec2& uv2 = texcoords[rt.c[2].uv];
                const float du1 = uv1.x - uv0.x;
                const float dv1 = uv1.y - uv0.y;
                const float du2 = uv2.x - uv0.x;
                const float dv2 = uv2.y - uv0.y;
                const float det = du1 * dv2 - du2 * dv1;
                if (std::abs(det) > 1e-10f) {
                    const float inv_det = 1.0f / det;
                    T_tri = (dp1 * dv2 - dp2 * dv1) * inv_det;
                    B_tri = (dp2 * du1 - dp1 * du2) * inv_det;
                    hand_sign = (glm::dot(glm::cross(geo_n, T_tri), B_tri) < 0.0f) ? -1 : 1;
                } else {
                    ONB onb(geo_n);
                    T_tri = onb.u;
                    B_tri = glm::cross(geo_n, T_tri);
                    hand_sign = 1;
                }
            } else {
                ONB onb(geo_n);
                T_tri = onb.u;
                B_tri = glm::cross(geo_n, T_tri);
                hand_sign = 1;
            }

            uint32_t tri_idx[3];
            for (int k = 0; k < 3; ++k) {
                const RawCorner& rc = rt.c[k];
                const VertexKey key{rc.p, rc.n, rc.uv, hand_sign};
                auto it = vert_map.find(key);
                if (it == vert_map.end()) {
                    const uint32_t vid = static_cast<uint32_t>(mesh->vertices.size());
                    vert_map.emplace(key, vid);

                    MeshVertex mv;
                    mv.pos = positions[rc.p];
                    mv.normal = (rc.n >= 0) ? normals[rc.n] : smooth_normals[rc.p];
                    mv.uv = (rc.uv >= 0) ? texcoords[rc.uv] : glm::vec2(0.0f);
                    mesh->vertices.push_back(mv);
                    accum_T.emplace_back(0.0f);
                    accum_B.emplace_back(0.0f);
                    tri_idx[k] = vid;
                } else {
                    tri_idx[k] = it->second;
                }
                accum_T[tri_idx[k]] += T_tri;
                accum_B[tri_idx[k]] += B_tri;
            }

            MeshTriangle mt;
            mt.i0 = tri_idx[0];
            mt.i1 = tri_idx[1];
            mt.i2 = tri_idx[2];
            mt.mat_idx = rt.mat_idx;
            mt.geo_normal = geo_n;
            mesh->triangles.push_back(mt);
        }

        orthonormalizeVertexTBN(mesh->vertices, accum_T, accum_B);
        mesh->finalize();
        return mesh;
    }

    static std::shared_ptr<MeshData> createPerlinTerrain(int grid_x,
                                                        int grid_z,
                                                        float size_x,
                                                        float size_z,
                                                        float height_scale,
                                                        uint32_t seed = 42,
                                                        float freq = 0.6f) {
        auto mesh = std::make_shared<MeshData>();
        if (grid_x < 1 || grid_z < 1) return mesh;

        const PerlinNoise pn(seed);
        const int vx = grid_x + 1;
        const int vz = grid_z + 1;
        mesh->vertices.resize(static_cast<size_t>(vx) * static_cast<size_t>(vz));

        for (int iz = 0; iz < vz; ++iz) {
            const float v = static_cast<float>(iz) / static_cast<float>(grid_z);
            const float z = (v - 0.5f) * size_z;
            for (int ix = 0; ix < vx; ++ix) {
                const float u = static_cast<float>(ix) / static_cast<float>(grid_x);
                const float x = (u - 0.5f) * size_x;
                const float fbm_val = pn.fbm(glm::vec3(x * freq, 0.0f, z * freq), 5, 2.0f, 0.5f);
                const float turb_val = pn.turbulence(glm::vec3(x * freq * 1.3f, 1.7f, z * freq * 1.3f), 4, 2.0f, 0.5f);
                const float y = height_scale * (0.65f * fbm_val + 0.35f * turb_val);

                MeshVertex& mv = mesh->vertices[static_cast<size_t>(iz) * vx + ix];
                mv.pos = glm::vec3(x, y, z);
                mv.uv = glm::vec2(u, 1.0f - v);
                mv.normal = glm::vec3(0.0f);
            }
        }

        mesh->triangles.reserve(static_cast<size_t>(grid_x) * static_cast<size_t>(grid_z) * 2);
        std::vector<glm::vec3> accum_T(mesh->vertices.size(), glm::vec3(0.0f));
        std::vector<glm::vec3> accum_B(mesh->vertices.size(), glm::vec3(0.0f));

        auto addTri = [&](uint32_t i0, uint32_t i1, uint32_t i2) {
            const glm::vec3& p0 = mesh->vertices[i0].pos;
            const glm::vec3& p1 = mesh->vertices[i1].pos;
            const glm::vec3& p2 = mesh->vertices[i2].pos;
            const glm::vec3 dp1 = p1 - p0;
            const glm::vec3 dp2 = p2 - p0;
            const glm::vec3 area_n = glm::cross(dp1, dp2);
            const glm::vec3 geo_n = safeNormalize(area_n, glm::vec3(0.0f, 1.0f, 0.0f));

            mesh->vertices[i0].normal += area_n;
            mesh->vertices[i1].normal += area_n;
            mesh->vertices[i2].normal += area_n;

            const glm::vec2& uv0 = mesh->vertices[i0].uv;
            const glm::vec2& uv1 = mesh->vertices[i1].uv;
            const glm::vec2& uv2 = mesh->vertices[i2].uv;
            const float du1 = uv1.x - uv0.x;
            const float dv1 = uv1.y - uv0.y;
            const float du2 = uv2.x - uv0.x;
            const float dv2 = uv2.y - uv0.y;
            const float det = du1 * dv2 - du2 * dv1;
            glm::vec3 T_tri(1.0f, 0.0f, 0.0f);
            glm::vec3 B_tri(0.0f, 0.0f, -1.0f);
            if (std::abs(det) > 1e-10f) {
                const float inv_det = 1.0f / det;
                T_tri = (dp1 * dv2 - dp2 * dv1) * inv_det;
                B_tri = (dp2 * du1 - dp1 * du2) * inv_det;
            }
            accum_T[i0] += T_tri; accum_T[i1] += T_tri; accum_T[i2] += T_tri;
            accum_B[i0] += B_tri; accum_B[i1] += B_tri; accum_B[i2] += B_tri;

            MeshTriangle mt;
            mt.i0 = i0;
            mt.i1 = i1;
            mt.i2 = i2;
            mt.geo_normal = geo_n;
            mesh->triangles.push_back(mt);
        };

        for (int iz = 0; iz < grid_z; ++iz) {
            for (int ix = 0; ix < grid_x; ++ix) {
                const uint32_t v00 = static_cast<uint32_t>(iz * vx + ix);
                const uint32_t v10 = v00 + 1;
                const uint32_t v01 = v00 + static_cast<uint32_t>(vx);
                const uint32_t v11 = v01 + 1;
                addTri(v00, v01, v10);
                addTri(v10, v01, v11);
            }
        }

        for (auto& mv : mesh->vertices) {
            mv.normal = safeNormalize(mv.normal, glm::vec3(0.0f, 1.0f, 0.0f));
        }

        orthonormalizeVertexTBN(mesh->vertices, accum_T, accum_B);
        mesh->finalize();
        return mesh;
    }

    void finalize() {
        local_bounds = AABB{};
        for (const auto& v : vertices) {
            local_bounds.expand(v.pos);
        }
        std::vector<AABB> tri_bounds;
        tri_bounds.reserve(triangles.size());
        for (const auto& tri : triangles) {
            AABB b;
            b.expand(vertices[tri.i0].pos);
            b.expand(vertices[tri.i1].pos);
            b.expand(vertices[tri.i2].pos);
            b.min_pt -= glm::vec3(1e-5f);
            b.max_pt += glm::vec3(1e-5f);
            tri_bounds.push_back(b);
        }
        blas.build(tri_bounds);

        // Reorder triangles and precompute 36-byte TriAccel structs in contiguous BVH leaf order
        const size_t n_tris = triangles.size();
        std::vector<MeshTriangle> reordered(n_tris);
        tri_accels.resize(n_tris);
        for (size_t k = 0; k < n_tris; ++k) {
            const uint32_t orig_idx = blas.prim_indices[k];
            const MeshTriangle& mt = triangles[orig_idx];
            reordered[k] = mt;
            blas.prim_indices[k] = static_cast<uint32_t>(k);
            const glm::vec3& p0 = vertices[mt.i0].pos;
            const glm::vec3& p1 = vertices[mt.i1].pos;
            const glm::vec3& p2 = vertices[mt.i2].pos;
            tri_accels[k] = TriAccel{p0, p1 - p0, p2 - p0};
        }
        triangles.swap(reordered);
    }

private:
    static glm::vec3 safeNormalize(const glm::vec3& v, const glm::vec3& fallback) {
        const float l2 = glm::dot(v, v);
        return (l2 > 1e-12f) ? (v / std::sqrt(l2)) : fallback;
    }

    static std::string trimCopy(const std::string& s) {
        size_t b = 0;
        while (b < s.size() && std::isspace(static_cast<unsigned char>(s[b]))) ++b;
        size_t e = s.size();
        while (e > b && std::isspace(static_cast<unsigned char>(s[e - 1]))) --e;
        return s.substr(b, e - b);
    }

    static std::string directoryOf(const std::string& path) {
        const size_t pos = path.find_last_of("/\\");
        return (pos == std::string::npos) ? std::string() : path.substr(0, pos + 1);
    }

    static std::string resolvePath(const std::string& base_dir, const std::string& rel) {
        if (rel.empty()) return rel;
        if (rel[0] == '/' || (rel.size() > 1 && rel[1] == ':')) return rel;
        return base_dir + rel;
    }

    static bool parseObjIndex(const std::string& s, int count, int& out_idx) {
        if (s.empty()) {
            out_idx = -1;
            return true;
        }
        try {
            const int v = std::stoi(s);
            if (v > 0) out_idx = v - 1;
            else if (v < 0) out_idx = count + v;
            else return false;
            return (out_idx >= 0 && out_idx < count);
        } catch (...) {
            return false;
        }
    }

    static bool parseFaceToken(const std::string& tok,
                               int num_pos,
                               int num_uv,
                               int num_norm,
                               int& out_p,
                               int& out_uv,
                               int& out_n) {
        out_p = -1;
        out_uv = -1;
        out_n = -1;
        const size_t s1 = tok.find('/');
        if (s1 == std::string::npos) {
            return parseObjIndex(tok, num_pos, out_p) && out_p >= 0;
        }
        if (!parseObjIndex(tok.substr(0, s1), num_pos, out_p) || out_p < 0) return false;
        const size_t s2 = tok.find('/', s1 + 1);
        if (s2 == std::string::npos) {
            return parseObjIndex(tok.substr(s1 + 1), num_uv, out_uv);
        }
        if (!parseObjIndex(tok.substr(s1 + 1, s2 - s1 - 1), num_uv, out_uv)) return false;
        return parseObjIndex(tok.substr(s2 + 1), num_norm, out_n);
    }

    static std::string parseTexturePath(std::istringstream& iss, float& out_bump_strength) {
        std::string tok;
        std::string last;
        while (iss >> tok) {
            if (tok == "-bm") {
                float bm = 1.0f;
                if (iss >> bm) out_bump_strength = bm;
                continue;
            }
            if (!tok.empty() && tok[0] == '-') {
                // Skip common MTL texture flags that take 1 numeric arg (-s/-o/-t take up to 3, handle basic single flags)
                std::string dummy;
                if (tok == "-s" || tok == "-o" || tok == "-t") {
                    iss >> dummy >> dummy >> dummy;
                } else if (tok == "-clamp" || tok == "-imfchan" || tok == "-texres") {
                    iss >> dummy;
                }
                continue;
            }
            last = tok;
            std::string rest;
            std::getline(iss, rest);
            rest = trimCopy(rest);
            if (!rest.empty()) last += " " + rest;
            break;
        }
        return last;
    }

    static void parseMTL(const std::string& mtl_path,
                         const std::string& base_dir,
                         std::vector<Material>& out_mats,
                         std::unordered_map<std::string, int>& out_map) {
        std::ifstream file(mtl_path);
        if (!file.is_open()) return;

        int cur_idx = -1;
        std::string line;
        while (std::getline(file, line)) {
            if (!line.empty() && line.back() == '\r') line.pop_back();
            std::string trimmed = trimCopy(line);
            if (trimmed.empty() || trimmed[0] == '#') continue;

            std::istringstream iss(trimmed);
            std::string tag;
            iss >> tag;

            if (tag == "newmtl") {
                std::string name;
                std::getline(iss, name);
                name = trimCopy(name);
                cur_idx = static_cast<int>(out_mats.size());
                out_mats.emplace_back();
                out_map[name] = cur_idx;
                continue;
            }
            if (cur_idx < 0) continue;

            Material& m = out_mats[cur_idx];
            if (tag == "Kd") {
                iss >> m.diffuse.r >> m.diffuse.g >> m.diffuse.b;
            } else if (tag == "Ks") {
                iss >> m.specular.r >> m.specular.g >> m.specular.b;
            } else if (tag == "Ka") {
                iss >> m.ambient.r >> m.ambient.g >> m.ambient.b;
            } else if (tag == "Ke") {
                iss >> m.emission.r >> m.emission.g >> m.emission.b;
            } else if (tag == "Ns") {
                iss >> m.shininess;
            } else if (tag == "Ni") {
                iss >> m.ior;
            } else if (tag == "d") {
                float d = 1.0f;
                if (iss >> d && d < 0.99f) {
                    m.is_dielectric = true;
                }
            } else if (tag == "Tr") {
                float tr = 0.0f;
                if (iss >> tr && tr > 0.01f) {
                    m.is_dielectric = true;
                }
            } else if (tag == "map_Kd") {
                float dummy_bm = m.normal_strength;
                const std::string p = parseTexturePath(iss, dummy_bm);
                if (!p.empty()) {
                    m.albedo_map = ImageTexture::load(resolvePath(base_dir, p), true);
                }
            } else if (tag == "map_Bump" || tag == "map_bump" || tag == "bump" || tag == "norm" || tag == "map_Kn") {
                float bm = m.normal_strength;
                const std::string p = parseTexturePath(iss, bm);
                if (!p.empty()) {
                    m.normal_strength = bm;
                    m.normal_map = ImageTexture::load(resolvePath(base_dir, p), false);
                }
            }
        }
    }

    static void orthonormalizeVertexTBN(std::vector<MeshVertex>& verts,
                                        const std::vector<glm::vec3>& accum_T,
                                        const std::vector<glm::vec3>& accum_B) {
        for (size_t i = 0; i < verts.size(); ++i) {
            MeshVertex& v = verts[i];
            const glm::vec3 N = safeNormalize(v.normal, glm::vec3(0.0f, 1.0f, 0.0f));
            v.normal = N;

            const glm::vec3& T_acc = accum_T[i];
            const glm::vec3& B_acc = accum_B[i];
            const glm::vec3 T_proj = T_acc - N * glm::dot(N, T_acc);

            if (glm::dot(T_proj, T_proj) < 1e-10f) {
                ONB onb(N);
                v.tangent = onb.u;
                v.handedness = 1.0f;
                v.bitangent = glm::cross(N, v.tangent);
            } else {
                v.tangent = glm::normalize(T_proj);
                v.handedness = (glm::dot(glm::cross(N, v.tangent), B_acc) < 0.0f) ? -1.0f : 1.0f;
                v.bitangent = v.handedness * glm::cross(N, v.tangent);
            }
        }
    }
};

class Mesh : public Object {
public:
    std::shared_ptr<MeshData> data;
    bool use_mtl_materials = false;

    Mesh(std::shared_ptr<MeshData> data_in, const Material& mat, bool use_mtl = false)
        : data(std::move(data_in)), use_mtl_materials(use_mtl) {
        this->material = mat;
        this->color = mat.diffuse;
    }

    AABB worldBounds() const override {
        if (!data || data->triangles.empty()) return AABB{};
        return transformAABB(data->local_bounds);
    }

    Hit intersect(const Ray& ray, float t_min = EPSILON, float t_max = INF) const override {
        Hit hit;
        if (!data || data->triangles.empty()) return hit;

        const LocalRayInfo info = toLocalRay(ray, t_min, t_max);
        float best_t = info.t_max;
        int best_tri = -1;
        float best_u = 0.0f;
        float best_v = 0.0f;

        data->blas.intersectClosest(info.ray, info.t_min, best_t,
            [&](uint32_t tri_idx, float q_min, float& q_max) -> bool {
                float t = 0.0f, u = 0.0f, v = 0.0f;
                if (data->intersectTriangleLocal(tri_idx, info.ray, q_min, q_max, t, u, v)) {
                    q_max = t;
                    best_tri = static_cast<int>(tri_idx);
                    best_u = u;
                    best_v = v;
                    return true;
                }
                return false;
            });

        if (best_tri < 0) return hit;

        const MeshTriangle& tri = data->triangles[best_tri];
        const MeshVertex& v0 = data->vertices[tri.i0];
        const MeshVertex& v1 = data->vertices[tri.i1];
        const MeshVertex& v2 = data->vertices[tri.i2];
        const float w0 = 1.0f - best_u - best_v;

        const glm::vec3 p_local = info.ray.at(best_t);
        const glm::vec3 N_local = safeNormalize(w0 * v0.normal + best_u * v1.normal + best_v * v2.normal, tri.geo_normal);
        const glm::vec2 uv = w0 * v0.uv + best_u * v1.uv + best_v * v2.uv;
        const glm::vec3 T_local = w0 * v0.tangent + best_u * v1.tangent + best_v * v2.tangent;
        const glm::vec3 B_local = w0 * v0.bitangent + best_u * v1.bitangent + best_v * v2.bitangent;

        const Material* hit_mat = &material;
        if (use_mtl_materials && tri.mat_idx >= 0 && tri.mat_idx < static_cast<int>(data->sub_materials.size())) {
            hit_mat = &data->sub_materials[tri.mat_idx];
        }

        finalizeHit(hit, ray, best_t, info.scale_len, p_local, tri.geo_normal, N_local, T_local, B_local, uv, *hit_mat);
        return hit;
    }

    bool intersectAny(const Ray& ray, float t_min = EPSILON, float t_max = INF) const override {
        if (!data || data->triangles.empty()) return false;
        const LocalRayInfo info = toLocalRay(ray, t_min, t_max);
        return data->blas.intersectAny(info.ray, info.t_min, info.t_max,
            [&](uint32_t tri_idx, float q_min, float q_max) -> bool {
                float t = 0.0f, u = 0.0f, v = 0.0f;
                return data->intersectTriangleLocal(tri_idx, info.ray, q_min, q_max, t, u, v);
            });
    }

    void collectIntervals(const Ray& ray, float t_max, std::vector<float>& out_t) const override {
        if (!data || data->triangles.empty()) return;
        const LocalRayInfo info = toLocalRay(ray, EPSILON, t_max);
        data->blas.collectAll(info.ray, info.t_min, info.t_max,
            [&](uint32_t tri_idx, float q_min, float q_max) {
                float t = 0.0f, u = 0.0f, v = 0.0f;
                if (data->intersectTriangleLocal(tri_idx, info.ray, q_min, q_max, t, u, v)) {
                    out_t.push_back(t / info.scale_len);
                }
            });
    }
};

#endif // MESH_H
