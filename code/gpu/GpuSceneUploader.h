#ifndef GPU_SCENE_UPLOADER_H
#define GPU_SCENE_UPLOADER_H

#include "GpuTypes.h"
#include "Renderer.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <memory>
#include <unordered_map>
#include <unordered_set>
#include <vector>

struct GPUMeshUploadRange {
    uint32_t vertex_offset = 0;
    uint32_t vertex_count = 0;
    uint32_t tri_offset = 0;
    uint32_t tri_count = 0;
    uint32_t sub_mat_offset = 0;
};

struct GPUMeshInstanceDesc {
    uint32_t mesh_idx = 0;
    uint32_t gpu_obj_idx = 0;
    uint32_t rt_mask = GPU_RT_MASK_OPAQUE_CAUSTIC;
    uint32_t is_analytic_bbox = 0; // 0 = triangle mesh, 1 = sphere, 2 = box, 3 = quad
    uint32_t ift_offset = 0;       // 0 = sphere, 1 = box, 2 = quad
    uint32_t base_rt_mask = GPU_RT_MASK_OPAQUE_CAUSTIC;
    glm::mat4 base_local_transform{1.0f};
    glm::mat4 transform{1.0f};
};

struct GPUSceneData {
    std::vector<GPUObject> objects;
    std::vector<uint32_t> analytic_object_indices; // [0..num_analytic_bounded-1] then [..+num_analytic_infinite]
    std::vector<uint32_t> analytic_glass_indices;
    std::vector<uint32_t> analytic_emitter_indices;

    // Native Metal RT geometry + instance staging
    std::vector<GPUVertex> vertices;
    std::vector<uint32_t> tri_indices; // flat (i0, i1, i2) triplets per triangle
    std::vector<GPUTriShading> tri_shading;
    std::vector<GPUMeshUploadRange> unique_meshes;
    std::vector<GPUMeshInstanceDesc> mesh_instances;
    std::vector<uint32_t> instance_to_obj;

    std::vector<GPUMaterial> materials;
    std::vector<GPULight> lights;
    std::vector<GPUAliasEntry> alias_table;
    std::vector<GPUMeshMedium> mesh_media;
    std::vector<GPUBlobMedium> blob_media;
    std::vector<GPUBlob> blobs;
    std::vector<GPUPerlinTable> perlin_tables;

    // Hardware texture sources (uploaded into MTLTexture in MetalRenderer)
    std::vector<std::shared_ptr<ImageTexture>> image_textures;
    std::shared_ptr<EnvironmentMap> env_map;
    bool has_caustic_map = false;
    int caustic_w = 0;
    int caustic_h = 0;
    std::vector<glm::vec3> caustic_irradiance;

    uint32_t num_analytic_bounded = 0;
    uint32_t num_analytic_infinite = 0;
    uint32_t analytic_inst_start = 0;
    bool has_mesh_glass = false;
    bool has_any_volumes = false;
    glm::vec3 vol_union_bmin{1e30f};
    glm::vec3 vol_union_bmax{-1e30f};
    glm::vec3 mesh_glass_bmin{1e30f};
    glm::vec3 mesh_glass_bmax{-1e30f};
    std::unordered_map<const Object*, uint32_t> obj_ptr_to_idx;
    std::unordered_map<const Light*, uint32_t> light_ptr_to_idx;
    std::vector<int32_t> obj_to_mesh_inst;
};

class GpuSceneUploader {
public:
    static void rebuildAliasTable(const std::vector<GPULight>& lights,
                                  std::vector<GPUAliasEntry>& out_alias_table) {
        out_alias_table.clear();
        if (lights.empty()) return;

        auto lum3 = [](const glm::vec3& c) -> float {
            return 0.2126f * c.r + 0.7152f * c.g + 0.0722f * c.b;
        };

        const size_t n = lights.size();
        std::vector<float> light_weights(n, 0.0f);
        double sum_w = 0.0;
        for (size_t i = 0; i < n; ++i) {
            const GPULight& l = lights[i];
            float w = 0.0f;
            const glm::vec3 rad = glm::vec3(l.color_or_radiance);
            if (l.meta.x == GPU_LIGHT_POINT) {
                w = lum3(rad);
            } else if (l.meta.x == GPU_LIGHT_QUAD) {
                w = lum3(rad) * l.u_vec.w;
            } else {
                w = lum3(rad) * l.u_vec.w;
            }
            w = std::max(1e-6f, w);
            light_weights[i] = w;
            sum_w += static_cast<double>(w);
        }
        if (sum_w <= 0.0) sum_w = 1.0;

        out_alias_table.resize(n);
        std::vector<double> scaled(n);
        std::vector<uint32_t> small_q;
        std::vector<uint32_t> large_q;
        small_q.reserve(n);
        large_q.reserve(n);

        for (size_t i = 0; i < n; ++i) {
            const double p = static_cast<double>(light_weights[i]) / sum_w;
            out_alias_table[i].pmf = static_cast<float>(p);
            out_alias_table[i].pad = 0u;
            scaled[i] = p * static_cast<double>(n);
            if (scaled[i] < 1.0) {
                small_q.push_back(static_cast<uint32_t>(i));
            } else {
                large_q.push_back(static_cast<uint32_t>(i));
            }
        }

        while (!small_q.empty() && !large_q.empty()) {
            const uint32_t l = small_q.back();
            small_q.pop_back();
            const uint32_t g = large_q.back();
            large_q.pop_back();

            out_alias_table[l].prob = static_cast<float>(scaled[l]);
            out_alias_table[l].alias_idx = g;

            scaled[g] = (scaled[g] + scaled[l]) - 1.0;
            if (scaled[g] < 1.0) {
                small_q.push_back(g);
            } else {
                large_q.push_back(g);
            }
        }

        for (uint32_t g : large_q) {
            out_alias_table[g].prob = 1.0f;
            out_alias_table[g].alias_idx = g;
        }
        for (uint32_t l : small_q) {
            out_alias_table[l].prob = 1.0f;
            out_alias_table[l].alias_idx = l;
        }
    }

    static GPUSceneData packScene(const Scene& scene) {
        GPUSceneData out;

        std::unordered_map<const ImageTexture*, int32_t> tex_cache;
        std::unordered_map<uint32_t, uint32_t> perlin_cache;
        struct UploadedMeshInfo {
            uint32_t unique_mesh_idx = 0;
            GPUMeshUploadRange range;
            uint32_t sub_mat_count = 0;
        };
        std::unordered_map<const MeshData*, UploadedMeshInfo> mesh_cache;

        auto registerImageTexture = [&](const std::shared_ptr<ImageTexture>& tex) -> int32_t {
            if (!tex || !tex->valid()) return -1;
            auto it = tex_cache.find(tex.get());
            if (it != tex_cache.end()) return it->second;

            const int32_t tex_id = static_cast<int32_t>(out.image_textures.size());
            out.image_textures.push_back(tex);
            tex_cache.emplace(tex.get(), tex_id);
            return tex_id;
        };

        auto getOrCreatePerlin = [&](uint32_t seed) -> uint32_t {
            auto it = perlin_cache.find(seed);
            if (it != perlin_cache.end()) return it->second;

            const uint32_t table_idx = static_cast<uint32_t>(out.perlin_tables.size());
            const PerlinNoise& pn = PerlinNoise::getCached(seed);
            GPUPerlinTable tbl{};
            const auto& grads = pn.grads();
            const auto& perm = pn.perm();
            for (size_t i = 0; i < 256; ++i) {
                tbl.grads[i] = glm::vec4(grads[i], 0.0f);
            }
            for (size_t i = 0; i < 512; ++i) {
                tbl.perm[i] = perm[i];
            }
            out.perlin_tables.push_back(tbl);
            perlin_cache.emplace(seed, table_idx);
            return table_idx;
        };

        auto addMaterial = [&](const Material& mat) -> uint32_t {
            const uint32_t mat_id = static_cast<uint32_t>(out.materials.size());
            GPUMaterial gm{};
            gm.ambient_shininess = glm::vec4(mat.ambient, mat.shininess);
            gm.diffuse_refl = glm::vec4(mat.diffuse, mat.reflectivity);
            gm.specular_rough = glm::vec4(mat.specular, mat.roughness);
            gm.absorption_ior = glm::vec4(mat.absorption_sigma, mat.ior);
            gm.emission_nstr = glm::vec4(mat.emission, mat.normal_strength);
            gm.color_a_nscale = glm::vec4(mat.color_a, mat.noise_scale);
            gm.color_b_turb = glm::vec4(mat.color_b, mat.turbulence_strength);
            gm.vein_bump = glm::vec4(mat.vein_color, mat.bump_strength);
            gm.uv_scale_pad = glm::vec4(mat.uv_scale, 0.0f, 0.0f);

            const int32_t alb_id = registerImageTexture(mat.albedo_map);
            const int32_t nrm_id = registerImageTexture(mat.normal_map);
            gm.tex_ids = glm::ivec4(
                alb_id,
                nrm_id,
                mat.is_dielectric ? 1 : 0,
                mat.cast_caustic ? 1 : 0
            );

            const uint32_t proc_type = static_cast<uint32_t>(mat.procedural_type);
            const uint32_t perlin_idx = (mat.procedural_type != ProceduralType::NONE)
                ? getOrCreatePerlin(mat.noise_seed)
                : 0u;
            gm.proc_params = glm::uvec4(proc_type, perlin_idx, 0u, 0u);

            out.materials.push_back(gm);
            return mat_id;
        };

        auto uploadMeshData = [&](const std::shared_ptr<MeshData>& md) -> UploadedMeshInfo {
            if (!md) return UploadedMeshInfo{};
            auto it = mesh_cache.find(md.get());
            if (it != mesh_cache.end()) return it->second;

            UploadedMeshInfo info{};
            info.unique_mesh_idx = static_cast<uint32_t>(out.unique_meshes.size());
            info.range.vertex_offset = static_cast<uint32_t>(out.vertices.size());
            info.range.vertex_count = static_cast<uint32_t>(md->vertices.size());
            info.range.tri_offset = static_cast<uint32_t>(out.tri_shading.size());
            info.range.tri_count = static_cast<uint32_t>(md->triangles.size());
            info.range.sub_mat_offset = static_cast<uint32_t>(out.materials.size());
            info.sub_mat_count = static_cast<uint32_t>(md->sub_materials.size());

            for (const auto& sm : md->sub_materials) {
                addMaterial(sm);
            }

            out.vertices.reserve(out.vertices.size() + md->vertices.size());
            for (const MeshVertex& v : md->vertices) {
                GPUVertex gv{};
                gv.pos_u = glm::vec4(v.pos, v.uv.x);
                gv.normal_v = glm::vec4(v.normal, v.uv.y);
                gv.tangent_h = glm::vec4(v.tangent, v.handedness);
                gv.bitangent = glm::vec4(v.bitangent, 0.0f);
                out.vertices.push_back(gv);
            }

            const size_t n_tris = md->triangles.size();
            out.tri_indices.reserve(out.tri_indices.size() + n_tris * 3u);
            out.tri_shading.reserve(out.tri_shading.size() + n_tris);
            for (size_t i = 0; i < n_tris; ++i) {
                const MeshTriangle& mt = md->triangles[i];
                out.tri_indices.push_back(mt.i0);
                out.tri_indices.push_back(mt.i1);
                out.tri_indices.push_back(mt.i2);

                GPUTriShading gts{};
                const uint32_t sub_mat = (mt.mat_idx >= 0 && static_cast<uint32_t>(mt.mat_idx) < info.sub_mat_count)
                    ? static_cast<uint32_t>(mt.mat_idx)
                    : 0xFFFFFFFFu;
                gts.indices_mat = glm::uvec4(mt.i0, mt.i1, mt.i2, sub_mat);
                gts.geo_normal = glm::vec4(mt.geo_normal, 0.0f);
                out.tri_shading.push_back(gts);
            }

            out.unique_meshes.push_back(info.range);
            mesh_cache.emplace(md.get(), info);
            return info;
        };

        auto appendObject = [&](const std::shared_ptr<Object>& obj, uint32_t mesh_rt_mask, bool& out_is_mesh) -> uint32_t {
            const uint32_t obj_idx = static_cast<uint32_t>(out.objects.size());
            GPUObject go{};
            go.transform = obj->transform;
            go.inv_transform = obj->inv_transform;
            go.normal_matrix = glm::mat4(obj->normal_matrix);
            go.prev_world_from_curr = glm::mat4(1.0f);

            const uint32_t mat_id = addMaterial(obj->material);
            const AABB wb = obj->worldBounds();
            go.aabb_min = glm::vec4(wb.min_pt, 0.0f);
            go.aabb_max = glm::vec4(wb.max_pt, 0.0f);

            uint32_t shape_type = GPU_SHAPE_SPHERE;
            uint32_t flags = 0u;
            out_is_mesh = false;
            int32_t mapped_mesh_inst = -1;

            if (const auto* sp = dynamic_cast<const Sphere*>(obj.get())) {
                shape_type = GPU_SHAPE_SPHERE;
                go.data0 = glm::vec4(sp->center, sp->radius);
            } else if (const auto* pl = dynamic_cast<const Plane*>(obj.get())) {
                shape_type = GPU_SHAPE_PLANE;
                go.data0 = glm::vec4(pl->point, 0.0f);
                go.data1 = glm::vec4(pl->normal, 0.0f);
                go.data2 = glm::vec4(pl->tangent, 0.0f);
                go.data3 = glm::vec4(pl->bitangent, 0.0f);
            } else if (const auto* qd = dynamic_cast<const Quad*>(obj.get())) {
                shape_type = GPU_SHAPE_QUAD;
                go.data0 = glm::vec4(qd->corner, 0.0f);
                go.data1 = glm::vec4(qd->u_vec, 0.0f);
                go.data2 = glm::vec4(qd->v_vec, 0.0f);
                go.data3 = glm::vec4(qd->normal, 0.0f);
                go.data4 = glm::vec4(qd->w_vec, 0.0f);
                go.data5 = glm::vec4(qd->tangent, 0.0f);
                go.data6 = glm::vec4(qd->bitangent, 0.0f);
            } else if (const auto* bx = dynamic_cast<const Box*>(obj.get())) {
                shape_type = GPU_SHAPE_BOX;
                go.data0 = glm::vec4(bx->bmin, 0.0f);
                go.data1 = glm::vec4(bx->bmax, 0.0f);
            } else if (const auto* ms = dynamic_cast<const Mesh*>(obj.get())) {
                shape_type = GPU_SHAPE_MESH;
                out_is_mesh = true;
                if (ms->use_mtl_materials) {
                    flags |= 1u;
                }
                if (ms->data && !ms->data->triangles.empty()) {
                    const UploadedMeshInfo um = uploadMeshData(ms->data);
                    go.mesh_info = glm::uvec4(
                        um.range.vertex_offset,
                        um.range.tri_offset,
                        um.range.sub_mat_offset,
                        mesh_rt_mask
                    );

                    GPUMeshInstanceDesc inst{};
                    inst.mesh_idx = um.unique_mesh_idx;
                    inst.gpu_obj_idx = obj_idx;
                    inst.rt_mask = mesh_rt_mask;
                    inst.transform = obj->has_transform ? obj->transform : glm::mat4(1.0f);
                    mapped_mesh_inst = static_cast<int32_t>(out.mesh_instances.size());
                    out.mesh_instances.push_back(inst);
                    out.instance_to_obj.push_back(obj_idx);
                } else {
                    flags |= 2u; // empty mesh
                }
            }

            go.meta = glm::uvec4(shape_type, obj->has_transform ? 1u : 0u, mat_id, flags);
            out.objects.push_back(go);
            out.obj_to_mesh_inst.push_back(mapped_mesh_inst);
            out.obj_ptr_to_idx[obj.get()] = obj_idx;
            return obj_idx;
        };

        // 1. Bounded objects (Meshes go into Metal RT TLAS; non-mesh shapes go into analytic_object_indices)
        for (const auto& obj : scene.bounded_objects) {
            const Material& m = obj->material;
            const bool is_trans_glass = (m.is_dielectric && !m.cast_caustic);
            const uint32_t rt_mask = is_trans_glass ? GPU_RT_MASK_TRANS_GLASS : GPU_RT_MASK_OPAQUE_CAUSTIC;
            bool is_mesh = false;
            const uint32_t obj_idx = appendObject(obj, rt_mask, is_mesh);
            if (!is_mesh) {
                out.analytic_object_indices.push_back(obj_idx);
                ++out.num_analytic_bounded;
                if (is_trans_glass) {
                    out.analytic_glass_indices.push_back(obj_idx);
                }
            } else if (is_trans_glass) {
                out.has_mesh_glass = true;
                const glm::vec3 bmin = glm::vec3(out.objects[obj_idx].aabb_min);
                const glm::vec3 bmax = glm::vec3(out.objects[obj_idx].aabb_max);
                if (bmin.x <= bmax.x && bmin.y <= bmax.y && bmin.z <= bmax.z) {
                    out.mesh_glass_bmin = glm::min(out.mesh_glass_bmin, bmin);
                    out.mesh_glass_bmax = glm::max(out.mesh_glass_bmax, bmax);
                }
            }
        }

        // 2. Infinite objects (analytic Planes)
        for (const auto& obj : scene.infinite_objects) {
            bool is_mesh = false;
            const uint32_t obj_idx = appendObject(obj, GPU_RT_MASK_OPAQUE_CAUSTIC, is_mesh);
            out.analytic_object_indices.push_back(obj_idx);
            ++out.num_analytic_infinite;
        }

        // 3. Lights + Power-Weighted Vose Alias Table
        std::unordered_set<uint32_t> emitter_obj_set;
        for (const auto& light : scene.lights) {
            if (!light) continue;
            GPULight gl{};
            uint32_t emitter_idx = 0xFFFFFFFFu;
            const Object* em = light->getEmitterObject();
            if (em) {
                auto it = out.obj_ptr_to_idx.find(em);
                if (it != out.obj_ptr_to_idx.end()) {
                    emitter_idx = it->second;
                    emitter_obj_set.insert(emitter_idx);
                }
            }

            if (const auto* pl = dynamic_cast<const PointLight*>(light.get())) {
                gl.pos_or_corner = glm::vec4(pl->position, 0.0f);
                gl.color_or_radiance = glm::vec4(pl->color, pl->falloff);
                gl.meta = glm::uvec4(GPU_LIGHT_POINT, emitter_idx, 0u, 0u);
                out.light_ptr_to_idx[light.get()] = static_cast<uint32_t>(out.lights.size());
                out.lights.push_back(gl);
            } else if (const auto* ql = dynamic_cast<const QuadAreaLight*>(light.get())) {
                gl.pos_or_corner = glm::vec4(ql->corner, 0.0f);
                gl.color_or_radiance = glm::vec4(ql->radiance, ql->falloff);
                gl.u_vec = glm::vec4(ql->u_vec, ql->area);
                gl.v_vec = glm::vec4(ql->v_vec, 0.0f);
                gl.normal = glm::vec4(ql->normal, 0.0f);
                gl.meta = glm::uvec4(GPU_LIGHT_QUAD, emitter_idx, ql->two_sided ? 1u : 0u, 0u);
                out.light_ptr_to_idx[light.get()] = static_cast<uint32_t>(out.lights.size());
                out.lights.push_back(gl);
            } else if (const auto* sl = dynamic_cast<const SphereAreaLight*>(light.get())) {
                const float hemi_area = 2.0f * PI * sl->radius * sl->radius;
                gl.pos_or_corner = glm::vec4(sl->center, sl->radius);
                gl.color_or_radiance = glm::vec4(sl->radiance, sl->falloff);
                gl.u_vec = glm::vec4(0.0f, 0.0f, 0.0f, hemi_area);
                gl.meta = glm::uvec4(GPU_LIGHT_SPHERE, emitter_idx, 0u, 0u);
                out.light_ptr_to_idx[light.get()] = static_cast<uint32_t>(out.lights.size());
                out.lights.push_back(gl);
            }
        }

        rebuildAliasTable(out.lights, out.alias_table);

        // 4. Volumetric Absorbing Media (MeshMedium goes into Metal RT TLAS with mask 0x04; BlobMedium into blobs)
        for (const auto& vol : scene.volumes) {
            if (!vol) continue;
            if (const auto* mm = dynamic_cast<const MeshMedium*>(vol.get())) {
                if (mm->boundary_mesh && mm->boundary_mesh->data && !mm->boundary_mesh->data->triangles.empty()) {
                    bool is_mesh = false;
                    const uint32_t inst_idx = static_cast<uint32_t>(out.mesh_instances.size());
                    const uint32_t obj_idx = appendObject(mm->boundary_mesh, GPU_RT_MASK_MESH_MEDIUM, is_mesh);
                    GPUMeshMedium gm{};
                    gm.sigma_a = glm::vec4(mm->sigma_a, 0.0f);
                    gm.meta = glm::uvec4(obj_idx, inst_idx, 0u, 0u);
                    out.mesh_media.push_back(gm);
                    out.has_any_volumes = true;
                    const glm::vec3 bmin = glm::vec3(out.objects[obj_idx].aabb_min);
                    const glm::vec3 bmax = glm::vec3(out.objects[obj_idx].aabb_max);
                    if (bmin.x <= bmax.x && bmin.y <= bmax.y && bmin.z <= bmax.z) {
                        out.vol_union_bmin = glm::min(out.vol_union_bmin, bmin);
                        out.vol_union_bmax = glm::max(out.vol_union_bmax, bmax);
                    }
                }
            } else if (const auto* bm = dynamic_cast<const BlobMedium*>(vol.get())) {
                if (!bm->fast_blobs.empty() && bm->bounds.valid()) {
                    GPUBlobMedium gbm{};
                    gbm.sigma_iso = glm::vec4(bm->sigma_a, bm->iso_threshold);
                    gbm.bmin_step = glm::vec4(bm->bounds.min_pt, bm->step_size);
                    gbm.bmax_dens = glm::vec4(bm->bounds.max_pt, bm->density_modulated ? 1.0f : 0.0f);
                    gbm.blob_range = glm::uvec4(
                        static_cast<uint32_t>(out.blobs.size()),
                        static_cast<uint32_t>(bm->fast_blobs.size()),
                        0u, 0u
                    );
                    for (const auto& fb : bm->fast_blobs) {
                        GPUBlob gb{};
                        gb.center_r2 = glm::vec4(fb.center, fb.r2);
                        gb.inv_r2_weight = glm::vec4(fb.inv_r2, fb.weight, 0.0f, 0.0f);
                        out.blobs.push_back(gb);
                    }
                    out.blob_media.push_back(gbm);
                    out.has_any_volumes = true;
                    out.vol_union_bmin = glm::min(out.vol_union_bmin, bm->bounds.min_pt);
                    out.vol_union_bmax = glm::max(out.vol_union_bmax, bm->bounds.max_pt);
                }
            }
        }

        // 4.5 Unified Hardware RT Bounding-Box Instances for all bounded analytic primitives
        const uint32_t base_mesh_count = static_cast<uint32_t>(out.unique_meshes.size());
        out.analytic_inst_start = static_cast<uint32_t>(out.mesh_instances.size());
        for (uint32_t i = 0u; i < out.num_analytic_bounded; ++i) {
            const uint32_t obj_idx = out.analytic_object_indices[i];
            const GPUObject& go = out.objects[obj_idx];
            const GPUMaterial& mat = out.materials[go.meta.z];

            uint32_t rt_mask = GPU_RT_MASK_ANALYTIC_OPAQUE;
            if (emitter_obj_set.find(obj_idx) != emitter_obj_set.end()) {
                rt_mask = GPU_RT_MASK_ANALYTIC_EMITTER;
                out.analytic_emitter_indices.push_back(obj_idx);
            } else if (mat.tex_ids.z != 0 && mat.tex_ids.w == 0) {
                rt_mask = GPU_RT_MASK_ANALYTIC_GLASS;
            }

            uint32_t prim_local_idx = 0u;
            uint32_t ift_offset = 0u;
            glm::mat4 local_M(1.0f);
            bool valid_inst = true;

            if (go.meta.x == GPU_SHAPE_SPHERE) {
                prim_local_idx = 0u;
                ift_offset = 0u;
                const float r = std::max(1e-5f, go.data0.w);
                local_M = glm::translate(glm::mat4(1.0f), glm::vec3(go.data0)) *
                          glm::scale(glm::mat4(1.0f), glm::vec3(r));
            } else if (go.meta.x == GPU_SHAPE_BOX) {
                prim_local_idx = 1u;
                ift_offset = 1u;
                const glm::vec3 c = 0.5f * (glm::vec3(go.data0) + glm::vec3(go.data1));
                const glm::vec3 h = glm::max(0.5f * (glm::vec3(go.data1) - glm::vec3(go.data0)), glm::vec3(1e-5f));
                local_M = glm::translate(glm::mat4(1.0f), c) *
                          glm::scale(glm::mat4(1.0f), h);
            } else if (go.meta.x == GPU_SHAPE_QUAD) {
                prim_local_idx = 2u;
                ift_offset = 2u;
                const glm::vec3 u_v(go.data1);
                const glm::vec3 v_v(go.data2);
                glm::vec3 n_v(go.data3);
                const float nlen = glm::length(n_v);
                n_v = (nlen > 1e-6f) ? (n_v / nlen) : glm::vec3(0.0f, 0.0f, 1.0f);
                local_M = glm::mat4(
                    glm::vec4(u_v, 0.0f),
                    glm::vec4(v_v, 0.0f),
                    glm::vec4(n_v, 0.0f),
                    glm::vec4(glm::vec3(go.data0), 1.0f)
                );
                if (std::abs(glm::determinant(glm::mat3(local_M))) < 1e-10f) {
                    valid_inst = false;
                }
            } else {
                valid_inst = false;
            }

            if (!valid_inst) continue;

            GPUMeshInstanceDesc inst{};
            inst.mesh_idx = base_mesh_count + prim_local_idx;
            inst.gpu_obj_idx = obj_idx;
            inst.rt_mask = rt_mask;
            inst.is_analytic_bbox = prim_local_idx + 1u;
            inst.ift_offset = ift_offset;
            inst.base_rt_mask = rt_mask;
            inst.base_local_transform = local_M;
            inst.transform = ((go.meta.y != 0u) ? go.transform : glm::mat4(1.0f)) * local_M;
            out.obj_to_mesh_inst[obj_idx] = static_cast<int32_t>(out.mesh_instances.size());
            out.mesh_instances.push_back(inst);
            out.instance_to_obj.push_back(obj_idx);
        }

        // 5. Hardware Environment Map & Caustic Map references
        if (scene.env_map && scene.env_map->valid()) {
            out.env_map = scene.env_map;
        }
        if (scene.enable_photons &&
            scene.photon_map.storedPhotonCount() > 0 &&
            !scene.photon_map.baked_irradiance.empty()) {
            out.has_caustic_map = true;
            out.caustic_w = scene.photon_map.bake_res_x;
            out.caustic_h = scene.photon_map.bake_res_z;
            out.caustic_irradiance = scene.photon_map.baked_irradiance;
        }

        return out;
    }
};

#endif // GPU_SCENE_UPLOADER_H
