//
//  Material.h
//  Raytracer
//
//  Created by Piotr Didyk on 14.07.21.
//

#ifndef Material_h
#define Material_h

#include <cstdint>
#include <memory>
#include "glm/glm.hpp"

class ImageTexture;

enum class ProceduralType {
    NONE = 0,
    MARBLE = 1,
    WOOD = 2,
    TERRAIN_ROCK = 3,
    NOISE_BUMP_ONLY = 4
};

/**
 Structure describing a material of an object
 */
struct Material {
    glm::vec3 ambient = glm::vec3(0.0f);
    glm::vec3 diffuse = glm::vec3(1.0f);
    glm::vec3 specular = glm::vec3(0.0f);
    float shininess = 0.0f;

    float reflectivity = 0.0f;
    float roughness = 0.0f;

    bool is_dielectric = false;
    float ior = 1.5f;
    glm::vec3 absorption_sigma{0.0f};
    bool cast_caustic = false;

    glm::vec3 emission{0.0f};

    std::shared_ptr<ImageTexture> albedo_map = nullptr;
    std::shared_ptr<ImageTexture> normal_map = nullptr;
    float normal_strength = 1.0f;
    glm::vec2 uv_scale{1.0f, 1.0f};

    ProceduralType procedural_type = ProceduralType::NONE;
    float noise_scale = 2.0f;
    float turbulence_strength = 5.0f;
    float bump_strength = 0.0f;
    glm::vec3 color_a{0.95f};
    glm::vec3 color_b{0.65f};
    glm::vec3 vein_color{0.08f};
    uint32_t noise_seed = 42;
};

#endif /* Material_h */
