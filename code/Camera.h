#ifndef CAMERA_H
#define CAMERA_H

#include "Core.h"

class Camera {
private:
    glm::vec3 eye{0.0f, 0.0f, 0.0f};
    glm::vec3 forward{0.0f, 0.0f, -1.0f};
    glm::vec3 right{1.0f, 0.0f, 0.0f};
    glm::vec3 cam_up{0.0f, 1.0f, 0.0f};
    float half_width = 0.57735027f;
    float half_height = 0.57735027f;
    int width = 800;
    int height = 600;
    float aperture_radius = 0.0f;
    float focal_distance = 5.0f;

public:
    Camera()
        : Camera(glm::vec3(0.0f, 0.0f, 0.0f), glm::vec3(0.0f, 0.0f, -1.0f),
                 glm::vec3(0.0f, 1.0f, 0.0f), 60.0f, 800, 600, 0.0f, 5.0f) {}

    Camera(glm::vec3 eye, glm::vec3 look_at, glm::vec3 up, float fov_deg, int width, int height,
           float aperture_radius = 0.0f, float focal_distance = 5.0f)
        : eye(eye),
          width(std::max(1, width)),
          height(std::max(1, height)),
          aperture_radius(std::max(0.0f, aperture_radius)),
          focal_distance(std::max(EPSILON, focal_distance)) {
        forward = glm::normalize(look_at - eye);
        glm::vec3 up_dir = glm::normalize(up);
        if (std::abs(glm::dot(forward, up_dir)) > 0.9999f) {
            up_dir = (std::abs(forward.y) < 0.9f) ? glm::vec3(0.0f, 1.0f, 0.0f)
                                                  : glm::vec3(0.0f, 0.0f, 1.0f);
        }
        right = glm::normalize(glm::cross(forward, up_dir));
        cam_up = glm::normalize(glm::cross(right, forward));

        float aspect = static_cast<float>(this->width) / static_cast<float>(this->height);
        half_height = std::tan(glm::radians(fov_deg) * 0.5f);
        half_width = aspect * half_height;
    }

    Ray generateRay(int px, int py, int sample_idx, int total_spp, RNG& rng) const {
        float ox = 0.5f;
        float oy = 0.5f;

        if (total_spp > 1) {
            int k = static_cast<int>(std::sqrt(static_cast<float>(total_spp)));
            if (k >= 1 && sample_idx < k * k) {
                int sx = sample_idx % k;
                int sy = sample_idx / k;
                ox = (static_cast<float>(sx) + rng.uniform01()) / static_cast<float>(k);
                oy = (static_cast<float>(sy) + rng.uniform01()) / static_cast<float>(k);
            } else {
                ox = rng.uniform01();
                oy = rng.uniform01();
            }
        }

        float u_ndc = ((static_cast<float>(px) + ox) / static_cast<float>(width)) * 2.0f - 1.0f;
        float v_ndc = 1.0f - ((static_cast<float>(py) + oy) / static_cast<float>(height)) * 2.0f;

        glm::vec3 pinhole_dir =
            glm::normalize(forward + u_ndc * half_width * right + v_ndc * half_height * cam_up);

        if (aperture_radius > 0.0f) {
            float cos_theta = std::max(1e-4f, glm::dot(pinhole_dir, forward));
            float t_focus = focal_distance / cos_theta;
            glm::vec3 p_focus = eye + t_focus * pinhole_dir;
            glm::vec2 disk = rng.randomInUnitDisk() * aperture_radius;
            glm::vec3 ray_origin = eye + disk.x * right + disk.y * cam_up;
            glm::vec3 ray_dir = glm::normalize(p_focus - ray_origin);
            return Ray(ray_origin, ray_dir);
        }

        return Ray(eye, pinhole_dir);
    }

    glm::vec3 getEye() const { return eye; }
    glm::vec3 getForward() const { return forward; }
    glm::vec3 getRight() const { return right; }
    glm::vec3 getUp() const { return cam_up; }
    float getHalfWidth() const { return half_width; }
    float getHalfHeight() const { return half_height; }
    float getApertureRadius() const { return aperture_radius; }
    float getFocalDistance() const { return focal_distance; }
    float getFovDeg() const { return 2.0f * glm::degrees(std::atan(half_height)); }
    int getWidth() const { return width; }
    int getHeight() const { return height; }
};

#endif /* CAMERA_H */
