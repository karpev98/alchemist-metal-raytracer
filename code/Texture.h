#ifndef TEXTURE_H
#define TEXTURE_H

#include "Core.h"
#include "third_party/stb_image.h"

#include <algorithm>
#include <cmath>
#include <memory>
#include <string>
#include <vector>

class ImageTexture {
public:
    ImageTexture() = default;

    explicit ImageTexture(const std::string& path, bool is_srgb = true) {
        loadFromFile(path, is_srgb);
    }

    static std::shared_ptr<ImageTexture> load(const std::string& path, bool is_srgb = true) {
        auto tex = std::make_shared<ImageTexture>();
        tex->loadFromFile(path, is_srgb);
        return tex;
    }

    static std::shared_ptr<ImageTexture> fromBuffer(int w, int h, const std::vector<glm::vec3>& linear_pixels) {
        auto tex = std::make_shared<ImageTexture>();
        if (w > 0 && h > 0 && static_cast<size_t>(w) * static_cast<size_t>(h) == linear_pixels.size()) {
            tex->w_ = w;
            tex->h_ = h;
            tex->pixels_ = linear_pixels;
        }
        return tex;
    }

    bool valid() const {
        return w_ > 0 && h_ > 0 && static_cast<size_t>(w_) * static_cast<size_t>(h_) == pixels_.size();
    }

    int width() const { return w_; }
    int height() const { return h_; }
    const std::vector<glm::vec3>& pixels() const { return pixels_; }

    glm::vec3 sample(const glm::vec2& uv) const {
        if (!valid()) {
            return glm::vec3(1.0f);
        }

        // Repeat wrap into [0, 1)
        float u_w = uv.x - std::floor(uv.x);
        float v_w = uv.y - std::floor(uv.y);
        if (u_w >= 1.0f) u_w -= 1.0f;
        if (v_w >= 1.0f) v_w -= 1.0f;
        if (u_w < 0.0f) u_w += 1.0f;
        if (v_w < 0.0f) v_w += 1.0f;

        // Flip v for OBJ texture coordinates so +v points UP in image space
        float fx = u_w * static_cast<float>(w_ - 1);
        float fy = (1.0f - v_w) * static_cast<float>(h_ - 1);

        int x0 = static_cast<int>(std::floor(fx));
        int y0 = static_cast<int>(std::floor(fy));
        float tx = fx - static_cast<float>(x0);
        float ty = fy - static_cast<float>(y0);

        x0 = ((x0 % w_) + w_) % w_;
        y0 = ((y0 % h_) + h_) % h_;
        int x1 = (x0 + 1) % w_;
        int y1 = (y0 + 1) % h_;

        const glm::vec3& c00 = pixels_[static_cast<size_t>(y0) * static_cast<size_t>(w_) + static_cast<size_t>(x0)];
        const glm::vec3& c10 = pixels_[static_cast<size_t>(y0) * static_cast<size_t>(w_) + static_cast<size_t>(x1)];
        const glm::vec3& c01 = pixels_[static_cast<size_t>(y1) * static_cast<size_t>(w_) + static_cast<size_t>(x0)];
        const glm::vec3& c11 = pixels_[static_cast<size_t>(y1) * static_cast<size_t>(w_) + static_cast<size_t>(x1)];

        glm::vec3 c0 = c00 * (1.0f - tx) + c10 * tx;
        glm::vec3 c1 = c01 * (1.0f - tx) + c11 * tx;
        return c0 * (1.0f - ty) + c1 * ty;
    }

private:
    bool loadFromFile(const std::string& path, bool is_srgb) {
        w_ = 0;
        h_ = 0;
        pixels_.clear();

        int w = 0, h = 0, comp = 0;
        unsigned char* data = stbi_load(path.c_str(), &w, &h, &comp, 3);
        if (!data || w <= 0 || h <= 0) {
            if (data) {
                stbi_image_free(data);
            }
            return false;
        }

        w_ = w;
        h_ = h;
        const size_t count = static_cast<size_t>(w) * static_cast<size_t>(h);
        pixels_.resize(count);

        constexpr float inv255 = 1.0f / 255.0f;
        for (size_t i = 0; i < count; ++i) {
            float r = static_cast<float>(data[3 * i + 0]) * inv255;
            float g = static_cast<float>(data[3 * i + 1]) * inv255;
            float b = static_cast<float>(data[3 * i + 2]) * inv255;
            if (is_srgb) {
                r = std::pow(r, 2.2f);
                g = std::pow(g, 2.2f);
                b = std::pow(b, 2.2f);
            }
            pixels_[i] = glm::vec3(r, g, b);
        }

        stbi_image_free(data);
        return true;
    }

    int w_ = 0;
    int h_ = 0;
    std::vector<glm::vec3> pixels_;
};

class EnvironmentMap {
public:
    EnvironmentMap() = default;

    bool loadHDR(const std::string& path,
                 float intensity = 1.0f,
                 float rotation_rad = 0.0f,
                 float max_radiance = 25.0f) {
        w_ = 0;
        h_ = 0;
        pixels_.clear();
        intensity_ = intensity;
        rotation_rad_ = rotation_rad;
        max_radiance_ = max_radiance;

        int w = 0, h = 0, comp = 0;
        float* data = stbi_loadf(path.c_str(), &w, &h, &comp, 3);
        if (!data || w <= 0 || h <= 0) {
            if (data) {
                stbi_image_free(data);
            }
            return false;
        }

        w_ = w;
        h_ = h;
        const size_t count = static_cast<size_t>(w) * static_cast<size_t>(h);
        pixels_.resize(count);

        for (size_t i = 0; i < count; ++i) {
            float r = data[3 * i + 0];
            float g = data[3 * i + 1];
            float b = data[3 * i + 2];
            if (!std::isfinite(r) || r < 0.0f) r = 0.0f;
            if (!std::isfinite(g) || g < 0.0f) g = 0.0f;
            if (!std::isfinite(b) || b < 0.0f) b = 0.0f;
            // Radiance .hdr files are already linear float values: NO gamma decoding
            pixels_[i] = glm::vec3(r, g, b);
        }

        stbi_image_free(data);
        return true;
    }

    bool valid() const {
        return w_ > 0 && h_ > 0 && static_cast<size_t>(w_) * static_cast<size_t>(h_) == pixels_.size();
    }

    int width() const { return w_; }
    int height() const { return h_; }
    float intensity() const { return intensity_; }
    float rotationRad() const { return rotation_rad_; }
    float maxRadiance() const { return max_radiance_; }
    const std::vector<glm::vec3>& pixels() const { return pixels_; }

    glm::vec3 sample(const glm::vec3& ray_dir) const {
        if (!valid()) {
            return glm::vec3(0.0f);
        }

        float len = glm::length(ray_dir);
        if (len <= 1e-8f) {
            return glm::vec3(0.0f);
        }
        glm::vec3 d = ray_dir / len;

        // Latitude-longitude spherical projection
        float theta = std::acos(glm::clamp(d.y, -1.0f, 1.0f)); // [0, PI]
        float phi = std::atan2(d.z, d.x) + rotation_rad_;
        float u = (phi / (2.0f * PI)) + 0.5f;
        u = u - std::floor(u);
        float v = theta / PI;

        // Wrap horizontally in x, clamp vertically in y
        float fx = u * static_cast<float>(w_);
        float fy = glm::clamp(v, 0.0f, 1.0f) * static_cast<float>(h_ - 1);

        int x0 = static_cast<int>(std::floor(fx));
        float tx = fx - static_cast<float>(x0);
        x0 = ((x0 % w_) + w_) % w_;
        int x1 = (x0 + 1) % w_;

        int y0 = glm::clamp(static_cast<int>(std::floor(fy)), 0, h_ - 1);
        int y1 = std::min(y0 + 1, h_ - 1);
        float ty = fy - static_cast<float>(y0);

        const glm::vec3& c00 = pixels_[static_cast<size_t>(y0) * static_cast<size_t>(w_) + static_cast<size_t>(x0)];
        const glm::vec3& c10 = pixels_[static_cast<size_t>(y0) * static_cast<size_t>(w_) + static_cast<size_t>(x1)];
        const glm::vec3& c01 = pixels_[static_cast<size_t>(y1) * static_cast<size_t>(w_) + static_cast<size_t>(x0)];
        const glm::vec3& c11 = pixels_[static_cast<size_t>(y1) * static_cast<size_t>(w_) + static_cast<size_t>(x1)];

        glm::vec3 c0 = c00 * (1.0f - tx) + c10 * tx;
        glm::vec3 c1 = c01 * (1.0f - tx) + c11 * tx;
        glm::vec3 rad = (c0 * (1.0f - ty) + c1 * ty) * intensity_;

        return glm::clamp(rad, glm::vec3(0.0f), glm::vec3(max_radiance_));
    }

private:
    int w_ = 0;
    int h_ = 0;
    float intensity_ = 1.0f;
    float rotation_rad_ = 0.0f;
    float max_radiance_ = 25.0f;
    std::vector<glm::vec3> pixels_;
};

#endif /* TEXTURE_H */
