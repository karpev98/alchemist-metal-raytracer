//
/**
@file Image.h
*/

//  Image.h
//  Raytracer
//
//  Created by Piotr Didyk on 14.07.21.
//

#ifndef Image_h
#define Image_h

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <vector>

#include "glm/glm.hpp"
#include "third_party/stb_image_write.h"

enum class ToneMapMode {
    NONE_CLAMP,
    REINHARD,
    ACES
};

/**
 Class allowing for creating an image and writing it to a file
 */
class Image {
private:
    int width, height; ///< width and height of the image
    int* data;         ///< a pointer to the data representing the image

    static inline int clampByte(int v) {
        return std::max(0, std::min(255, v));
    }

    static inline float sanitizeChannel(float v) {
        return (std::isfinite(v) && v > 0.0f) ? v : 0.0f;
    }

    static inline glm::vec3 acesFitted(const glm::vec3& x) {
        const float a = 2.51f;
        const float b = 0.03f;
        const float c = 2.43f;
        const float d = 0.59f;
        const float e = 0.14f;
        return glm::clamp((x * (a * x + b)) / (x * (c * x + d) + e), 0.0f, 1.0f);
    }

public:
    std::vector<glm::vec3> linear_buffer;

    /**
     @param width width of the image
     @param height height of the image
     */
    Image(int width, int height)
        : width(width),
          height(height),
          data(new int[3 * static_cast<size_t>(width) * static_cast<size_t>(height)]()),
          linear_buffer(static_cast<size_t>(width) * static_cast<size_t>(height), glm::vec3(0.0f)) {}

    ~Image() {
        delete[] data;
        data = nullptr;
    }

    Image(const Image& other)
        : width(other.width),
          height(other.height),
          data(new int[3 * static_cast<size_t>(other.width) * static_cast<size_t>(other.height)]),
          linear_buffer(other.linear_buffer) {
        std::copy(other.data,
                  other.data + 3 * static_cast<size_t>(width) * static_cast<size_t>(height),
                  data);
    }

    Image& operator=(const Image& other) {
        if (this == &other) return *this;
        int* new_data =
            new int[3 * static_cast<size_t>(other.width) * static_cast<size_t>(other.height)];
        std::copy(other.data,
                  other.data + 3 * static_cast<size_t>(other.width) * static_cast<size_t>(other.height),
                  new_data);
        delete[] data;
        data = new_data;
        width = other.width;
        height = other.height;
        linear_buffer = other.linear_buffer;
        return *this;
    }

    Image(Image&& other) noexcept
        : width(other.width),
          height(other.height),
          data(other.data),
          linear_buffer(std::move(other.linear_buffer)) {
        other.width = 0;
        other.height = 0;
        other.data = nullptr;
    }

    Image& operator=(Image&& other) noexcept {
        if (this == &other) return *this;
        delete[] data;
        width = other.width;
        height = other.height;
        data = other.data;
        linear_buffer = std::move(other.linear_buffer);
        other.width = 0;
        other.height = 0;
        other.data = nullptr;
        return *this;
    }

    int getWidth() const { return width; }
    int getHeight() const { return height; }

    void setLinearPixel(int x, int y, const glm::vec3& c) {
        if (x < 0 || x >= width || y < 0 || y >= height) return;
        linear_buffer[static_cast<size_t>(y) * static_cast<size_t>(width) +
                      static_cast<size_t>(x)] = c;
    }

    glm::vec3 getLinearPixel(int x, int y) const {
        if (x < 0 || x >= width || y < 0 || y >= height) return glm::vec3(0.0f);
        return linear_buffer[static_cast<size_t>(y) * static_cast<size_t>(width) +
                             static_cast<size_t>(x)];
    }

    glm::vec3 getDisplayPixel01(int x, int y) const {
        if (x < 0 || x >= width || y < 0 || y >= height || !data) return glm::vec3(0.0f);
        size_t idx = 3 * (static_cast<size_t>(y) * static_cast<size_t>(width) +
                          static_cast<size_t>(x));
        return glm::vec3(static_cast<float>(data[idx]) / 255.0f,
                         static_cast<float>(data[idx + 1]) / 255.0f,
                         static_cast<float>(data[idx + 2]) / 255.0f);
    }

    void finalize(ToneMapMode mode = ToneMapMode::ACES, float exposure = 1.0f,
                  float gamma = 2.2f) {
        const float inv_gamma = (gamma > 0.0f) ? (1.0f / gamma) : 1.0f;
        const size_t total = static_cast<size_t>(width) * static_cast<size_t>(height);
        for (size_t i = 0; i < total; ++i) {
            glm::vec3 c = linear_buffer[i];
            c.r = sanitizeChannel(c.r);
            c.g = sanitizeChannel(c.g);
            c.b = sanitizeChannel(c.b);
            c *= exposure;

            switch (mode) {
                case ToneMapMode::NONE_CLAMP:
                    c = glm::clamp(c, 0.0f, 1.0f);
                    break;
                case ToneMapMode::REINHARD:
                    c = c / (glm::vec3(1.0f) + c);
                    c = glm::clamp(c, 0.0f, 1.0f);
                    break;
                case ToneMapMode::ACES:
                    c = acesFitted(c);
                    break;
            }

            if (gamma > 0.0f && gamma != 1.0f) {
                c = glm::pow(glm::clamp(c, 0.0f, 1.0f), glm::vec3(inv_gamma));
            }

            data[3 * i] = clampByte(static_cast<int>(std::round(c.r * 255.0f)));
            data[3 * i + 1] = clampByte(static_cast<int>(std::round(c.g * 255.0f)));
            data[3 * i + 2] = clampByte(static_cast<int>(std::round(c.b * 255.0f)));
        }
    }

    /**
     Writes an image to a file in ppm format
     @param path the path where to write the target image
     */
    void writeImage(const char* path) const {
        std::ofstream file;
        file.open(path);
        file << "P3\n";
        file << width << " " << height << "\n";
        file << 255 << "\n";
        for (int h = 0; h < height; h++) {
            for (int w = 0; w < width; w++) {
                size_t idx = 3 * (static_cast<size_t>(h) * static_cast<size_t>(width) +
                                  static_cast<size_t>(w));
                file << data[idx] << " " << data[idx + 1] << " " << data[idx + 2] << "  ";
            }
            file << "\n";
        }
        file.close();
    }

    bool writePNG(const char* path) const {
        if (width <= 0 || height <= 0 || !data) return false;
        const size_t total_bytes = 3 * static_cast<size_t>(width) * static_cast<size_t>(height);
        std::vector<uint8_t> bytes(total_bytes);
        for (size_t i = 0; i < total_bytes; ++i) {
            bytes[i] = static_cast<uint8_t>(clampByte(data[i]));
        }
        return stbi_write_png(path, width, height, 3, bytes.data(), width * 3) != 0;
    }

    /**
     Set a value for one pixel
     @param x x coordinate of the pixel - index of the column counting from left to right
     @param y y coordinate of the pixel - index of the row counting from top to bottom
     @param r red channel value in range from 0 to 255
     @param g green channel value in range from 0 to 255
     @param b blue channel value in range from 0 to 255
     */
    void setPixel(int x, int y, int r, int g, int b) {
        if (x < 0 || x >= width || y < 0 || y >= height) return;
        size_t idx = 3 * (static_cast<size_t>(y) * static_cast<size_t>(width) +
                          static_cast<size_t>(x));
        data[idx] = clampByte(r);
        data[idx + 1] = clampByte(g);
        data[idx + 2] = clampByte(b);
    }

    /**
     Set a value for one pixel
     @param x x coordinate of the pixel - index of the column counting from left to right
     @param y y coordinate of the pixel - index of the row counting from top to bottom
     @param r red channel value in range from 0 to 1
     @param g green channel value in range from 0 to 1
     @param b blue channel value in range from 0 to 1
     */
    void setPixel(int x, int y, float r, float g, float b) {
        if (x < 0 || x >= width || y < 0 || y >= height) return;
        size_t idx = 3 * (static_cast<size_t>(y) * static_cast<size_t>(width) +
                          static_cast<size_t>(x));
        data[idx] = clampByte(static_cast<int>(std::round(255.0f * r)));
        data[idx + 1] = clampByte(static_cast<int>(std::round(255.0f * g)));
        data[idx + 2] = clampByte(static_cast<int>(std::round(255.0f * b)));
    }

    /**
     Set a value for one pixel
     @param x x coordinate of the pixel - index of the column counting from left to right
     @param y y coordinate of the pixel - index of the row counting from top to bottom
     @param color color of the pixel expressed as vec3 of RGB values in range from 0 to 1
     */
    void setPixel(int x, int y, glm::vec3 color) {
        setPixel(x, y, color.r, color.g, color.b);
    }
};

#endif /* Image_h */
