#ifndef SOBEL_COMMON_H
#define SOBEL_COMMON_H

#include <algorithm>
#include <cmath>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

struct SobelImage
{
    int width;
    int height;
    std::vector<unsigned char> pixels;
};

inline SobelImage readPGM(const std::string &path)
{
    std::ifstream input(path, std::ios::binary);
    std::string magic;
    int width, height, maxValue;
    if (!(input >> magic >> width >> height >> maxValue) ||
        magic != "P5" || width <= 0 || height <= 0 || maxValue != 255)
        throw std::runtime_error("Unable to read an 8-bit P5 PGM image: " + path);
    input.get();

    SobelImage image{width, height,
                     std::vector<unsigned char>(static_cast<std::size_t>(width) * height)};
    if (!input.read(reinterpret_cast<char *>(image.pixels.data()),
                    static_cast<std::streamsize>(image.pixels.size())))
        throw std::runtime_error("PGM image data is incomplete: " + path);
    return image;
}

inline void writePGM(const std::string &path, const SobelImage &image)
{
    std::ofstream output(path, std::ios::binary);
    if (!output)
        throw std::runtime_error("Unable to write output image: " + path);
    output << "P5\n" << image.width << " " << image.height << "\n255\n";
    output.write(reinterpret_cast<const char *>(image.pixels.data()),
                 static_cast<std::streamsize>(image.pixels.size()));
    if (!output)
        throw std::runtime_error("Failed while writing output image: " + path);
}

inline unsigned char sobelPixel(const SobelImage &source, int x, int y)
{
    const int left = std::max(x - 1, 0);
    const int right = std::min(x + 1, source.width - 1);
    const int top = std::max(y - 1, 0);
    const int bottom = std::min(y + 1, source.height - 1);

    const int topLeft = source.pixels[top * source.width + left];
    const int topRight = source.pixels[top * source.width + right];
    const int middleLeft = source.pixels[y * source.width + left];
    const int middleRight = source.pixels[y * source.width + right];
    const int bottomLeft = source.pixels[bottom * source.width + left];
    const int bottomRight = source.pixels[bottom * source.width + right];

    int response = -topLeft + topRight - 2 * middleLeft +
                   2 * middleRight - bottomLeft + bottomRight;
    return static_cast<unsigned char>(std::min(std::abs(response), 255));
}

inline void initializeOutput(const SobelImage &source, SobelImage &destination)
{
    destination = {source.width, source.height,
                   std::vector<unsigned char>(source.pixels.size())};
}

#endif
