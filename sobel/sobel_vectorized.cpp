#include "sobel_common.h"

#include <chrono>
#include <emmintrin.h>
#include <iostream>
#include <omp.h>
#include <string>
#include <vector>

int main(int argc, char **argv)
{
    if (argc < 2)
    {
        std::cerr << "Usage: sobel_vectorized.exe <image.pgm> [csv]\n";
        return 1;
    }

    try
    {
        SobelImage source = readPGM(argv[1]);
        SobelImage destination;
        std::vector<float> pixels(source.pixels.size());
        auto start = std::chrono::high_resolution_clock::now();
        initializeOutput(source, destination);
#pragma omp parallel for schedule(static)
        for (int i = 0; i < static_cast<int>(source.pixels.size()); ++i)
            pixels[i] = source.pixels[i];

#pragma omp parallel for schedule(static)
        for (int y = 1; y < source.height - 1; ++y)
        {
            int x = 1;
            for (; x + 3 < source.width - 1; x += 4)
            {
                int top = (y - 1) * source.width + x;
                int middle = y * source.width + x;
                int bottom = (y + 1) * source.width + x;
                __m128 topLeft = _mm_loadu_ps(&pixels[top - 1]);
                __m128 topRight = _mm_loadu_ps(&pixels[top + 1]);
                __m128 middleLeft = _mm_loadu_ps(&pixels[middle - 1]);
                __m128 middleRight = _mm_loadu_ps(&pixels[middle + 1]);
                __m128 bottomLeft = _mm_loadu_ps(&pixels[bottom - 1]);
                __m128 bottomRight = _mm_loadu_ps(&pixels[bottom + 1]);

                __m128 response = _mm_sub_ps(topRight, topLeft);
                response = _mm_add_ps(
                    response,
                    _mm_mul_ps(_mm_set1_ps(2.0f),
                               _mm_sub_ps(middleRight, middleLeft)));
                response = _mm_add_ps(
                    response, _mm_sub_ps(bottomRight, bottomLeft));
                response = _mm_andnot_ps(_mm_set1_ps(-0.0f), response);
                response = _mm_min_ps(response, _mm_set1_ps(255.0f));

                float results[4];
                _mm_storeu_ps(results, response);
                for (int lane = 0; lane < 4; ++lane)
                    destination.pixels[y * source.width + x + lane] =
                        static_cast<unsigned char>(std::round(results[lane]));
            }
            for (; x < source.width - 1; ++x)
                destination.pixels[y * source.width + x] = sobelPixel(source, x, y);
        }

#pragma omp parallel for schedule(static)
        for (int x = 0; x < source.width; ++x)
        {
            destination.pixels[x] = sobelPixel(source, x, 0);
            destination.pixels[(source.height - 1) * source.width + x] =
                sobelPixel(source, x, source.height - 1);
        }
#pragma omp parallel for schedule(static)
        for (int y = 1; y < source.height - 1; ++y)
        {
            destination.pixels[y * source.width] = sobelPixel(source, 0, y);
            destination.pixels[y * source.width + source.width - 1] =
                sobelPixel(source, source.width - 1, y);
        }
        auto end = std::chrono::high_resolution_clock::now();

        double milliseconds =
            std::chrono::duration<double, std::milli>(end - start).count();
        double throughput =
            static_cast<double>(source.width) * source.height /
            (milliseconds * 1000.0);
        if (argc > 2 && std::string(argv[2]) == "csv")
            std::cout << source.width << "," << source.height
                      << ",sobel,3," << omp_get_max_threads()
                      << "," << milliseconds << "," << throughput << "\n";
        else
            std::cout << "Image      : " << source.width << " x " << source.height
                      << "\nFilter     : Sobel SSE2\nKernel     : 3 x 3"
                      << "\nThreads    : " << omp_get_max_threads()
                      << "\nTime       : " << milliseconds << " ms"
                      << "\nThroughput : " << throughput << " MP/s\n";
        if (argc <= 2 || std::string(argv[2]) != "csv")
            writePGM("sobel/output_sobel_vectorized.pgm", destination);
    }
    catch (const std::exception &error)
    {
        std::cerr << error.what() << "\n";
        return 1;
    }
    return 0;
}
