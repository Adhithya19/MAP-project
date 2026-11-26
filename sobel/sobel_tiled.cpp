#include "sobel_common.h"

#include <chrono>
#include <iostream>
#include <omp.h>

int main(int argc, char **argv)
{
    if (argc < 3)
    {
        std::cerr << "Usage: sobel_tiled.exe <image.pgm> <tile-size> [csv]\n";
        return 1;
    }
    int tile = 0;
    try
    {
        tile = std::stoi(argv[2]);
    }
    catch (const std::exception &)
    {
        std::cerr << "Tile size must be an integer.\n";
        return 1;
    }
    if (tile <= 0)
    {
        std::cerr << "Tile size must be positive.\n";
        return 1;
    }

    try
    {
        SobelImage source = readPGM(argv[1]);
        SobelImage destination;
        auto start = std::chrono::high_resolution_clock::now();
        initializeOutput(source, destination);
        int tileRows = (source.height + tile - 1) / tile;
#pragma omp parallel for schedule(static)
        for (int tileY = 0; tileY < tileRows; ++tileY)
        {
            int yEnd = std::min((tileY + 1) * tile, source.height);
            for (int tileX = 0; tileX < source.width; tileX += tile)
            {
                int xEnd = std::min(tileX + tile, source.width);
                for (int y = tileY * tile; y < yEnd; ++y)
                    for (int x = tileX; x < xEnd; ++x)
                        destination.pixels[y * source.width + x] =
                            sobelPixel(source, x, y);
            }
        }
        auto end = std::chrono::high_resolution_clock::now();

        double milliseconds =
            std::chrono::duration<double, std::milli>(end - start).count();
        double throughput =
            static_cast<double>(source.width) * source.height /
            (milliseconds * 1000.0);
        if (argc > 3 && std::string(argv[3]) == "csv")
            std::cout << source.width << "," << source.height
                      << ",sobel,3," << tile << "," << omp_get_max_threads()
                      << "," << milliseconds << "," << throughput << "\n";
        else
            std::cout << "Image      : " << source.width << " x " << source.height
                      << "\nFilter     : Sobel\nKernel     : 3 x 3"
                      << "\nTile       : " << tile << " x " << tile
                      << "\nThreads    : " << omp_get_max_threads()
                      << "\nTime       : " << milliseconds << " ms"
                      << "\nThroughput : " << throughput << " MP/s\n";
        if (argc <= 3 || std::string(argv[3]) != "csv")
            writePGM("sobel/output_sobel_tiled.pgm", destination);
    }
    catch (const std::exception &error)
    {
        std::cerr << error.what() << "\n";
        return 1;
    }
    return 0;
}
