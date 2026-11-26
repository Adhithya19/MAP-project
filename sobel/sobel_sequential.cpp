#include "sobel_common.h"

#include <chrono>
#include <iostream>

int main(int argc, char **argv)
{
    if (argc < 2)
    {
        std::cerr << "Usage: sobel_sequential.exe <image.pgm> [csv]\n";
        return 1;
    }

    try
    {
        SobelImage source = readPGM(argv[1]);
        SobelImage destination;
        auto start = std::chrono::high_resolution_clock::now();
        initializeOutput(source, destination);
        for (int y = 0; y < source.height; ++y)
            for (int x = 0; x < source.width; ++x)
                destination.pixels[y * source.width + x] = sobelPixel(source, x, y);
        auto end = std::chrono::high_resolution_clock::now();

        double milliseconds =
            std::chrono::duration<double, std::milli>(end - start).count();
        double throughput =
            static_cast<double>(source.width) * source.height /
            (milliseconds * 1000.0);
        if (argc > 2 && std::string(argv[2]) == "csv")
            std::cout << source.width << "," << source.height
                      << ",sobel,3," << milliseconds << "," << throughput << "\n";
        else
            std::cout << "Image      : " << source.width << " x " << source.height
                      << "\nFilter     : Sobel\nKernel     : 3 x 3"
                      << "\nTime       : " << milliseconds << " ms"
                      << "\nThroughput : " << throughput << " MP/s\n";
        if (argc <= 2 || std::string(argv[2]) != "csv")
            writePGM("sobel/output_sobel_sequential.pgm", destination);
    }
    catch (const std::exception &error)
    {
        std::cerr << error.what() << "\n";
        return 1;
    }
    return 0;
}
