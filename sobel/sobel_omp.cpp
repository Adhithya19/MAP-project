#include "sobel_common.h"

#include <chrono>
#include <iostream>
#include <omp.h>
#include <string>

int main(int argc, char **argv)
{
    if (argc < 3)
    {
        std::cerr << "Usage: sobel_omp.exe <image.pgm> <static|dynamic> [csv]\n";
        return 1;
    }
    std::string schedule = argv[2];
    if (schedule != "static" && schedule != "dynamic")
    {
        std::cerr << "Schedule must be static or dynamic.\n";
        return 1;
    }

    try
    {
        SobelImage source = readPGM(argv[1]);
        SobelImage destination;
        omp_set_schedule(schedule == "static" ? omp_sched_static : omp_sched_dynamic, 1);
        auto start = std::chrono::high_resolution_clock::now();
        initializeOutput(source, destination);
#pragma omp parallel for schedule(runtime)
        for (int y = 0; y < source.height; ++y)
            for (int x = 0; x < source.width; ++x)
                destination.pixels[y * source.width + x] = sobelPixel(source, x, y);
        auto end = std::chrono::high_resolution_clock::now();

        double milliseconds =
            std::chrono::duration<double, std::milli>(end - start).count();
        double throughput =
            static_cast<double>(source.width) * source.height /
            (milliseconds * 1000.0);
        if (argc > 3 && std::string(argv[3]) == "csv")
            std::cout << source.width << "," << source.height
                      << ",sobel,3," << schedule << "," << omp_get_max_threads()
                      << "," << milliseconds << "," << throughput << "\n";
        else
            std::cout << "Image      : " << source.width << " x " << source.height
                      << "\nFilter     : Sobel\nKernel     : 3 x 3"
                      << "\nSchedule   : " << schedule
                      << "\nThreads    : " << omp_get_max_threads()
                      << "\nTime       : " << milliseconds << " ms"
                      << "\nThroughput : " << throughput << " MP/s\n";
        if (argc <= 3 || std::string(argv[3]) != "csv")
            writePGM("sobel/output_sobel_omp.pgm", destination);
    }
    catch (const std::exception &error)
    {
        std::cerr << error.what() << "\n";
        return 1;
    }
    return 0;
}
