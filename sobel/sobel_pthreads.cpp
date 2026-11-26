#include "sobel_common.h"

#include <chrono>
#include <iostream>
#include <pthread.h>
#include <string>
#include <vector>

struct WorkerArgs
{
    const SobelImage *source;
    SobelImage *destination;
    int firstRow;
    int lastRow;
};

void *processRows(void *rawArgs)
{
    WorkerArgs *args = static_cast<WorkerArgs *>(rawArgs);
    const SobelImage &source = *args->source;
    SobelImage &destination = *args->destination;
    for (int y = args->firstRow; y < args->lastRow; ++y)
        for (int x = 0; x < source.width; ++x)
            destination.pixels[y * source.width + x] = sobelPixel(source, x, y);
    return nullptr;
}

int main(int argc, char **argv)
{
    if (argc < 3)
    {
        std::cerr << "Usage: sobel_pthreads.exe <image.pgm> <threads> [csv]\n";
        return 1;
    }
    int threadCount = 0;
    try
    {
        threadCount = std::stoi(argv[2]);
    }
    catch (const std::exception &)
    {
        std::cerr << "Thread count must be an integer.\n";
        return 1;
    }
    if (threadCount < 1)
    {
        std::cerr << "Thread count must be positive.\n";
        return 1;
    }

    try
    {
        SobelImage source = readPGM(argv[1]);
        SobelImage destination;
        std::vector<pthread_t> threads(threadCount);
        std::vector<WorkerArgs> args(threadCount);
        auto start = std::chrono::high_resolution_clock::now();
        initializeOutput(source, destination);
        int rowsPerThread = source.height / threadCount;
        int created = 0;
        for (int i = 0; i < threadCount; ++i)
        {
            args[i] = {&source, &destination, i * rowsPerThread,
                       i == threadCount - 1 ? source.height : (i + 1) * rowsPerThread};
            if (pthread_create(&threads[i], nullptr, processRows, &args[i]) != 0)
            {
                for (int j = 0; j < created; ++j)
                    pthread_join(threads[j], nullptr);
                std::cerr << "Unable to create Pthreads worker.\n";
                return 1;
            }
            ++created;
        }
        for (int i = 0; i < threadCount; ++i)
        {
            if (pthread_join(threads[i], nullptr) != 0)
            {
                std::cerr << "Unable to join Pthreads worker.\n";
                return 1;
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
                      << ",sobel,3," << threadCount << ","
                      << milliseconds << "," << throughput << "\n";
        else
            std::cout << "Image      : " << source.width << " x " << source.height
                      << "\nFilter     : Sobel\nKernel     : 3 x 3"
                      << "\nThreads    : " << threadCount
                      << "\nTime       : " << milliseconds << " ms"
                      << "\nThroughput : " << throughput << " MP/s\n";
        if (argc <= 3 || std::string(argv[3]) != "csv")
            writePGM("sobel/output_sobel_pthreads.pgm", destination);
    }
    catch (const std::exception &error)
    {
        std::cerr << error.what() << "\n";
        return 1;
    }
    return 0;
}
