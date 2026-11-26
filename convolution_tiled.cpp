#include <iostream>
#include <fstream>
#include <vector>
#include <cmath>
#include <chrono>
#include <algorithm>
#include <omp.h>

using namespace std;

struct Image
{
    int w, h;
    vector<unsigned char> data;
};

Image readPGM(const string &file)
{
    ifstream f(file, ios::binary);
    string magic;
    int w, h, maxval;

    f >> magic >> w >> h >> maxval;
    f.get();

    Image img{w, h, vector<unsigned char>(w * h)};
    f.read((char *)img.data.data(), w * h);

    return img;
}

void writePGM(const string &file, const Image &img)
{
    ofstream f(file, ios::binary);

    f << "P5\n"
      << img.w << " " << img.h << "\n"
      << "255\n";

    f.write((char *)img.data.data(), img.data.size());
}

int clamp(int x, int lo, int hi)
{
    return max(lo, min(x, hi));
}

vector<float> gaussianKernel(int k)
{
    vector<float> kernel(k * k);
    float sigma = 1.0f;
    float sum = 0.0f;
    int r = k / 2;

    for (int y = -r; y <= r; y++)
    {
        for (int x = -r; x <= r; x++)
        {
            float v = exp(-(x * x + y * y) /
                          (2 * sigma * sigma));

            kernel[(y + r) * k + (x + r)] = v;
            sum += v;
        }
    }

    for (float &v : kernel)
        v /= sum;

    return kernel;
}

void tiledConvolution(const Image &src, Image &dst,
                      const vector<float> &kernel,
                      int k, int tile)
{
    int r = k / 2;

    dst = {src.w, src.h,
           vector<unsigned char>(src.w * src.h)};

    int tilesY = (src.h + tile - 1) / tile;

#pragma omp parallel for schedule(static)
    for (int ty = 0; ty < tilesY; ty++)
    {
        int y0 = ty * tile;
        int y1 = min(y0 + tile, src.h);

        for (int x0 = 0; x0 < src.w; x0 += tile)
        {
            int x1 = min(x0 + tile, src.w);

            for (int y = y0; y < y1; y++)
            {
                for (int x = x0; x < x1; x++)
                {
                    float sum = 0;

                    for (int ky = -r; ky <= r; ky++)
                    {
                        int yy = clamp(y + ky, 0, src.h - 1);

                        for (int kx = -r; kx <= r; kx++)
                        {
                            int xx = clamp(x + kx, 0, src.w - 1);

                            sum += src.data[yy * src.w + xx] *
                                   kernel[(ky + r) * k + (kx + r)];
                        }
                    }

                    dst.data[y * src.w + x] =
                        (unsigned char)clamp(
                            (int)round(sum), 0, 255);
                }
            }
        }
    }
}

int main(int argc, char *argv[])
{
    if (argc < 5)
    {
        cout << "Usage: convolution_tiled.exe "
             << "<image.pgm> <filter> <kernel> <tile>\n";
        return 1;
    }

    string file = argv[1];
    string filter = argv[2];
    int k = stoi(argv[3]);
    int tile = stoi(argv[4]);

    Image src = readPGM(file);
    Image dst;

    auto start = chrono::high_resolution_clock::now();

    if (filter == "gaussian")
        tiledConvolution(src, dst, gaussianKernel(k), k, tile);
    else
    {
        cout << "Only gaussian is supported\n";
        return 1;
    }

    auto end = chrono::high_resolution_clock::now();

    double ms = chrono::duration<double, milli>(end - start).count();
    double pixels = (double)src.w * src.h;
    double mp = pixels / 1e6;
    double throughput = mp / (ms / 1000.0);

    if (argc > 5 && string(argv[5]) == "csv")
    {
        cout << src.w << "," << src.h << ","
             << filter << "," << k << ","
             << tile << "," << omp_get_max_threads()
             << "," << ms << "," << throughput << "\n";
    }
    else
    {
        cout << "\nImage      : " << src.w << " x " << src.h << "\n";
        cout << "Filter     : " << filter << "\n";
        cout << "Kernel     : " << k << " x " << k << "\n";
        cout << "Tile       : " << tile << " x " << tile << "\n";
        cout << "Threads    : " << omp_get_max_threads() << "\n";
        cout << "Time       : " << ms << " ms\n";
        cout << "Throughput : " << throughput << " MP/s\n";
    }

    if (argc <= 5 || string(argv[5]) != "csv")
        writePGM("output_tiled.pgm", dst);

    return 0;
}