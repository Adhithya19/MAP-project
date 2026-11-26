#include <iostream>
#include <fstream>
#include <vector>
#include <cmath>
#include <chrono>
#include <algorithm>
#include <exception>
#include <emmintrin.h>
#include <omp.h>
#include <stdexcept>
using namespace std;

struct Image
{
    int w, h;
    vector<unsigned char> data;
};

Image readPGM(const string &f)
{
    ifstream in(f, ios::binary);
    string magic;
    int w, h, maxv;
    if (!(in >> magic >> w >> h >> maxv) || magic != "P5" || maxv != 255)
        throw runtime_error("Unable to read an 8-bit P5 PGM image: " + f);
    in.get();

    Image img{w, h, vector<unsigned char>(w * h)};
    if (!in.read(reinterpret_cast<char *>(img.data.data()), img.data.size()))
        throw runtime_error("PGM image data is incomplete: " + f);
    return img;
}

void writePGM(const string &f, const Image &img)
{
    ofstream out(f, ios::binary);
    if (!out)
        throw runtime_error("Unable to write output image: " + f);
    out << "P5\n"
        << img.w << " " << img.h << "\n255\n";
    out.write(reinterpret_cast<const char *>(img.data.data()), img.data.size());
    if (!out)
        throw runtime_error("Failed while writing output image: " + f);
}

vector<float> gaussianKernel(int k, float sigma = 1.0f)
{
    vector<float> g(k * k);
    int r = k / 2;
    float sum = 0;

    for (int y = -r; y <= r; y++)
        for (int x = -r; x <= r; x++)
        {
            float v = exp(-(x * x + y * y) / (2 * sigma * sigma));
            g[(y + r) * k + x + r] = v;
            sum += v;
        }

    for (float &v : g)
        v /= sum;
    return g;
}

void convolutionVectorized(const Image &src, Image &dst,
                           const vector<float> &kernel, int k)
{
    int r = k / 2;
    vector<float> img(src.data.size());

#pragma omp parallel for schedule(static)
    for (int i = 0; i < static_cast<int>(src.data.size()); i++)
        img[i] = src.data[i];

#pragma omp parallel for schedule(static)
    for (int y = r; y < src.h - r; y++)
    {
        int x = r;
        for (; x + 3 < src.w - r; x += 4)
        {
            __m128 sums = _mm_setzero_ps();
            for (int ky = 0; ky < k; ky++)
            {
                int row = (y + ky - r) * src.w + x - r;
                int kernelRow = ky * k;
                for (int kx = 0; kx < k; kx++)
                {
                    __m128 pixels = _mm_loadu_ps(&img[row + kx]);
                    __m128 weight = _mm_set1_ps(kernel[kernelRow + kx]);
                    sums = _mm_add_ps(sums, _mm_mul_ps(pixels, weight));
                }
            }

            float results[4];
            _mm_storeu_ps(results, sums);
            for (int lane = 0; lane < 4; lane++)
                dst.data[y * src.w + x + lane] =
                    (unsigned char)min(max((int)round(results[lane]), 0), 255);
        }

        for (; x < src.w - r; x++)
        {
            float sum = 0;
            for (int ky = 0; ky < k; ky++)
            {
                int row = (y + ky - r) * src.w + x - r;
                int kernelRow = ky * k;
                for (int kx = 0; kx < k; kx++)
                    sum += img[row + kx] * kernel[kernelRow + kx];
            }

            dst.data[y * src.w + x] =
                (unsigned char)min(max((int)round(sum), 0), 255);
        }
    }

    // Borders
    for (int y = 0; y < src.h; y++)
        for (int x = 0; x < src.w; x++)
        {

            if (y >= r && y < src.h - r &&
                x >= r && x < src.w - r)
                continue;

            float sum = 0;

            for (int ky = -r; ky <= r; ky++)
            {
                int yy = min(max(y + ky, 0), src.h - 1);

                for (int kx = -r; kx <= r; kx++)
                {
                    int xx = min(max(x + kx, 0), src.w - 1);

                    sum += img[yy * src.w + xx] *
                           kernel[(ky + r) * k + kx + r];
                }
            }

            dst.data[y * src.w + x] =
                (unsigned char)min(max((int)round(sum), 0), 255);
        }
}

int main(int argc, char **argv)
{
    if (argc < 4)
    {
        cout << "Usage: convolution_vectorized.exe <image> gaussian <kernel>\n";
        return 1;
    }

    if (string(argv[2]) != "gaussian")
    {
        cerr << "Only the gaussian filter is supported.\n";
        return 1;
    }

    int k;
    try
    {
        k = stoi(argv[3]);
    }
    catch (const exception &)
    {
        cerr << "Kernel size must be an odd integer.\n";
        return 1;
    }

    if (k < 1 || k % 2 == 0)
    {
        cerr << "Kernel size must be a positive odd integer.\n";
        return 1;
    }

    try
    {
        Image src = readPGM(argv[1]);
        Image dst{src.w, src.h, vector<unsigned char>(src.w * src.h)};
        vector<float> kernel = gaussianKernel(k);

        auto start = chrono::high_resolution_clock::now();
        convolutionVectorized(src, dst, kernel, k);
        auto end = chrono::high_resolution_clock::now();

        double ms = chrono::duration<double, milli>(end - start).count();
        double mp = (static_cast<double>(src.w) * src.h) / (ms * 1000.0);

        if (argc > 4 && string(argv[4]) == "csv")
        {
            cout << src.w << "," << src.h << ",gaussian," << k << ","
                 << omp_get_max_threads() << "," << ms << "," << mp << "\n";
        }
        else
        {
            cout << "\nImage      : " << src.w << " x " << src.h;
            cout << "\nFilter     : Gaussian";
            cout << "\nKernel     : " << k << " x " << k;
            cout << "\nThreads    : " << omp_get_max_threads();
            cout << "\nTime       : " << ms << " ms";
            cout << "\nThroughput : " << mp << " MP/s\n";
        }

        if (argc <= 4 || string(argv[4]) != "csv")
            writePGM("output_vectorized.pgm", dst);
    }
    catch (const exception &e)
    {
        cerr << e.what() << "\n";
        return 1;
    }
}