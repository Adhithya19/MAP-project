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

Image readPGM(string f)
{
    ifstream in(f, ios::binary);
    string m;
    int w, h, maxv;
    in >> m >> w >> h >> maxv;
    in.get();

    Image img{w, h, vector<unsigned char>(w * h)};
    in.read((char *)img.data.data(), w * h);
    return img;
}

void writePGM(string f, const Image &img)
{
    ofstream out(f, ios::binary);
    out << "P5\n"
        << img.w << " " << img.h << "\n255\n";
    out.write((char *)img.data.data(), img.data.size());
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

    // Float image gives compiler clean SIMD data
    vector<float> img(src.w * src.h);

#pragma omp parallel for
    for (int i = 0; i < src.w * src.h; i++)
        img[i] = src.data[i];

#pragma omp parallel for schedule(static)
    for (int y = r; y < src.h - r; y++)
    {

        for (int x = r; x < src.w - r; x++)
        {

            float sum = 0;

            for (int ky = 0; ky < k; ky++)
            {

                const float *a =
                    &img[(y + ky - r) * src.w + x - r];

                const float *b =
                    &kernel[ky * k];

// SIMD inner loop
#pragma omp simd reduction(+ : sum)
                for (int kx = 0; kx < k; kx++)
                    sum += a[kx] * b[kx];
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

    Image src = readPGM(argv[1]);
    int k = stoi(argv[3]);

    Image dst{src.w, src.h,
              vector<unsigned char>(src.w * src.h)};

    vector<float> kernel = gaussianKernel(k);

    auto start = chrono::high_resolution_clock::now();

    convolutionVectorized(src, dst, kernel, k);

    auto end = chrono::high_resolution_clock::now();

    double ms = chrono::duration<double, milli>(end - start).count();

    double mp = (src.w * src.h) / (ms * 1000.0);

    cout << "\nImage      : " << src.w << " x " << src.h;
    cout << "\nFilter     : Gaussian";
    cout << "\nKernel     : " << k << " x " << k;
    cout << "\nThreads    : " << omp_get_max_threads();
    cout << "\nTime       : " << ms << " ms";
    cout << "\nThroughput : " << mp << " MP/s\n";

    writePGM("output_vectorized.pgm", dst);
}