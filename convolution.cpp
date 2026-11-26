/*This version does only the sequential baseline:

- Sobel 3×3
- Gaussian 3×3 / 7×7 / 15×15
- Nearest-edge border handling
- Measures convolution time
- Prints MP/s
- Saves result*/

#include <iostream>
#include <fstream>
#include <vector>
#include <cmath>
#include <chrono>
#include <algorithm>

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
            float v = exp(-(x * x + y * y) / (2 * sigma * sigma));
            kernel[(y + r) * k + (x + r)] = v;
            sum += v;
        }
    }

    for (float &v : kernel)
        v /= sum;

    return kernel;
}

void convolution(const Image &src, Image &dst,
                 const vector<float> &kernel, int k)
{

    int r = k / 2;

    dst = {src.w, src.h, vector<unsigned char>(src.w * src.h)};

    for (int y = 0; y < src.h; y++)
    {
        for (int x = 0; x < src.w; x++)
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
                (unsigned char)clamp((int)round(sum), 0, 255);
        }
    }
}

void sobel(const Image &src, Image &dst)
{

    float kernel[9] = {
        -1, 0, 1,
        -2, 0, 2,
        -1, 0, 1};

    dst = {src.w, src.h, vector<unsigned char>(src.w * src.h)};

    for (int y = 0; y < src.h; y++)
    {
        for (int x = 0; x < src.w; x++)
        {

            float sum = 0;

            for (int ky = -1; ky <= 1; ky++)
            {
                int yy = clamp(y + ky, 0, src.h - 1);

                for (int kx = -1; kx <= 1; kx++)
                {
                    int xx = clamp(x + kx, 0, src.w - 1);

                    sum += src.data[yy * src.w + xx] *
                           kernel[(ky + 1) * 3 + (kx + 1)];
                }
            }

            dst.data[y * src.w + x] =
                (unsigned char)clamp((int)round(abs(sum)), 0, 255);
        }
    }
}

int main(int argc, char *argv[])
{
    if (argc < 4)
    {
        cout << "Usage: convolution.exe <image.pgm> <filter> <kernel>\n";
        cout << "Example: convolution.exe images.pgm gaussian 7\n";
        cout << "Example: convolution.exe images.pgm sobel 3\n";
        return 1;
    }

    string file = argv[1];
    string filter = argv[2];
    int k = stoi(argv[3]);

    Image src = readPGM(file);
    Image dst;

    auto start = chrono::high_resolution_clock::now();

    if (filter == "gaussian")
        convolution(src, dst, gaussianKernel(k), k);
    else if (filter == "sobel")
        sobel(src, dst);
    else
    {
        cout << "Unknown filter\n";
        return 1;
    }

    auto end = chrono::high_resolution_clock::now();

    double ms = chrono::duration<double, milli>(end - start).count();
    double pixels = (double)src.w * src.h;
    double mp = pixels / 1e6;
    double throughput = mp / (ms / 1000.0);

    if (argc > 4 && string(argv[4]) == "csv")
    {
        cout << src.w << "," << src.h << ","
             << filter << "," << k << ","
             << ms << "," << throughput << "\n";
    }
    else
    {
        cout << "Image      : " << src.w << " x " << src.h << "\n";
        cout << "Filter     : " << filter << "\n";
        cout << "Kernel     : " << k << " x " << k << "\n";
        cout << "Time       : " << ms << " ms\n";
        cout << "Throughput : " << throughput << " MP/s\n";
    }

    if (argc <= 4 || string(argv[4]) != "csv")
        writePGM("output.pgm", dst);

    return 0;
}