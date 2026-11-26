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

vector<float> gaussian1D(int k, float sigma = 1.0f)
{
    vector<float> g(k);
    int r = k / 2;
    float sum = 0;

    for (int i = 0; i < k; i++)
    {
        int x = i - r;
        g[i] = exp(-(x * x) / (2 * sigma * sigma));
        sum += g[i];
    }

    for (float &x : g)
        x /= sum;
    return g;
}

int main(int argc, char **argv)
{
    if (argc < 4)
    {
        cout << "Usage: convolution_separable.exe <image> gaussian <kernel>\n";
        return 1;
    }

    Image src = readPGM(argv[1]);
    int k = stoi(argv[3]);
    int r = k / 2;

    vector<float> g = gaussian1D(k);
    vector<float> temp(src.w * src.h);
    Image dst{src.w, src.h, vector<unsigned char>(src.w * src.h)};

    auto start = chrono::high_resolution_clock::now();

#pragma omp parallel for schedule(static)
    for (int y = 0; y < src.h; y++)
    {
        for (int x = 0; x < src.w; x++)
        {
            float sum = 0;
            for (int i = -r; i <= r; i++)
            {
                int xx = min(max(x + i, 0), src.w - 1);
                sum += src.data[y * src.w + xx] * g[i + r];
            }
            temp[y * src.w + x] = sum;
        }
    }

#pragma omp parallel for schedule(static)
    for (int y = 0; y < src.h; y++)
    {
        for (int x = 0; x < src.w; x++)
        {
            float sum = 0;
            for (int i = -r; i <= r; i++)
            {
                int yy = min(max(y + i, 0), src.h - 1);
                sum += temp[yy * src.w + x] * g[i + r];
            }
            dst.data[y * src.w + x] =
                (unsigned char)min(max((int)round(sum), 0), 255);
        }
    }

    auto end = chrono::high_resolution_clock::now();
    double ms = chrono::duration<double, milli>(end - start).count();
    double mp = (double)src.w * src.h / 1e6;
    double throughput = mp / (ms / 1000.0);

    if (argc > 4 && string(argv[4]) == "csv")
    {
        cout << src.w << "," << src.h << ",gaussian,"
             << k << "," << omp_get_max_threads()
             << "," << ms << "," << throughput << "\n";
    }
    else
    {
        cout << "\nImage      : " << src.w << " x " << src.h;
        cout << "\nFilter     : separable gaussian";
        cout << "\nKernel     : " << k << " x " << k;
        cout << "\nThreads    : " << omp_get_max_threads();
        cout << "\nTime       : " << ms << " ms";
        cout << "\nThroughput : " << throughput << " MP/s\n";
    }

    if (argc <= 4 || string(argv[4]) != "csv")
        writePGM("output_separable.pgm", dst);

    return 0;
}