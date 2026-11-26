#include <iostream>
#include <fstream>
#include <vector>
#include <cmath>
#include <chrono>
#include <algorithm>
#include <pthread.h>
using namespace std;

struct Image
{
    int w, h;
    vector<unsigned char> data;
};

struct Args
{
    Image *src, *dst;
    vector<float> *kernel;
    int k, start, end;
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

void *worker(void *arg)
{
    Args *a = (Args *)arg;

    Image &src = *a->src;
    Image &dst = *a->dst;
    vector<float> &kernel = *a->kernel;

    int r = a->k / 2;

    for (int y = a->start; y < a->end; y++)
    {
        for (int x = 0; x < src.w; x++)
        {

            float sum = 0;

            for (int ky = -r; ky <= r; ky++)
            {
                int yy = min(max(y + ky, 0), src.h - 1);

                for (int kx = -r; kx <= r; kx++)
                {
                    int xx = min(max(x + kx, 0), src.w - 1);

                    sum += src.data[yy * src.w + xx] *
                           kernel[(ky + r) * a->k + kx + r];
                }
            }

            dst.data[y * src.w + x] =
                (unsigned char)min(max((int)round(sum), 0), 255);
        }
    }

    return NULL;
}

void convolutionPthreads(Image &src, Image &dst,
                         vector<float> &kernel, int k, int threads)
{

    vector<pthread_t> t(threads);
    vector<Args> args(threads);

    int rows = src.h / threads;

    for (int i = 0; i < threads; i++)
    {

        args[i] = {&src, &dst, &kernel, k,
                   i * rows,
                   (i == threads - 1) ? src.h : (i + 1) * rows};

        pthread_create(&t[i], NULL, worker, &args[i]);
    }

    for (int i = 0; i < threads; i++)
        pthread_join(t[i], NULL);
}
int main(int argc, char **argv)
{
    if (argc < 4)
    {
        cout << "Usage: convolution_pthreads.exe <image> gaussian <kernel> [threads]\n";
        return 1;
    }

    Image src = readPGM(argv[1]);
    int k = stoi(argv[3]);
    int threads = (argc >= 5) ? stoi(argv[4]) : 8;

    Image dst{src.w, src.h,
              vector<unsigned char>(src.w * src.h)};

    vector<float> kernel = gaussianKernel(k);

    auto start = chrono::high_resolution_clock::now();

    convolutionPthreads(src, dst, kernel, k, threads);

    auto end = chrono::high_resolution_clock::now();

    double ms = chrono::duration<double, milli>(end - start).count();
    double mp = (src.w * src.h) / 1e6;
    double throughput = mp / (ms / 1000.0);

    if (argc > 5 && string(argv[5]) == "csv")
    {
        cout << src.w << "," << src.h << ",gaussian,"
             << k << "," << threads << ","
             << ms << "," << throughput << "\n";
    }
    else
    {
        cout << "\nImage      : " << src.w << " x " << src.h;
        cout << "\nFilter     : Gaussian";
        cout << "\nKernel     : " << k << " x " << k;
        cout << "\nThreads    : " << threads;
        cout << "\nTime       : " << ms << " ms";
        cout << "\nThroughput : " << throughput << " MP/s\n";
    }

    if (argc <= 5 || string(argv[5]) != "csv")
        writePGM("output_pthreads.pgm", dst);

    return 0;
}