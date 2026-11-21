@echo off
cd /d "%~dp0"

if not exist results mkdir results

echo Compiling...

g++ -O3 convolution.cpp -o convolution.exe
g++ -O3 -fopenmp convolution_omp.cpp -o convolution_omp.exe
g++ -O3 -fopenmp convolution_tiled.cpp -o convolution_tiled.exe
g++ -O3 -fopenmp convolution_separable.cpp -o convolution_separable.exe
g++ -O3 -pthread convolution_pthreads.cpp -o convolution_pthreads.exe

echo.
echo Running benchmarks...

echo width,height,filter,kernel,time_ms,mp_s > results\sequential.csv
.\convolution.exe pgm/5.2.08.pgm gaussian 3 csv >> results\sequential.csv
.\convolution.exe pgm/5.2.08.pgm gaussian 7 csv >> results\sequential.csv
.\convolution.exe pgm/5.2.08.pgm gaussian 15 csv >> results\sequential.csv
.\convolution.exe pgm/5.2.08.pgm sobel 3 csv >> results\sequential.csv

echo width,height,filter,kernel,schedule,threads,time_ms,mp_s > results\openmp.csv

set OMP_NUM_THREADS=1
.\convolution_omp.exe pgm/5.2.08.pgm gaussian 7 static csv >> results\openmp.csv
.\convolution_omp.exe pgm/5.2.08.pgm gaussian 7 dynamic csv >> results\openmp.csv

set OMP_NUM_THREADS=2
.\convolution_omp.exe pgm/5.2.08.pgm gaussian 7 static csv >> results\openmp.csv
.\convolution_omp.exe pgm/5.2.08.pgm gaussian 7 dynamic csv >> results\openmp.csv

set OMP_NUM_THREADS=4
.\convolution_omp.exe pgm/5.2.08.pgm gaussian 7 static csv >> results\openmp.csv
.\convolution_omp.exe pgm/5.2.08.pgm gaussian 7 dynamic csv >> results\openmp.csv

set OMP_NUM_THREADS=8
.\convolution_omp.exe pgm/5.2.08.pgm gaussian 7 static csv >> results\openmp.csv
.\convolution_omp.exe pgm/5.2.08.pgm gaussian 7 dynamic csv >> results\openmp.csv

echo width,height,filter,kernel,tile,threads,time_ms,mp_s > results\tiled.csv

set OMP_NUM_THREADS=8
.\convolution_tiled.exe pgm/5.2.08.pgm gaussian 7 8 csv >> results\tiled.csv
.\convolution_tiled.exe pgm/5.2.08.pgm gaussian 7 16 csv >> results\tiled.csv
.\convolution_tiled.exe pgm/5.2.08.pgm gaussian 7 32 csv >> results\tiled.csv
.\convolution_tiled.exe pgm/5.2.08.pgm gaussian 7 64 csv >> results\tiled.csv
.\convolution_tiled.exe pgm/5.2.08.pgm gaussian 7 128 csv >> results\tiled.csv

echo width,height,filter,kernel,threads,time_ms,mp_s > results\separable.csv

set OMP_NUM_THREADS=8
.\convolution_separable.exe pgm/5.2.08.pgm gaussian 3 csv >> results\separable.csv
.\convolution_separable.exe pgm/5.2.08.pgm gaussian 7 csv >> results\separable.csv
.\convolution_separable.exe pgm/5.2.08.pgm gaussian 15 csv >> results\separable.csv

echo width,height,filter,kernel,threads,time_ms,mp_s > results\pthreads.csv

.\convolution_pthreads.exe pgm/5.2.08.pgm gaussian 7 1 csv >> results\pthreads.csv
.\convolution_pthreads.exe pgm/5.2.08.pgm gaussian 7 2 csv >> results\pthreads.csv
.\convolution_pthreads.exe pgm/5.2.08.pgm gaussian 7 4 csv >> results\pthreads.csv
.\convolution_pthreads.exe pgm/5.2.08.pgm gaussian 7 8 csv >> results\pthreads.csv

echo width,height,filter,kernel,time_ms,mp_s > results\image_size.csv

.\convolution.exe pgm/5.1.09.pgm gaussian 7 csv >> results\image_size.csv
.\convolution.exe pgm/5.2.08.pgm gaussian 7 csv >> results\image_size.csv
.\convolution.exe pgm/5.3.01.pgm gaussian 7 csv >> results\image_size.csv

echo.
echo ==============================
echo Benchmark complete.
echo Results saved in results\
echo ==============================

type results\sequential.csv
type results\openmp.csv
type results\tiled.csv
type results\separable.csv
type results\pthreads.csv
type results\image_size.csv