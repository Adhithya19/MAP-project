@echo off
setlocal
cd /d "%~dp0"

if not exist results mkdir results
if not exist results\sobel mkdir results\sobel
set "MAP_CONV_BUILD=%TEMP%\map_convolution_build"
if not exist "%MAP_CONV_BUILD%" mkdir "%MAP_CONV_BUILD%"

echo Compiling convolution implementations...
g++ -O3 convolution.cpp -o "%MAP_CONV_BUILD%\convolution.exe"
if errorlevel 1 exit /b 1
g++ -O3 -fopenmp convolution_omp.cpp -o "%MAP_CONV_BUILD%\convolution_omp.exe"
if errorlevel 1 exit /b 1
g++ -O3 -fopenmp convolution_tiled.cpp -o "%MAP_CONV_BUILD%\convolution_tiled.exe"
if errorlevel 1 exit /b 1
g++ -O3 -fopenmp convolution_separable.cpp -o "%MAP_CONV_BUILD%\convolution_separable.exe"
if errorlevel 1 exit /b 1
g++ -O3 -pthread convolution_pthreads.cpp -o "%MAP_CONV_BUILD%\convolution_pthreads.exe"
if errorlevel 1 exit /b 1
g++ -O3 -msse2 -fopenmp -fopt-info-vec-all convolution_vectorized.cpp -o "%MAP_CONV_BUILD%\convolution_vectorized.exe" > results\vectorization_report.txt 2>&1
if errorlevel 1 exit /b 1

g++ -O3 sobel\sobel_sequential.cpp -o "%MAP_CONV_BUILD%\sobel_sequential.exe"
if errorlevel 1 exit /b 1
g++ -O3 -fopenmp sobel\sobel_omp.cpp -o "%MAP_CONV_BUILD%\sobel_omp.exe"
if errorlevel 1 exit /b 1
g++ -O3 -fopenmp sobel\sobel_tiled.cpp -o "%MAP_CONV_BUILD%\sobel_tiled.exe"
if errorlevel 1 exit /b 1
g++ -O3 -pthread sobel\sobel_pthreads.cpp -o "%MAP_CONV_BUILD%\sobel_pthreads.exe"
if errorlevel 1 exit /b 1
g++ -O3 -msse2 -fopenmp -fopt-info-vec-all sobel\sobel_vectorized.cpp -o "%MAP_CONV_BUILD%\sobel_vectorized.exe" > results\sobel\vectorization_report.txt 2>&1
if errorlevel 1 exit /b 1

echo.
echo Running correctness checks and 5-run benchmarks...
python benchmark_suite.py
if errorlevel 1 exit /b 1

echo.
echo Benchmark complete. Mean, standard deviation, and MP/s are in results\.
exit /b 0
