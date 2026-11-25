@echo off
cd /d "%~dp0"

if not exist results mkdir results

echo Compiling...

g++ -O3 convolution.cpp -o convolution.exe
if errorlevel 1 exit /b 1
g++ -O3 -fopenmp convolution_omp.cpp -o convolution_omp.exe
if errorlevel 1 exit /b 1
g++ -O3 -fopenmp convolution_tiled.cpp -o convolution_tiled.exe
if errorlevel 1 exit /b 1
g++ -O3 -fopenmp convolution_separable.cpp -o convolution_separable.exe
if errorlevel 1 exit /b 1
g++ -O3 -pthread convolution_pthreads.cpp -o convolution_pthreads.exe
if errorlevel 1 exit /b 1
g++ -O3 -msse2 -fopenmp -fopt-info-vec-all convolution_vectorized.cpp -o convolution_vectorized.exe > results\vectorization_report.txt 2>&1
if errorlevel 1 exit /b 1

echo.
echo Running each configuration 5 times and recording mean timings...

echo width,height,filter,kernel,time_ms,mp_s > results\sequential.csv
call :measure "results\sequential.csv" ".\convolution.exe pgm/5.2.08.pgm gaussian 3 csv"
if errorlevel 1 exit /b 1
call :measure "results\sequential.csv" ".\convolution.exe pgm/5.2.08.pgm gaussian 7 csv"
if errorlevel 1 exit /b 1
call :measure "results\sequential.csv" ".\convolution.exe pgm/5.2.08.pgm gaussian 15 csv"
if errorlevel 1 exit /b 1
call :measure "results\sequential.csv" ".\convolution.exe pgm/5.2.08.pgm sobel 3 csv"
if errorlevel 1 exit /b 1

echo width,height,filter,kernel,schedule,threads,time_ms,mp_s > results\openmp.csv
set OMP_NUM_THREADS=1
call :measure "results\openmp.csv" ".\convolution_omp.exe pgm/5.2.08.pgm gaussian 7 static csv"
if errorlevel 1 exit /b 1
call :measure "results\openmp.csv" ".\convolution_omp.exe pgm/5.2.08.pgm gaussian 7 dynamic csv"
if errorlevel 1 exit /b 1
set OMP_NUM_THREADS=2
call :measure "results\openmp.csv" ".\convolution_omp.exe pgm/5.2.08.pgm gaussian 7 static csv"
if errorlevel 1 exit /b 1
call :measure "results\openmp.csv" ".\convolution_omp.exe pgm/5.2.08.pgm gaussian 7 dynamic csv"
if errorlevel 1 exit /b 1
set OMP_NUM_THREADS=4
call :measure "results\openmp.csv" ".\convolution_omp.exe pgm/5.2.08.pgm gaussian 7 static csv"
if errorlevel 1 exit /b 1
call :measure "results\openmp.csv" ".\convolution_omp.exe pgm/5.2.08.pgm gaussian 7 dynamic csv"
if errorlevel 1 exit /b 1
set OMP_NUM_THREADS=8
call :measure "results\openmp.csv" ".\convolution_omp.exe pgm/5.2.08.pgm gaussian 7 static csv"
if errorlevel 1 exit /b 1
call :measure "results\openmp.csv" ".\convolution_omp.exe pgm/5.2.08.pgm gaussian 7 dynamic csv"
if errorlevel 1 exit /b 1

echo width,height,filter,kernel,tile,threads,time_ms,mp_s > results\tiled.csv
set OMP_NUM_THREADS=8
call :measure "results\tiled.csv" ".\convolution_tiled.exe pgm/5.2.08.pgm gaussian 7 8 csv"
if errorlevel 1 exit /b 1
call :measure "results\tiled.csv" ".\convolution_tiled.exe pgm/5.2.08.pgm gaussian 7 16 csv"
if errorlevel 1 exit /b 1
call :measure "results\tiled.csv" ".\convolution_tiled.exe pgm/5.2.08.pgm gaussian 7 32 csv"
if errorlevel 1 exit /b 1
call :measure "results\tiled.csv" ".\convolution_tiled.exe pgm/5.2.08.pgm gaussian 7 64 csv"
if errorlevel 1 exit /b 1
call :measure "results\tiled.csv" ".\convolution_tiled.exe pgm/5.2.08.pgm gaussian 7 128 csv"
if errorlevel 1 exit /b 1

echo width,height,filter,kernel,threads,time_ms,mp_s > results\separable.csv
set OMP_NUM_THREADS=8
call :measure "results\separable.csv" ".\convolution_separable.exe pgm/5.2.08.pgm gaussian 3 csv"
if errorlevel 1 exit /b 1
call :measure "results\separable.csv" ".\convolution_separable.exe pgm/5.2.08.pgm gaussian 7 csv"
if errorlevel 1 exit /b 1
call :measure "results\separable.csv" ".\convolution_separable.exe pgm/5.2.08.pgm gaussian 15 csv"
if errorlevel 1 exit /b 1

echo width,height,filter,kernel,threads,time_ms,mp_s > results\vectorized.csv
set OMP_NUM_THREADS=8
call :measure "results\vectorized.csv" ".\convolution_vectorized.exe pgm/5.2.08.pgm gaussian 3 csv"
if errorlevel 1 exit /b 1
call :measure "results\vectorized.csv" ".\convolution_vectorized.exe pgm/5.2.08.pgm gaussian 7 csv"
if errorlevel 1 exit /b 1
call :measure "results\vectorized.csv" ".\convolution_vectorized.exe pgm/5.2.08.pgm gaussian 15 csv"
if errorlevel 1 exit /b 1
set OMP_NUM_THREADS=1
call :measure "results\vectorized.csv" ".\convolution_vectorized.exe pgm/5.2.08.pgm gaussian 7 csv"
if errorlevel 1 exit /b 1
set OMP_NUM_THREADS=2
call :measure "results\vectorized.csv" ".\convolution_vectorized.exe pgm/5.2.08.pgm gaussian 7 csv"
if errorlevel 1 exit /b 1
set OMP_NUM_THREADS=4
call :measure "results\vectorized.csv" ".\convolution_vectorized.exe pgm/5.2.08.pgm gaussian 7 csv"
if errorlevel 1 exit /b 1

echo width,height,filter,kernel,threads,time_ms,mp_s > results\pthreads.csv
call :measure "results\pthreads.csv" ".\convolution_pthreads.exe pgm/5.2.08.pgm gaussian 7 1 csv"
if errorlevel 1 exit /b 1
call :measure "results\pthreads.csv" ".\convolution_pthreads.exe pgm/5.2.08.pgm gaussian 7 2 csv"
if errorlevel 1 exit /b 1
call :measure "results\pthreads.csv" ".\convolution_pthreads.exe pgm/5.2.08.pgm gaussian 7 4 csv"
if errorlevel 1 exit /b 1
call :measure "results\pthreads.csv" ".\convolution_pthreads.exe pgm/5.2.08.pgm gaussian 7 8 csv"
if errorlevel 1 exit /b 1

echo width,height,filter,kernel,time_ms,mp_s > results\image_size.csv
call :measure "results\image_size.csv" ".\convolution.exe pgm/size_1mp.pgm gaussian 7 csv"
if errorlevel 1 exit /b 1
call :measure "results\image_size.csv" ".\convolution.exe pgm/size_4mp.pgm gaussian 7 csv"
if errorlevel 1 exit /b 1
call :measure "results\image_size.csv" ".\convolution.exe pgm/size_16mp.pgm gaussian 7 csv"
if errorlevel 1 exit /b 1
call :measure "results\image_size.csv" ".\convolution.exe pgm/size_36mp.pgm gaussian 7 csv"
if errorlevel 1 exit /b 1
call :measure "results\image_size.csv" ".\convolution.exe pgm/size_100mp.pgm gaussian 7 csv"
if errorlevel 1 exit /b 1

echo.
echo ==============================
echo Benchmark complete.
echo Mean results saved in results\
echo ==============================

type results\sequential.csv
type results\openmp.csv
type results\tiled.csv
type results\separable.csv
type results\vectorized.csv
type results\pthreads.csv
type results\image_size.csv
goto :eof

:measure
set "BENCH_OUT=%~1"
set "BENCH_COMMAND=%~2"
set "BENCH_RAW=%TEMP%\map_convolution_benchmark_raw.csv"
if exist "%BENCH_RAW%" del /q "%BENCH_RAW%"

for /L %%R in (1,1,5) do (
    %BENCH_COMMAND% >> "%BENCH_RAW%"
    if errorlevel 1 exit /b 1
)

powershell -NoProfile -Command "$culture=[Globalization.CultureInfo]::InvariantCulture; $rows=@(Get-Content -LiteralPath '%BENCH_RAW%'); if($rows.Count -ne 5){Write-Error 'Expected 5 timed results'; exit 1}; $first=$rows[0].Split(','); $timeIndex=$first.Length-2; $sum=0.0; foreach($row in $rows){$sum += [double]::Parse($row.Split(',')[$timeIndex], $culture)}; $mean=$sum/$rows.Count; $meanText=$mean.ToString('F3',$culture); $recordedMean=[double]::Parse($meanText,$culture); $pixels=[double]$first[0]*[double]$first[1]; $mp=$pixels/($recordedMean*1000.0); $prefix=$first[0..($timeIndex-1)] -join ','; $line=$prefix+','+$meanText+','+$mp.ToString('F4',$culture); Add-Content -LiteralPath '%BENCH_OUT%' -Value $line -Encoding ASCII"
if errorlevel 1 exit /b 1
del /q "%BENCH_RAW%"
exit /b 0
