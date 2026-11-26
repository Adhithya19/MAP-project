# Tiled convolution cache analysis with WSL `perf stat`

The cache experiment uses the existing tiled Gaussian and Sobel implementations,
the 16 MP (`4000x4000`) PGM input, eight OpenMP threads, tile sizes 8, 16, 32,
64, and 128, and five runs per configuration. It does not modify the benchmark
algorithms or invoke `perf` from the Windows benchmark workflow.

From WSL, run:

```bash
cd /mnt/c/Users/adhit/Desktop/College/sem7/MAP/map_project
python3 perf_cache_benchmark.py
```

The runner compiles the existing tiled sources and measures only the 10 requested
configurations. It uses a `perf` binary that supports the current WSL kernel's
cache events; some WSL installations have a `perf` wrapper that cannot find
matching kernel tools, so the runner checks installed versioned tools as well.
Each measured run uses:

```bash
OMP_NUM_THREADS=8 OMP_DYNAMIC=FALSE perf stat -x, \
  -e cache-references,cache-misses -- <tiled-program> <arguments>
```

Five-run means and standard deviations are written to:

- `results/perf_cache_gaussian.csv`
- `results/perf_cache_sobel.csv`

The raw stdout and `perf stat` stderr for each individual run are retained in
`results/perf_raw/`. Time and throughput in the CSV come from the program's
internal convolution timing; `mean_perf_elapsed_s` separately records
the measured subprocess wall time around `perf stat`. Cache-miss rate is measured misses
divided by measured references for each run, then averaged across the five
runs. No cache values are estimated or hardcoded.

After collecting measurements, generate the two charts from Windows at the
repository root:

```powershell
python plot_perf_cache.py
```

The plots are `charts/perf_cache_gaussian.png` and
`charts/perf_cache_sobel.png`; both are read directly from the measured CSVs.
