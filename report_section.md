# Multicore 2D Convolution: Experimental Results

## Method

The implementations were benchmarked on an Intel Core i5-11400H (6 cores, 12
logical processors) using MinGW GCC 6.3.0 with `-O3`; the vectorized executable
was built with SSE2 and OpenMP enabled. Each benchmark configuration was run
five times. The CSV `time_ms` field contains the arithmetic mean of the five
internal execution times, and `mp_s` is calculated from that recorded mean.
Compilation and image loading are outside the executable's timed region.
Individual samples and standard deviations are not retained.

The size-scaling inputs are grayscale PGM images resized from
`images/5.3.01.tiff` using Lanczos resampling. Their square dimensions are
1000, 2000, 4000, 6000, and 10000 pixels per side, corresponding to 1, 4, 16,
36, and 100 megapixels. The size experiment uses the sequential Gaussian 7×7
configuration. The other algorithm comparisons use the existing 512×512
`pgm/5.2.08.pgm` image.

## Image-size results

| Image size | Dimensions | Mean time (ms) | Throughput (MP/s) |
|---:|---:|---:|---:|
| 1 MP | 1000×1000 | 84.440 | 11.8427 |
| 4 MP | 2000×2000 | 316.489 | 12.6387 |
| 16 MP | 4000×4000 | 1306.732 | 12.2443 |
| 36 MP | 6000×6000 | 2807.854 | 12.8212 |
| 100 MP | 10000×10000 | 7833.142 | 12.7663 |

Throughput remains in the range of approximately 11.8–12.8 MP/s over the
tested sizes. Runtime rises roughly in proportion to the number of pixels,
from 84 ms at 1 MP to 7.83 seconds at 100 MP. The plotted data is in
`results/image_size.csv`; the corresponding figure is
`charts/image_size_vs_mps.png`.

## Algorithm comparison

The following are five-run means for a 7×7 Gaussian on the 512×512 reference
image:

| Implementation / configuration | Mean time (ms) | Throughput (MP/s) |
|---|---:|---:|
| Sequential | 19.768 | 13.2610 |
| OpenMP static, 8 threads | 8.530 | 30.7320 |
| OpenMP dynamic, 8 threads | 5.903 | 44.4086 |
| Tiled, 64×64 tile, 8 threads | 6.220 | 42.1453 |
| Separable, 8 threads | 3.380 | 77.5574 |
| Vectorized SSE2, 8 threads | 8.303 | 31.5722 |
| Pthreads, 8 threads | 6.995 | 37.4759 |

The separable implementation has the highest throughput in this measurement,
consistent with reducing the Gaussian work from a two-dimensional kernel to
two one-dimensional passes. The SSE2 implementation remains integrated as a
four-pixel vector path with OpenMP row parallelism; its prior correctness
check found a maximum output difference of one gray level against the
sequential implementation.

## Chart and evidence check

The image-size and kernel-size throughput charts, OpenMP schedule comparison,
thread speedup chart, tiled throughput chart, and overall comparison are
generated from the result CSVs by `plot_results.py`. The image-size chart now
labels its horizontal axis in megapixels.

`charts/cache_miss_vs_tile.png` exists, but its plotted cache-miss percentages
are hardcoded in `plot_results.py`; they were not collected during this run.
This Windows environment does not provide `perf`, so that figure cannot be
validated as a fresh `perf stat` result here. Treat it as prior data until the
tile-size experiment is repeated under Linux/WSL with `perf stat` and the
measurements are recorded.

## Summary

The five-run measurements show near-constant sequential throughput over the
tested image sizes and a clear benefit from the separable Gaussian method for
the 7×7 comparison. All timing values are machine- and load-dependent and
should be interpreted as results from this test system, not universal
performance guarantees. The five individual timings are not included in the
CSVs, so variation between repetitions cannot be reported.
