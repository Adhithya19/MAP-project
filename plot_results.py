from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
CHARTS = ROOT / "charts" / "gaussian"
REFERENCE_SIZE_MP = 16
CHARTS.mkdir(parents=True, exist_ok=True)


def read_csv(name):
    frame = pd.read_csv(RESULTS / name)
    frame.columns = frame.columns.str.strip()
    frame["image_mp"] = frame["width"] * frame["height"] / 1e6
    return frame


def rows_at_size(frame, size_mp):
    return frame[frame["image_mp"].round().astype(int) == size_mp]


def only_row(frame, description):
    if len(frame) != 1:
        raise ValueError(f"Expected one row for {description}, found {len(frame)}")
    return frame.iloc[0]


sequential = read_csv("sequential.csv")
openmp = read_csv("openmp.csv")
tiled = read_csv("tiled.csv")
separable = read_csv("separable.csv")
vectorized = read_csv("vectorized.csv")
pthreads = read_csv("pthreads.csv")

gaussian_sequential = sequential[sequential["filter"] == "gaussian"]
gaussian_sizes = gaussian_sequential[
    gaussian_sequential["kernel"] == 3
].sort_values("image_mp")

plt.figure()
plt.plot(gaussian_sizes["image_mp"], gaussian_sizes["mp_s"], marker="o")
plt.xlabel("Image Size (MP)")
plt.ylabel("Throughput (MP/s)")
plt.title("Sequential Gaussian 3x3: Image Size vs Throughput")
plt.xticks(gaussian_sizes["image_mp"])
plt.grid(True)
plt.tight_layout()
plt.savefig(CHARTS / "image_size_vs_mps.png", dpi=300)
plt.close()


one_mp_sequential = gaussian_sequential[
    gaussian_sequential["image_mp"].round().astype(int) == 1
].sort_values("kernel")
one_mp_separable = separable[
    (separable["image_mp"].round().astype(int) == 1)
].sort_values("kernel")
one_mp_vectorized = vectorized[
    (vectorized["image_mp"].round().astype(int) == 1)
    & (vectorized["threads"] == 8)
].sort_values("kernel")

plt.figure()
plt.plot(
    one_mp_sequential["kernel"],
    one_mp_sequential["mp_s"],
    marker="o",
    label="Sequential",
)
plt.plot(
    one_mp_separable["kernel"],
    one_mp_separable["mp_s"],
    marker="o",
    label="Separable",
)
plt.plot(
    one_mp_vectorized["kernel"],
    one_mp_vectorized["mp_s"],
    marker="o",
    label="OpenMP + SSE2 (8 threads)",
)
plt.xlabel("Kernel Size")
plt.ylabel("Throughput (MP/s)")
plt.title("Gaussian Convolution: Throughput by Kernel Size (1 MP)")
plt.xticks([3, 7, 15])
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig(CHARTS / "kernel_size_vs_mps.png", dpi=300)
plt.close()


openmp_reference = rows_at_size(openmp, REFERENCE_SIZE_MP)
vectorized_reference = rows_at_size(vectorized, REFERENCE_SIZE_MP)
plt.figure()
for schedule in ("static", "dynamic"):
    data = openmp_reference[
        openmp_reference["schedule"] == schedule
    ].sort_values("threads")
    plt.plot(
        data["threads"],
        data["mp_s"],
        marker="o",
        label=schedule.capitalize(),
    )
simd_data = vectorized_reference.sort_values("threads")
plt.plot(
    simd_data["threads"],
    simd_data["mp_s"],
    marker="o",
    label="OpenMP + SSE2",
)
plt.xlabel("Threads")
plt.ylabel("Throughput (MP/s)")
plt.title(f"OpenMP Scheduling and SIMD Throughput ({REFERENCE_SIZE_MP} MP, Gaussian 3x3)")
plt.xticks([1, 2, 4, 8])
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig(CHARTS / "openmp_static_dynamic.png", dpi=300)
plt.close()


baseline_time = only_row(
    rows_at_size(gaussian_sizes, REFERENCE_SIZE_MP),
    "sequential Gaussian 3x3 baseline",
)["time_ms"]
plt.figure()
for schedule in ("static", "dynamic"):
    data = openmp_reference[
        openmp_reference["schedule"] == schedule
    ].sort_values("threads")
    plt.plot(
        data["threads"],
        baseline_time / data["time_ms"],
        marker="o",
        label=f"OpenMP {schedule.capitalize()}",
    )
plt.plot(
    simd_data["threads"],
    baseline_time / simd_data["time_ms"],
    marker="o",
    label="OpenMP + SSE2",
)
pthread_data = rows_at_size(pthreads, REFERENCE_SIZE_MP).sort_values("threads")
plt.plot(
    pthread_data["threads"],
    baseline_time / pthread_data["time_ms"],
    marker="o",
    label="Pthreads",
)
plt.xlabel("Threads")
plt.ylabel("Speedup")
plt.title("Speedup vs Number of Threads (Gaussian 3x3, 16 MP)")
plt.xticks([1, 2, 4, 8])
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig(CHARTS / "speedup_vs_threads.png", dpi=300)
plt.close()


tiled_reference = rows_at_size(tiled, REFERENCE_SIZE_MP).sort_values("tile")
plt.figure()
plt.plot(tiled_reference["tile"], tiled_reference["mp_s"], marker="o")
plt.xlabel("Tile Size")
plt.ylabel("Throughput (MP/s)")
plt.title(f"Tiled Gaussian 3x3: Tile Size vs Throughput ({REFERENCE_SIZE_MP} MP)")
plt.xticks([8, 16, 32, 64, 128])
plt.grid(True)
plt.tight_layout()
plt.savefig(CHARTS / "tile_size_vs_mps.png", dpi=300)
plt.close()


sequential_rate = only_row(
    rows_at_size(gaussian_sizes, REFERENCE_SIZE_MP),
    "sequential Gaussian 3x3 comparison",
)["mp_s"]
static_rate = only_row(
    openmp_reference[
        (openmp_reference["schedule"] == "static")
        & (openmp_reference["threads"] == 8)
    ],
    "8-thread static OpenMP",
)["mp_s"]
dynamic_rate = only_row(
    openmp_reference[
        (openmp_reference["schedule"] == "dynamic")
        & (openmp_reference["threads"] == 8)
    ],
    "8-thread dynamic OpenMP",
)["mp_s"]
simd_rate = only_row(
    vectorized_reference[vectorized_reference["threads"] == 8],
    "8-thread SSE2",
)["mp_s"]
tiled_rate = only_row(
    tiled_reference[tiled_reference["tile"] == 128],
    "128-pixel tile",
)["mp_s"]
pthread_rate = only_row(
    pthread_data[pthread_data["threads"] == 8],
    "8-thread Pthreads",
)["mp_s"]
separable_rate = only_row(
    rows_at_size(separable, REFERENCE_SIZE_MP)[
        rows_at_size(separable, REFERENCE_SIZE_MP)["kernel"] == 3
    ],
    "separable Gaussian 3x3",
)["mp_s"]

methods = [
    "Sequential",
    "OpenMP Static",
    "OpenMP Dynamic",
    "OpenMP + SSE2",
    "Tiled 128",
    "Pthreads",
    "Separable",
]
rates = [
    sequential_rate,
    static_rate,
    dynamic_rate,
    simd_rate,
    tiled_rate,
    pthread_rate,
    separable_rate,
]
plt.figure()
plt.bar(methods, rates)
plt.xlabel("Implementation (parallel methods use 8 threads)")
plt.ylabel("Throughput (MP/s)")
plt.title("3x3 Gaussian Convolution Performance (16 MP)")
plt.xticks(rotation=20)
plt.grid(axis="y")
plt.tight_layout()
plt.savefig(CHARTS / "overall_comparison.png", dpi=300)
plt.close()

print(f"Gaussian charts generated in {CHARTS}")
