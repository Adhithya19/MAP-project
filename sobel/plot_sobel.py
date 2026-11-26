from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results" / "sobel"
CHARTS = ROOT / "charts" / "sobel"
REFERENCE_SIZE_MP = 16
CHARTS.mkdir(parents=True, exist_ok=True)


def read_csv(name):
    frame = pd.read_csv(RESULTS / name)
    frame.columns = frame.columns.str.strip()
    frame["image_mp"] = frame["width"] * frame["height"] / 1e6
    return frame


def at_reference_size(frame):
    return frame[frame["image_mp"].round().astype(int) == REFERENCE_SIZE_MP]


sequential = read_csv("sequential.csv").sort_values("image_mp")
openmp = read_csv("openmp.csv")
tiled = read_csv("tiled.csv")
vectorized = read_csv("vectorized.csv")
pthreads = read_csv("pthreads.csv")


# Sobel has a fixed 3x3 kernel, so there is no kernel-size comparison.
plt.figure()
plt.plot(sequential["image_mp"], sequential["mp_s"], marker="o")
plt.xlabel("Image Size (MP)")
plt.ylabel("Throughput (MP/s)")
plt.title("Sequential Sobel: Image Size vs Throughput")
plt.xticks(sequential["image_mp"])
plt.grid(True)
plt.tight_layout()
plt.savefig(CHARTS / "image_size_vs_mps.png", dpi=300)
plt.close()


openmp_reference = at_reference_size(openmp)
vectorized_reference = at_reference_size(vectorized)

plt.figure()
for schedule in ("static", "dynamic"):
    data = openmp_reference[openmp_reference["schedule"] == schedule].sort_values("threads")
    plt.plot(
        data["threads"],
        data["mp_s"],
        marker="o",
        label=schedule.capitalize(),
    )

vectorized_reference = vectorized_reference.sort_values("threads")
plt.plot(
    vectorized_reference["threads"],
    vectorized_reference["mp_s"],
    marker="o",
    label="OpenMP + SSE2",
)
plt.xlabel("Threads")
plt.ylabel("Throughput (MP/s)")
plt.title(f"OpenMP Scheduling and SSE2 Throughput ({REFERENCE_SIZE_MP} MP)")
plt.xticks([1, 2, 4, 8])
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig(CHARTS / "openmp_static_dynamic.png", dpi=300)
plt.close()


sequential_reference = at_reference_size(sequential)
baseline_time = sequential_reference["time_ms"].iloc[0]

plt.figure()
for schedule in ("static", "dynamic"):
    data = openmp_reference[openmp_reference["schedule"] == schedule].sort_values("threads")
    plt.plot(
        data["threads"],
        baseline_time / data["time_ms"],
        marker="o",
        label=f"OpenMP {schedule.capitalize()}",
    )

plt.plot(
    vectorized_reference["threads"],
    baseline_time / vectorized_reference["time_ms"],
    marker="o",
    label="OpenMP + SSE2",
)

pthreads_reference = at_reference_size(pthreads).sort_values("threads")
plt.plot(
    pthreads_reference["threads"],
    baseline_time / pthreads_reference["time_ms"],
    marker="o",
    label="Pthreads",
)
plt.xlabel("Threads")
plt.ylabel("Speedup")
plt.title(f"Speedup vs Number of Threads ({REFERENCE_SIZE_MP} MP)")
plt.xticks([1, 2, 4, 8])
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig(CHARTS / "speedup_vs_threads.png", dpi=300)
plt.close()


tiled_reference = at_reference_size(tiled).sort_values("tile")
plt.figure()
plt.plot(tiled_reference["tile"], tiled_reference["mp_s"], marker="o")
plt.xlabel("Tile Size")
plt.ylabel("Throughput (MP/s)")
plt.title(f"Tiled Sobel: Tile Size vs Throughput ({REFERENCE_SIZE_MP} MP)")
plt.xticks(tiled_reference["tile"])
plt.grid(True)
plt.tight_layout()
plt.savefig(CHARTS / "tile_size_vs_mps.png", dpi=300)
plt.close()


openmp_static_8 = openmp_reference[
    (openmp_reference["schedule"] == "static") & (openmp_reference["threads"] == 8)
]["mp_s"].iloc[0]
openmp_dynamic_8 = openmp_reference[
    (openmp_reference["schedule"] == "dynamic") & (openmp_reference["threads"] == 8)
]["mp_s"].iloc[0]
tiled_128 = tiled_reference[tiled_reference["tile"] == 128]["mp_s"].iloc[0]
vectorized_8 = vectorized_reference[vectorized_reference["threads"] == 8]["mp_s"].iloc[0]
pthreads_8 = pthreads_reference[pthreads_reference["threads"] == 8]["mp_s"].iloc[0]

methods = [
    "Sequential",
    "OpenMP Static",
    "OpenMP Dynamic",
    "OpenMP + SSE2",
    "Tiled 128",
    "Pthreads",
]
rates = [
    sequential_reference["mp_s"].iloc[0],
    openmp_static_8,
    openmp_dynamic_8,
    vectorized_8,
    tiled_128,
    pthreads_8,
]

plt.figure()
plt.bar(methods, rates)
plt.xlabel("Implementation (parallel methods use 8 threads)")
plt.ylabel("Throughput (MP/s)")
plt.title(f"3x3 Sobel Convolution Performance ({REFERENCE_SIZE_MP} MP)")
plt.xticks(rotation=20)
plt.grid(axis="y")
plt.tight_layout()
plt.savefig(CHARTS / "overall_comparison.png", dpi=300)
plt.close()

print(f"Sobel charts generated in {CHARTS}")
