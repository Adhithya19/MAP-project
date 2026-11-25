import pandas as pd
import matplotlib.pyplot as plt
import os

os.makedirs("charts", exist_ok=True)


def read_csv(file):
    df = pd.read_csv(file)
    df.columns = df.columns.str.strip()
    return df


# 1. Image size vs MP/s
df = read_csv("results/image_size.csv")
image_size_mp = df["width"] * df["height"] / 1e6

plt.figure()
plt.plot(image_size_mp, df["mp_s"], marker="o")
plt.xlabel("Image Size (MP)")
plt.ylabel("Throughput (MP/s)")
plt.title("Sequential Convolution: Image Size vs Throughput")
plt.xticks(image_size_mp)
plt.grid(True)
plt.tight_layout()
plt.savefig("charts/image_size_vs_mps.png", dpi=300)
plt.close()


# 2. Kernel size vs MP/s
df = read_csv("results/sequential.csv")
g = df[df["filter"] == "gaussian"]
vectorized = read_csv("results/vectorized.csv")
vectorized_kernels = vectorized[vectorized["threads"] == 8]

plt.figure()
plt.plot(g["kernel"], g["mp_s"], marker="o", label="Sequential")
plt.plot(
    vectorized_kernels["kernel"],
    vectorized_kernels["mp_s"],
    marker="o",
    label="OpenMP + SIMD (8 threads)"
)
plt.xlabel("Kernel Size")
plt.ylabel("Throughput (MP/s)")
plt.title("Gaussian Convolution: Sequential vs OpenMP SIMD")
plt.xticks(g["kernel"])
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("charts/kernel_size_vs_mps.png", dpi=300)
plt.close()


# 3. OpenMP static vs dynamic
df = read_csv("results/openmp.csv")
vectorized = read_csv("results/vectorized.csv")

plt.figure()

for schedule in ["static", "dynamic"]:
    d = df[df["schedule"] == schedule]
    plt.plot(
        d["threads"],
        d["mp_s"],
        marker="o",
        label=schedule.capitalize()
    )

vectorized_7 = vectorized[vectorized["kernel"] == 7].sort_values("threads")
plt.plot(
    vectorized_7["threads"],
    vectorized_7["mp_s"],
    marker="o",
    label="OpenMP + SIMD"
)

plt.xlabel("Threads")
plt.ylabel("Throughput (MP/s)")
plt.title("OpenMP Scheduling and SIMD Throughput")
plt.xticks([1, 2, 4, 8])
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("charts/openmp_static_dynamic.png", dpi=300)
plt.close()


# 4. Speedup vs threads
seq = read_csv("results/sequential.csv")
baseline = seq[
    (seq["filter"] == "gaussian") &
    (seq["kernel"] == 7)
]["time_ms"].iloc[0]

plt.figure()

for schedule in ["static", "dynamic"]:
    d = df[df["schedule"] == schedule]
    plt.plot(
        d["threads"],
        baseline / d["time_ms"],
        marker="o",
        label=f"OpenMP {schedule.capitalize()}"
    )

plt.plot(
    vectorized_7["threads"],
    baseline / vectorized_7["time_ms"],
    marker="o",
    label="OpenMP + SIMD"
)

p = read_csv("results/pthreads.csv")

plt.plot(
    p["threads"],
    baseline / p["time_ms"],
    marker="o",
    label="Pthreads"
)

plt.xlabel("Threads")
plt.ylabel("Speedup")
plt.title("Speedup vs Number of Threads")
plt.xticks([1, 2, 4, 8])
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("charts/speedup_vs_threads.png", dpi=300)
plt.close()


# 5. Tile size vs MP/s
df = read_csv("results/tiled.csv")

plt.figure()
plt.plot(df["tile"], df["mp_s"], marker="o")
plt.xlabel("Tile Size")
plt.ylabel("Throughput (MP/s)")
plt.title("Tiled Convolution: Tile Size vs Throughput")
plt.xticks(df["tile"])
plt.grid(True)
plt.tight_layout()
plt.savefig("charts/tile_size_vs_mps.png", dpi=300)
plt.close()


# 6. Overall comparison
seq = read_csv("results/sequential.csv")
omp = read_csv("results/openmp.csv")
pth = read_csv("results/pthreads.csv")
sep = read_csv("results/separable.csv")
vectorized = read_csv("results/vectorized.csv")

seq7 = seq[
    (seq["filter"] == "gaussian") &
    (seq["kernel"] == 7)
]["mp_s"].iloc[0]

omp_static = omp[
    (omp["schedule"] == "static") &
    (omp["threads"] == 8)
]["mp_s"].iloc[0]

omp_dynamic = omp[
    (omp["schedule"] == "dynamic") &
    (omp["threads"] == 8)
]["mp_s"].iloc[0]

pth8 = pth[pth["threads"] == 8]["mp_s"].iloc[0]

sep7 = sep[sep["kernel"] == 7]["mp_s"].iloc[0]
vectorized8 = vectorized[
    (vectorized["kernel"] == 7) &
    (vectorized["threads"] == 8)
]["mp_s"].iloc[0]

methods = [
    "Sequential",
    "OpenMP Static",
    "OpenMP Dynamic",
    "OpenMP + SIMD",
    "Pthreads",
    "Separable"
]

values = [
    seq7,
    omp_static,
    omp_dynamic,
    vectorized8,
    pth8,
    sep7
]

plt.figure()
plt.bar(methods, values)
plt.ylabel("Throughput (MP/s)")
plt.title("7×7 Gaussian Convolution Performance")
plt.xticks(rotation=20)
plt.grid(axis="y")
plt.tight_layout()
plt.savefig("charts/overall_comparison.png", dpi=300)
plt.close()


print("Charts generated successfully.")
print("Saved in: charts/")

# -----------------------------
# 7. Cache Miss Rate vs Tile Size
# -----------------------------

tile_sizes = [8, 16, 32, 64, 128]
cache_miss_rate = [53.37, 50.15, 48.33, 47.42, 47.44]

plt.figure()
plt.plot(tile_sizes, cache_miss_rate, marker="o")
plt.xlabel("Tile Size")
plt.ylabel("Cache Miss Rate (%)")
plt.title("Cache Miss Rate vs Tile Size")
plt.xticks(tile_sizes)
plt.grid(True)
plt.tight_layout()
plt.savefig("charts/cache_miss_vs_tile.png", dpi=300)
plt.close()

print("Cache miss chart generated.")