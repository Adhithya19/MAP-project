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

plt.figure()
plt.plot(df["width"], df["mp_s"], marker="o")
plt.xlabel("Image Size (pixels)")
plt.ylabel("Throughput (MP/s)")
plt.title("Sequential Convolution: Image Size vs Throughput")
plt.xticks(df["width"])
plt.grid(True)
plt.tight_layout()
plt.savefig("charts/image_size_vs_mps.png", dpi=300)
plt.close()


# 2. Kernel size vs MP/s
df = read_csv("results/sequential.csv")
g = df[df["filter"] == "gaussian"]

plt.figure()
plt.plot(g["kernel"], g["mp_s"], marker="o")
plt.xlabel("Kernel Size")
plt.ylabel("Throughput (MP/s)")
plt.title("Sequential Gaussian Convolution: Kernel Size vs Throughput")
plt.xticks(g["kernel"])
plt.grid(True)
plt.tight_layout()
plt.savefig("charts/kernel_size_vs_mps.png", dpi=300)
plt.close()


# 3. OpenMP static vs dynamic
df = read_csv("results/openmp.csv")

plt.figure()

for schedule in ["static", "dynamic"]:
    d = df[df["schedule"] == schedule]
    plt.plot(
        d["threads"],
        d["mp_s"],
        marker="o",
        label=schedule.capitalize()
    )

plt.xlabel("Threads")
plt.ylabel("Throughput (MP/s)")
plt.title("OpenMP Static vs Dynamic Scheduling")
plt.xticks([1, 2, 4, 8])
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("charts/openmp_static_dynamic.png", dpi=300)
plt.close()


# 4. Speedup vs threads
baseline = 19.587

plt.figure()

for schedule in ["static", "dynamic"]:
    d = df[df["schedule"] == schedule]
    plt.plot(
        d["threads"],
        baseline / d["time_ms"],
        marker="o",
        label=f"OpenMP {schedule.capitalize()}"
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

methods = [
    "Sequential",
    "OpenMP Static",
    "OpenMP Dynamic",
    "Pthreads",
    "Separable"
]

values = [
    seq7,
    omp_static,
    omp_dynamic,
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