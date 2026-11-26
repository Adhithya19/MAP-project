import csv
from pathlib import Path

import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
CHARTS = ROOT / "charts"


def plot_filter(filter_name):
    source = RESULTS / f"perf_cache_{filter_name}.csv"
    with source.open(newline="", encoding="utf-8") as csv_file:
        rows = list(csv.DictReader(csv_file))
    if not rows:
        raise ValueError(f"No measured data in {source}")

    tiles = [int(row["tile_size"]) for row in rows]
    rates = [float(row["mean_cache_miss_rate_pct"]) for row in rows]
    if sorted(tiles) != [8, 16, 32, 64, 128]:
        raise ValueError(f"Unexpected tile-size data in {source}: {tiles}")

    plt.figure()
    plt.plot(tiles, rates, marker="o")
    plt.xlabel("Tile Size")
    plt.ylabel("Cache Miss Rate (%)")
    plt.title(f"{filter_name.title()} Tiled Convolution: Cache Miss Rate vs Tile Size")
    plt.xticks(tiles)
    plt.grid(True)
    plt.tight_layout()
    output = CHARTS / f"perf_cache_{filter_name}.png"
    plt.savefig(output, dpi=300)
    plt.close()
    print(f"Saved {output}")


def main():
    CHARTS.mkdir(parents=True, exist_ok=True)
    for filter_name in ("gaussian", "sobel"):
        plot_filter(filter_name)


if __name__ == "__main__":
    main()
