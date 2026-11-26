import csv
import os
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parent
IMAGE = ROOT / "pgm" / "size_16mp.pgm"
RESULTS = ROOT / "results"
RAW_RESULTS = RESULTS / "perf_raw"
TILE_SIZES = (8, 16, 32, 64, 128)
THREAD_COUNT = 8
REPEATS = 5


def find_perf():
    candidates = []
    system_perf = shutil.which("perf")
    if system_perf:
        candidates.append(Path(system_perf))
    candidates.extend(sorted(Path("/usr/lib/linux-tools").glob("*/perf"), reverse=True))

    for candidate in candidates:
        probe = subprocess.run(
            [
                str(candidate),
                "stat",
                "-x,",
                "-e",
                "cache-references,cache-misses",
                "--",
                "true",
            ],
            capture_output=True,
            text=True,
        )
        if probe.returncode == 0:
            return candidate

    raise RuntimeError(
        "No usable Linux perf binary found for cache-references/cache-misses. "
        "Install matching Linux tools or enable these counters in the WSL kernel."
    )


def compile_program(compiler, source, output):
    command = [compiler, "-O3", "-fopenmp", str(source), "-o", str(output)]
    result = subprocess.run(command, cwd=ROOT, capture_output=True, text=True)
    if result.returncode:
        raise RuntimeError(
            f"Compilation failed ({' '.join(command)}):\n{result.stderr}"
        )


def parse_counter(perf_output, event, raw_path):
    for line in perf_output.splitlines():
        fields = next(csv.reader([line]))
        if len(fields) >= 3 and fields[2].strip().startswith(event):
            try:
                return int(fields[0].strip())
            except ValueError as error:
                raise RuntimeError(
                    f"{event} was not measured; see {raw_path}: {line}"
                ) from error
    raise RuntimeError(f"{event} missing from perf output; see {raw_path}")


def run_configuration(perf, executable, filter_name, tile, run_number):
    environment = os.environ.copy()
    environment["OMP_NUM_THREADS"] = str(THREAD_COUNT)
    environment["OMP_DYNAMIC"] = "FALSE"
    if filter_name == "gaussian":
        command = [
            str(executable), str(IMAGE), "gaussian", "3", str(tile), "csv"
        ]
    else:
        command = [str(executable), str(IMAGE), str(tile), "csv"]

    full_command = [
        str(perf),
        "stat",
        "-x,",
        "-e",
        "cache-references,cache-misses",
        "--",
        *command,
    ]
    wall_start = time.perf_counter()
    result = subprocess.run(
        full_command,
        cwd=ROOT,
        env=environment,
        capture_output=True,
        text=True,
    )
    perf_elapsed_s = time.perf_counter() - wall_start
    raw_path = RAW_RESULTS / f"{filter_name}_tile{tile}_run{run_number}.txt"
    raw_path.write_text(
        "Command: " + " ".join(full_command) + "\n"
        + "Exit code: " + str(result.returncode) + "\n"
        + "\n--- program stdout ---\n" + result.stdout
        + "\n--- perf stat stderr ---\n" + result.stderr,
        encoding="utf-8",
    )
    if result.returncode:
        raise RuntimeError(
            f"perf run failed (exit {result.returncode}); see {raw_path}\n"
            f"{result.stderr.strip()}"
        )

    program_rows = list(csv.reader(result.stdout.splitlines()))
    if len(program_rows) != 1 or len(program_rows[0]) < 4:
        raise RuntimeError(
            f"Unexpected program CSV output; see {raw_path}: {result.stdout!r}"
        )
    row = program_rows[0]
    return {
        "cache_references": parse_counter(result.stderr, "cache-references", raw_path),
        "cache_misses": parse_counter(result.stderr, "cache-misses", raw_path),
        "miss_rate_pct": 100.0
        * parse_counter(result.stderr, "cache-misses", raw_path)
        / parse_counter(result.stderr, "cache-references", raw_path),
        "time_ms": float(row[-2]),
        "mp_s_reported": float(row[-1]),
        "perf_elapsed_s": perf_elapsed_s,
    }


def mean(values):
    return statistics.mean(values)


def deviation(values):
    return statistics.stdev(values)


def main():
    if not IMAGE.is_file():
        raise FileNotFoundError(f"Required image not found: {IMAGE}")
    perf = find_perf()
    compiler = shutil.which("g++")
    if not compiler:
        raise RuntimeError("g++ was not found in WSL PATH")

    RESULTS.mkdir(exist_ok=True)
    RAW_RESULTS.mkdir(parents=True, exist_ok=True)

    headers = [
        "filter",
        "kernel",
        "image",
        "width",
        "height",
        "image_mp",
        "tile_size",
        "threads",
        "runs",
        "mean_cache_references",
        "stddev_cache_references",
        "mean_cache_misses",
        "stddev_cache_misses",
        "mean_cache_miss_rate_pct",
        "stddev_cache_miss_rate_pct",
        "mean_time_ms",
        "stddev_time_ms",
        "mean_mp_s",
        "stddev_mp_s",
        "mean_perf_elapsed_s",
    ]

    with tempfile.TemporaryDirectory(prefix="map_perf_tiled_") as temporary:
        temporary_path = Path(temporary)
        gaussian_executable = temporary_path / "convolution_tiled"
        sobel_executable = temporary_path / "sobel_tiled"
        compile_program(compiler, ROOT / "convolution_tiled.cpp", gaussian_executable)
        compile_program(compiler, ROOT / "sobel" / "sobel_tiled.cpp", sobel_executable)

        for filter_name, executable in (
            ("gaussian", gaussian_executable),
            ("sobel", sobel_executable),
        ):
            output_path = RESULTS / f"perf_cache_{filter_name}.csv"
            print(f"\n{filter_name.title()} perf results -> {output_path}")
            with output_path.open("w", newline="", encoding="ascii") as output_file:
                writer = csv.DictWriter(output_file, fieldnames=headers)
                writer.writeheader()
                for tile in TILE_SIZES:
                    samples = []
                    for run_number in range(1, REPEATS + 1):
                        print(
                            f"  tile {tile}, run {run_number}/{REPEATS}",
                            flush=True,
                        )
                        samples.append(
                            run_configuration(
                                perf, executable, filter_name, tile, run_number
                            )
                        )

                    times = [sample["time_ms"] for sample in samples]
                    rates = [
                        16.0 / (sample["time_ms"] / 1000.0)
                        for sample in samples
                    ]
                    writer.writerow(
                        {
                            "filter": filter_name,
                            "kernel": 3,
                            "image": IMAGE.relative_to(ROOT).as_posix(),
                            "width": 4000,
                            "height": 4000,
                            "image_mp": 16,
                            "tile_size": tile,
                            "threads": THREAD_COUNT,
                            "runs": REPEATS,
                            "mean_cache_references": f"{mean([s['cache_references'] for s in samples]):.2f}",
                            "stddev_cache_references": f"{deviation([s['cache_references'] for s in samples]):.2f}",
                            "mean_cache_misses": f"{mean([s['cache_misses'] for s in samples]):.2f}",
                            "stddev_cache_misses": f"{deviation([s['cache_misses'] for s in samples]):.2f}",
                            "mean_cache_miss_rate_pct": f"{mean([s['miss_rate_pct'] for s in samples]):.6f}",
                            "stddev_cache_miss_rate_pct": f"{deviation([s['miss_rate_pct'] for s in samples]):.6f}",
                            "mean_time_ms": f"{mean(times):.6f}",
                            "stddev_time_ms": f"{deviation(times):.6f}",
                            "mean_mp_s": f"{16.0 / (mean(times) / 1000.0):.6f}",
                            "stddev_mp_s": f"{deviation(rates):.6f}",
                            "mean_perf_elapsed_s": f"{mean([s['perf_elapsed_s'] for s in samples]):.6f}",
                        }
                    )

    print("\nPerf data collection complete; no synthetic values were used.")


if __name__ == "__main__":
    try:
        main()
    except (OSError, RuntimeError, subprocess.SubprocessError) as error:
        print(f"Perf benchmark failed: {error}", file=sys.stderr)
        sys.exit(1)
