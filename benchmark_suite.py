import csv
import os
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path


ROOT = Path(__file__).resolve().parent
BUILD = Path(os.environ.get("MAP_CONV_BUILD", ROOT / "build"))
REPEATS = 5
IMAGES = {
    1: "pgm/size_1mp.pgm",
    4: "pgm/size_4mp.pgm",
    16: "pgm/size_16mp.pgm",
    36: "pgm/size_36mp.pgm",
    100: "pgm/size_100mp.pgm",
}
THREADS = (1, 2, 4, 8)
TILES = (8, 16, 32, 64, 128)


def executable(name):
    path = BUILD / name
    if not path.is_file():
        raise FileNotFoundError(f"Missing benchmark executable: {path}")
    return str(path)


def run_program(name, arguments, threads=None, cwd=ROOT):
    environment = os.environ.copy()
    if threads is not None:
        environment["OMP_NUM_THREADS"] = str(threads)
        environment["OMP_DYNAMIC"] = "FALSE"
    result = subprocess.run(
        [executable(name), *arguments],
        cwd=cwd,
        env=environment,
        capture_output=True,
        text=True,
    )
    if result.returncode:
        raise RuntimeError(
            f"{name} failed with exit code {result.returncode}: {result.stderr.strip()}"
        )
    return result


def measure(name, arguments, threads=None):
    samples = []
    prefix = None
    for _ in range(REPEATS):
        output = run_program(name, [*arguments, "csv"], threads)
        rows = list(csv.reader(output.stdout.splitlines()))
        if len(rows) != 1 or len(rows[0]) < 4:
            raise RuntimeError(f"Unexpected CSV output from {name}: {output.stdout!r}")
        current_prefix = rows[0][:-2]
        if prefix is None:
            prefix = current_prefix
        elif current_prefix != prefix:
            raise RuntimeError(f"Configuration changed during repeated runs: {name}")
        samples.append((float(rows[0][-2]), float(rows[0][-1])))

    times = [sample[0] for sample in samples]
    rates = [sample[1] for sample in samples]
    width, height = (int(prefix[0]), int(prefix[1]))
    mean_time = statistics.mean(times)
    mean_rate = (width * height) / (mean_time * 1000.0)
    return [
        *prefix,
        f"{mean_time:.6f}",
        f"{mean_rate:.6f}",
        f"{statistics.stdev(times):.6f}",
        f"{statistics.stdev(rates):.6f}",
        REPEATS,
    ]


def benchmark_file(relative_path, header, cases):
    output_path = ROOT / relative_path
    output_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"\nBenchmarking {relative_path} ({len(cases)} configurations, {REPEATS} runs each)")
    rows = []
    with output_path.open("w", newline="", encoding="ascii") as output_file:
        writer = csv.writer(output_file)
        writer.writerow(header)
        for label, name, arguments, threads in cases:
            print(f"  {label}")
            row = measure(name, arguments, threads)
            writer.writerow(row)
            rows.append(row)
    return rows


def case(label, binary, image, *arguments, threads=None):
    return (label, binary, [image, *map(str, arguments)], threads)


def read_pgm(path):
    parts = path.read_bytes().split(b"\n", 3)
    if len(parts) != 4 or parts[0] != b"P5":
        raise RuntimeError(f"Invalid PGM image: {path}")
    width, height = map(int, parts[1].split())
    if parts[2] != b"255" or len(parts[3]) != width * height:
        raise RuntimeError(f"Unexpected PGM image dimensions or format: {path}")
    return width, height, parts[3]


def compare_outputs(reference_path, output_path, label):
    reference = read_pgm(reference_path)
    actual = read_pgm(output_path)
    if reference[:2] != actual[:2]:
        raise RuntimeError(f"Image dimensions differ for {label}")
    maximum = max(abs(a - b) for a, b in zip(reference[2], actual[2]))
    if maximum > 1:
        raise RuntimeError(f"{label} differs by {maximum} gray levels")
    print(f"  {label}: maximum difference {maximum}")


def verify_gaussian(workdir):
    image = str(ROOT / IMAGES[1])
    reference_path = workdir / "output.pgm"
    outputs = {
        "convolution_omp.exe": workdir / "output_omp.pgm",
        "convolution_tiled.exe": workdir / "output_tiled.pgm",
        "convolution_separable.exe": workdir / "output_separable.pgm",
        "convolution_vectorized.exe": workdir / "output_vectorized.pgm",
        "convolution_pthreads.exe": workdir / "output_pthreads.pgm",
    }

    print("\nChecking Gaussian outputs against the sequential baseline...")
    for kernel in (3, 7, 15):
        run_program("convolution.exe", [image, "gaussian", str(kernel)], cwd=workdir)
        for binary, output_path in outputs.items():
            arguments = [image, "gaussian", str(kernel)]
            threads = 4
            if binary == "convolution_omp.exe":
                arguments.append("static")
            elif binary == "convolution_tiled.exe":
                arguments.append("32")
            elif binary == "convolution_pthreads.exe":
                arguments.append("4")
                threads = None
            run_program(binary, arguments, threads, cwd=workdir)
            compare_outputs(
                reference_path, output_path, f"{binary} Gaussian {kernel}x{kernel}"
            )
    run_program("convolution.exe", [image, "gaussian", "3"], cwd=workdir)
    run_program(
        "convolution_omp.exe",
        [image, "gaussian", "3", "dynamic"],
        4,
        cwd=workdir,
    )
    compare_outputs(reference_path, outputs["convolution_omp.exe"], "OpenMP dynamic")
    run_program("convolution.exe", [image, "sobel", "3"], cwd=workdir)
    for schedule in ("static", "dynamic"):
        run_program(
            "convolution_omp.exe",
            [image, "sobel", "3", schedule],
            4,
            cwd=workdir,
        )
        compare_outputs(
            reference_path,
            outputs["convolution_omp.exe"],
            f"OpenMP Sobel {schedule}",
        )


def run_benchmarks():
    sequential_header = (
        "width,height,filter,kernel,time_ms,mp_s,stddev_ms,stddev_mp_s,runs"
    ).split(",")
    openmp_header = (
        "width,height,filter,kernel,schedule,threads,time_ms,mp_s,"
        "stddev_ms,stddev_mp_s,runs"
    ).split(",")
    tiled_header = (
        "width,height,filter,kernel,tile,threads,time_ms,mp_s,"
        "stddev_ms,stddev_mp_s,runs"
    ).split(",")
    parallel_header = (
        "width,height,filter,kernel,threads,time_ms,mp_s,"
        "stddev_ms,stddev_mp_s,runs"
    ).split(",")

    seq_cases = []
    sobel_seq_cases = []
    for size, image in IMAGES.items():
        seq_cases.append(case(f"Gaussian 3x3, {size} MP", "convolution.exe",
                              image, "gaussian", 3))
        sobel_seq_cases.append(case(f"Sobel 3x3, {size} MP", "sobel_sequential.exe",
                                   image))
    for kernel in (7, 15):
        seq_cases.append(case(f"Gaussian {kernel}x{kernel}, 1 MP", "convolution.exe",
                              IMAGES[1], "gaussian", kernel))

    seq_rows = benchmark_file("results/sequential.csv", sequential_header, seq_cases)
    benchmark_file("results/sobel/sequential.csv", sequential_header, sobel_seq_cases)
    with (ROOT / "results/image_size.csv").open("w", newline="", encoding="ascii") as f:
        writer = csv.writer(f)
        writer.writerow(sequential_header)
        writer.writerows(row for row in seq_rows if row[2:4] == ["gaussian", "3"])

    omp_cases = []
    sobel_omp_cases = []
    for schedule in ("static", "dynamic"):
        for threads in THREADS:
            omp_cases.append(case(
                f"Gaussian 3x3, 16 MP, {schedule}, {threads} threads",
                "convolution_omp.exe", IMAGES[16], "gaussian", 3, schedule,
                threads=threads))
            sobel_omp_cases.append(case(
                f"Sobel 3x3, 16 MP, {schedule}, {threads} threads",
                "sobel_omp.exe", IMAGES[16], schedule, threads=threads))
    benchmark_file("results/openmp.csv", openmp_header, omp_cases)
    benchmark_file("results/sobel/openmp.csv", openmp_header, sobel_omp_cases)

    tiled_cases = []
    sobel_tiled_cases = []
    for tile in TILES:
        tiled_cases.append(case(f"Gaussian 3x3, 16 MP, tile {tile}",
                               "convolution_tiled.exe", IMAGES[16],
                               "gaussian", 3, tile, threads=8))
        sobel_tiled_cases.append(case(f"Sobel 3x3, 16 MP, tile {tile}",
                                      "sobel_tiled.exe", IMAGES[16],
                                      tile, threads=8))
    benchmark_file("results/tiled.csv", tiled_header, tiled_cases)
    benchmark_file("results/sobel/tiled.csv", tiled_header, sobel_tiled_cases)

    separable_cases = [
        case(f"Separable Gaussian {kernel}x{kernel}, 1 MP",
             "convolution_separable.exe", IMAGES[1], "gaussian", kernel,
             threads=8)
        for kernel in (3, 7, 15)
    ]
    separable_cases.append(case("Separable Gaussian 3x3, 16 MP",
                                "convolution_separable.exe", IMAGES[16],
                                "gaussian", 3, threads=8))
    benchmark_file("results/separable.csv", parallel_header, separable_cases)

    vectorized_cases = []
    sobel_vectorized_cases = []
    for threads in THREADS:
        vectorized_cases.append(case(f"Gaussian 3x3, 16 MP, {threads} threads",
                                     "convolution_vectorized.exe", IMAGES[16],
                                     "gaussian", 3, threads=threads))
        sobel_vectorized_cases.append(case(f"Sobel 3x3, 16 MP, {threads} threads",
                                           "sobel_vectorized.exe", IMAGES[16],
                                           threads=threads))
    for kernel in (3, 7, 15):
        vectorized_cases.append(case(f"Gaussian {kernel}x{kernel}, 1 MP, 8 threads",
                                     "convolution_vectorized.exe", IMAGES[1],
                                     "gaussian", kernel, threads=8))
    benchmark_file("results/vectorized.csv", parallel_header, vectorized_cases)
    benchmark_file("results/sobel/vectorized.csv", parallel_header,
                   sobel_vectorized_cases)

    pthread_cases = []
    sobel_pthread_cases = []
    for threads in THREADS:
        pthread_cases.append(case(f"Gaussian 3x3, 16 MP, {threads} threads",
                                  "convolution_pthreads.exe", IMAGES[16],
                                  "gaussian", 3, threads))
        sobel_pthread_cases.append(case(f"Sobel 3x3, 16 MP, {threads} threads",
                                        "sobel_pthreads.exe", IMAGES[16], threads))
    benchmark_file("results/pthreads.csv", parallel_header, pthread_cases)
    benchmark_file("results/sobel/pthreads.csv", parallel_header,
                   sobel_pthread_cases)


def main():
    (ROOT / "results" / "sobel").mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="map_convolution_verify_") as temporary:
        workdir = Path(temporary)
        (workdir / "sobel").mkdir()
        verify_gaussian(workdir)
        environment = os.environ.copy()
        environment["MAP_CONV_BUILD"] = str(BUILD)
        environment["MAP_CONV_VERIFY_DIR"] = str(workdir)
        subprocess.run(
            [sys.executable, str(ROOT / "sobel" / "verify_sobel.py")],
            cwd=ROOT, env=environment, check=True,
        )
    run_benchmarks()
    subprocess.run(
        [sys.executable, str(ROOT / "plot_results.py")],
        cwd=ROOT, check=True,
    )
    subprocess.run(
        [sys.executable, str(ROOT / "sobel" / "plot_sobel.py")],
        cwd=ROOT, check=True,
    )
    print("\nBenchmark suite complete. CSV times are means of five runs.")


if __name__ == "__main__":
    try:
        main()
    except (OSError, RuntimeError, subprocess.CalledProcessError) as error:
        print(f"Benchmark failed: {error}", file=sys.stderr)
        sys.exit(1)