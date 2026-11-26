import os
import subprocess
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
BUILD = Path(os.environ.get("MAP_CONV_BUILD", ROOT / "sobel"))
VERIFY_DIR = Path(os.environ.get("MAP_CONV_VERIFY_DIR", ROOT))
IMAGE = str(ROOT / "pgm" / "size_1mp.pgm")
REFERENCE = VERIFY_DIR / "sobel" / "output_sobel_sequential.pgm"


def image_pixels(path):
    parts = path.read_bytes().split(b"\n", 3)
    if len(parts) != 4 or parts[0] != b"P5":
        raise RuntimeError(f"Invalid PGM output: {path}")
    dimensions = tuple(map(int, parts[1].split()))
    if parts[2] != b"255":
        raise RuntimeError(f"Unexpected PGM maximum value: {path}")
    if len(parts[3]) != dimensions[0] * dimensions[1]:
        raise RuntimeError(f"Unexpected PGM pixel count: {path}")
    return dimensions, parts[3]


def check(executable, arguments, output, threads=None):
    environment = os.environ.copy()
    if threads is not None:
        environment["OMP_NUM_THREADS"] = str(threads)
        environment["OMP_DYNAMIC"] = "FALSE"
    subprocess.run(
        [str(BUILD / executable), IMAGE, *arguments],
        cwd=VERIFY_DIR,
        env=environment,
        check=True,
        stdout=subprocess.DEVNULL,
    )
    expected_dimensions, expected = image_pixels(REFERENCE)
    actual_dimensions, actual = image_pixels(VERIFY_DIR / output)
    if actual_dimensions != expected_dimensions:
        raise RuntimeError(f"Image dimensions differ for {executable} {arguments}")
    maximum = max(abs(a - b) for a, b in zip(expected, actual))
    if maximum > 1:
        raise RuntimeError(
            f"{executable} {arguments}: output differs by {maximum} gray levels"
        )
    print(f"{executable} {arguments}: maximum difference {maximum}")


subprocess.run(
    [str(BUILD / "sobel_sequential.exe"), IMAGE],
    cwd=VERIFY_DIR,
    check=True,
    stdout=subprocess.DEVNULL,
)

for schedule in ("static", "dynamic"):
    for thread_count in (1, 2, 4, 8):
        check(
            "sobel_omp.exe",
            [schedule],
            "sobel/output_sobel_omp.pgm",
            thread_count,
        )

for tile in (8, 16, 32, 64, 128):
    check(
        "sobel_tiled.exe",
        [str(tile)],
        "sobel/output_sobel_tiled.pgm",
        8,
    )

for thread_count in (1, 2, 4, 8):
    check(
        "sobel_vectorized.exe",
        [],
        "sobel/output_sobel_vectorized.pgm",
        thread_count,
    )
    check(
        "sobel_pthreads.exe",
        [str(thread_count)],
        "sobel/output_sobel_pthreads.pgm",
    )
