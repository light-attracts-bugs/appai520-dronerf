"""
DroneRF feature extraction for the APPAI 520 course project.

Turns the raw DroneRF CSV files into two small feature tables:

  segments.csv  one row per segment (227 rows): 128 lower-band + 128 upper-band
                log-power frequency bins, plus label and signal-strength columns
  slices.csv    one row per time slice (10 slices per segment = 2,270 rows), same
                columns plus a slice number. Use the "segment_id" column to keep
                all slices of a segment on the same side of a train/test split.

Each raw file holds 10,000,000 samples (0.25 s of signal sampled 40 million times
per second). For every file this script:
  1. splits the signal into N_SLICES equal time slices,
  2. removes the average (DC offset) of each slice,
  3. computes the power spectrum with a Fourier transform (np.fft.rfft),
  4. averages that power into N_BINS equal frequency bins,
  5. takes log10 so the very large differences in signal strength are compressed.
The segment row uses the average power across its slices.

Run:
    python extract_features.py
or from a notebook cell:
    %run extract_features.py

Files are processed in parallel (--workers, default: CPU cores - 1, at most 8).
Results for each file are cached in data/features/cache, so if the run stops 
it can be started again and it will skip the files it already finished.
"""

import argparse
import os
import re
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

N_BINS = 128      # frequency bins per file (L and H together give 256 features)
N_SLICES = 10     # time slices per segment (each slice = 1,000,000 samples = 25 ms)

# Filenames look like 10010H_3.csv: 5-digit label code, band (L or H), segment number
FILENAME = re.compile(r"^(\d{5})([LH])_(\d+)\.csv$", re.IGNORECASE)

# Label code: digit 1 = drone present, digits 2-3 = drone, digits 4-5 = flight mode
DRONES = {"00": "Bebop", "01": "AR", "10": "Phantom"}
MODES = {"00": "On", "01": "Hover", "10": "Fly", "11": "Fly+Video"}

STAT_NAMES = ["n_samples", "n_missing", "std", "min", "max"]   # per-file signal summary


def describe_code(code):
    """Turn a 5-digit label code into readable labels for the 2-, 4- and 10-class tasks."""
    if code[0] == "0":
        drone, mode = "Background", "None"
    else:
        drone, mode = DRONES[code[1:3]], MODES[code[3:5]]
    return {
        "code": code,
        "drone_present": int(code[0] == "1"),          # 2-class task
        "drone": drone,                                # 4-class task
        "drone_mode": drone if drone in ("Background", "Phantom") else f"{drone} {mode}",  # 10-class task
    }


def find_segments(data_dir):
    """Map (code, segment number) -> {"L": path, "H": path} for every CSV under data_dir."""
    segments = {}
    for path in sorted(Path(data_dir).rglob("*.csv")):
        match = FILENAME.match(path.name)
        if match:
            code, band, number = match[1], match[2].upper(), int(match[3])
            segments.setdefault((code, number), {})[band] = path
    return segments


def band_power(signal, n_slices=N_SLICES, n_bins=N_BINS):
    """Average linear power in each frequency bin, for each time slice -> shape (n_slices, n_bins)."""
    usable = len(signal) // n_slices * n_slices
    slices = signal[:usable].reshape(n_slices, -1)
    slices = slices - slices.mean(axis=1, keepdims=True)        # remove DC offset
    power = np.abs(np.fft.rfft(slices, axis=1)) ** 2            # power at each frequency
    usable_bins = power.shape[1] // n_bins * n_bins
    return power[:, :usable_bins].reshape(n_slices, n_bins, -1).mean(axis=2)


def process_file(path, cache_dir):
    """Load one CSV, compute its band powers and summary stats, and cache the result."""
    cache_file = Path(cache_dir) / (path.stem + ".npz")
    if cache_file.exists():
        try:
            cached = np.load(cache_file)
            stats = dict(zip(STAT_NAMES, cached["stats"].tolist()))
            stats["n_samples"], stats["n_missing"] = int(stats["n_samples"]), int(stats["n_missing"])
            return cached["power"], stats
        except Exception:
            print(f"Cache file {cache_file.name} is unreadable; recomputing it")

    text = Path(path).read_bytes()               # read the whole file in one go (many small reads are slow on Windows)
    signal = np.fromstring(text, sep=",")        # each file is one long comma-separated row of numbers
    del text
    finite = np.isfinite(signal)
    stats = {
        "n_samples": int(signal.size),
        "n_missing": int((~finite).sum()),
        "std": float(signal[finite].std()),
        "min": float(signal[finite].min()),
        "max": float(signal[finite].max()),
    }
    if stats["n_missing"]:
        signal = np.where(finite, signal, 0.0)
    power = band_power(signal)
    temp_file = cache_file.with_suffix(".tmp")     # write to a temp file, then rename, so an
    with open(temp_file, "wb") as f:               # interrupted run never leaves a half-written cache file
        np.savez(f, power=power, stats=np.array([stats[k] for k in STAT_NAMES], dtype=float))
    temp_file.replace(cache_file)
    return power, stats


def default_workers():
    return max(1, min(8, (os.cpu_count() or 2) - 1))


def run(data_dir="data/DroneRF", out_dir="data/features", limit=None, workers=None):
    data_dir, out_dir = Path(data_dir), Path(out_dir)
    cache_dir = out_dir / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    segments = find_segments(data_dir)
    unpaired = [key for key, bands in segments.items() if set(bands) != {"L", "H"}]
    if unpaired:
        print(f"Skipping {len(unpaired)} segments missing an L or H file: {unpaired[:5]}")
    keys = [key for key in sorted(segments) if key not in unpaired][:limit]
    print(f"Processing {len(keys)} segments ({2 * len(keys)} files)")

    # Step 1: compute and cache every file that isn't cached yet, several at a time
    workers = workers or default_workers()
    todo = [segments[key][band] for key in keys for band in "LH"
            if not (cache_dir / (segments[key][band].stem + ".npz")).exists()]
    print(f"{2 * len(keys) - len(todo)} files already cached; {len(todo)} to process using {workers} workers")
    if todo:
        start = time.time()
        with ProcessPoolExecutor(max_workers=workers) as pool:
            jobs = {pool.submit(process_file, path, cache_dir): path for path in todo}
            for n, job in enumerate(as_completed(jobs), start=1):
                job.result()                    # re-raises any error from the worker
                elapsed = time.time() - start
                print(f"[{n}/{len(todo)}] {jobs[job].name}  "
                      f"elapsed {elapsed / 60:.1f} min, about {elapsed / n * (len(todo) - n) / 60:.1f} min left",
                      flush=True)
        print(f"All files processed in {(time.time() - start) / 60:.1f} min")

    # Step 2: build the feature tables from the cache (fast)
    bin_cols = [f"{band}_{i:03d}" for band in "LH" for i in range(N_BINS)]
    segment_rows, slice_rows = [], []

    for code, number in keys:
        powers, info = [], {**describe_code(code), "segment": number,
                            "segment_id": f"{code}_{number}"}
        for band in "LH":
            power, stats = process_file(segments[(code, number)][band], cache_dir)
            powers.append(power)
            info.update({f"{band}_{k}": v for k, v in stats.items()})
        power = np.hstack(powers)                              # (n_slices, 256)

        segment_rows.append({**info, **dict(zip(bin_cols, np.log10(power.mean(axis=0) + 1e-12)))})
        for s, row in enumerate(np.log10(power + 1e-12)):
            slice_rows.append({**info, "slice": s, **dict(zip(bin_cols, row))})

    segments_df = pd.DataFrame(segment_rows).round(5)
    slices_df = pd.DataFrame(slice_rows).round(5)
    segments_df.to_csv(out_dir / "segments.csv", index=False)
    slices_df.to_csv(out_dir / "slices.csv", index=False)
    print(f"Saved {len(segments_df)} segment rows and {len(slices_df)} slice rows to {out_dir}")
    return segments_df, slices_df


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", default="data/DroneRF", help="folder with the extracted DroneRF CSVs")
    parser.add_argument("--out", default="data/features", help="where to save the feature tables")
    parser.add_argument("--limit", type=int, default=None, help="only process the first N segments (for a quick test)")
    parser.add_argument("--workers", type=int, default=None, help="files to process at once (default: CPU cores - 1, max 8)")
    args, _ = parser.parse_known_args()   # parse_known_args so %run works inside Jupyter
    run(args.data, args.out, args.limit, args.workers)
