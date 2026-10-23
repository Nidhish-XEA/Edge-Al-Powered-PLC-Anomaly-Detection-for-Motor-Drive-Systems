"""Task B – Benchmark Edge Engine on Single CPU Core (Emulation).

Runs the pure-NumPy EdgeEngine on >= 20 recordings with 1-core CPU affinity
via psutil. Reports per-window latency (mean/p95/p99), throughput (windows/s),
real-time factor (processing time / stream time), process peak RSS, and model file size.

Saves benchmark metrics to `results/metrics/engine_benchmark.json`.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import psutil

from src.data.loader import load_recording
from src.inference.edge_engine import EdgeEngine
from src.stream.replay import replay_signal

ROOT = Path(__file__).resolve().parents[2]
INDEX_PATH = ROOT / "data" / "processed" / "metadata" / "file_index.csv"
MODEL_PATH = ROOT / "results" / "models" / "anomaly_vib_v1.npz"
JSON_PATH = ROOT / "results" / "models" / "anomaly_vib_v1.json"
OUTPUT_METRICS = ROOT / "results" / "metrics" / "engine_benchmark.json"

BANNER = """
================================================================================
   Windows desktop emulation (1-core affinity), NOT edge hardware
================================================================================
"""


def pin_to_single_core() -> int:
    """Pin the current process to a single CPU core."""
    p = psutil.Process()
    # Pin to core 0
    p.cpu_affinity([0])
    return p.cpu_affinity()[0]


def run_benchmark(n_recordings: int = 24, chunk_size: int = 1600) -> dict[str, Any]:
    print(BANNER)
    core = pin_to_single_core()
    print(f"Pinned process to CPU Core: {core}")

    process = psutil.Process()
    process.cpu_percent(interval=None)  # initialize measurement

    # Model file sizes
    npz_bytes = MODEL_PATH.stat().st_size if MODEL_PATH.exists() else 0
    json_bytes = JSON_PATH.stat().st_size if JSON_PATH.exists() else 0
    total_model_bytes = npz_bytes + json_bytes
    print(f"Model Artifact Size: {npz_bytes} bytes (.npz) + {json_bytes} bytes (.json) = {total_model_bytes/1024:.2f} KB")

    # Load engine
    engine = EdgeEngine(MODEL_PATH)

    # Select recordings across healthy and damaged bearings
    index_df = pd.read_csv(INDEX_PATH)
    # Pick diverse recordings
    sample_recs = index_df.drop_duplicates(subset=["bearing"]).head(n_recordings)
    if len(sample_recs) < n_recordings:
        sample_recs = index_df.head(n_recordings)

    rec_paths = [ROOT / Path(p) for p in sample_recs["path"]]
    print(f"Selected {len(rec_paths)} recordings for benchmarking.")

    latencies_us: list[float] = []
    total_samples = 0
    total_windows = 0

    t_start = time.perf_counter()

    for idx, rpath in enumerate(rec_paths, 1):
        rec = load_recording(rpath)
        engine.reset()
        samples = rec.vibration
        total_samples += len(samples)

        # Feed in chunks (speed=0 => as fast as possible)
        for _, chunk, _ in replay_signal(samples, chunk_size=chunk_size, speed=0.0):
            windows = engine.process_chunk(chunk)
            for w in windows:
                latencies_us.append(w["latency_us"])
                total_windows += 1

        if idx % 6 == 0 or idx == len(rec_paths):
            print(f"  Processed {idx}/{len(rec_paths)} recordings ({total_windows} windows)...")

    total_wall_time = time.perf_counter() - t_start
    total_stream_time = total_samples / 64000.0  # nominal 64 kHz
    rtf = total_wall_time / total_stream_time if total_stream_time > 0 else 0.0
    throughput = total_windows / total_wall_time if total_wall_time > 0 else 0.0

    # Memory and CPU stats
    mem_info = process.memory_info()
    peak_rss_mb = mem_info.rss / (1024 * 1024)
    cpu_pct = process.cpu_percent(interval=None)

    lat_arr = np.array(latencies_us)

    metrics = {
        "disclaimer": "Windows desktop emulation (1-core affinity), NOT edge hardware",
        "cpu_core_affinity": core,
        "n_recordings_evaluated": len(rec_paths),
        "total_windows_processed": total_windows,
        "total_stream_time_seconds": round(total_stream_time, 2),
        "total_wall_processing_time_seconds": round(total_wall_time, 4),
        "throughput_windows_per_sec": round(throughput, 1),
        "real_time_factor": round(rtf, 6),
        "latency_us": {
            "mean": round(float(np.mean(lat_arr)), 2),
            "median": round(float(np.median(lat_arr)), 2),
            "p95": round(float(np.percentile(lat_arr, 95)), 2),
            "p99": round(float(np.percentile(lat_arr, 99)), 2),
            "min": round(float(np.min(lat_arr)), 2),
            "max": round(float(np.max(lat_arr)), 2),
        },
        "model_size_bytes": {
            "npz": npz_bytes,
            "json": json_bytes,
            "total": total_model_bytes,
            "total_kb": round(total_model_bytes / 1024, 2),
        },
        "process_resources": {
            "peak_rss_mb": round(peak_rss_mb, 2),
            "cpu_percent": round(cpu_pct, 1),
        },
    }

    OUTPUT_METRICS.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT_METRICS.open("w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print("\nBENCHMARK RESULTS:")
    print(f"  Windows processed:  {total_windows}")
    print(f"  Total stream time:  {total_stream_time:.2f} s")
    print(f"  Total wall time:    {total_wall_time:.4f} s")
    print(f"  Throughput:         {throughput:.1f} windows/s")
    print(f"  Real-time factor:   {rtf:.6f} (1.0 = real-time, smaller is faster)")
    print(f"  Latency mean:       {metrics['latency_us']['mean']:.2f} us")
    print(f"  Latency p95:        {metrics['latency_us']['p95']:.2f} us")
    print(f"  Latency p99:        {metrics['latency_us']['p99']:.2f} us")
    print(f"  Peak RSS Memory:    {peak_rss_mb:.2f} MB")
    print(f"  Average CPU:        {cpu_pct:.1f}%")
    print(f"Saved benchmark to:   {OUTPUT_METRICS}")

    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark Edge Engine on single CPU core.")
    parser.add_argument("--recordings", type=int, default=24, help="Number of recordings to benchmark (min 20)")
    args = parser.parse_args()
    run_benchmark(n_recordings=max(20, args.recordings))


if __name__ == "__main__":
    main()
