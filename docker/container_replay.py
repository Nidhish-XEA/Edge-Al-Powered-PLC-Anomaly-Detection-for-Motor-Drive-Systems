"""In-container replay script for Docker edge emulation.

Loads .npy files from docker/data/ using manifest.json,
streams 1,600-sample chunks through EdgeEngine at maximum speed,
records per-window latency, total window count, stream time,
reads peak memory from /sys/fs/cgroup/memory.peak (fallback to memory.max_usage_in_bytes),
and prints JSON with benchmark metrics and per-recording scores for the first 3 recordings.
"""
from __future__ import annotations

import json
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import psutil

# Ensure app root is in sys.path
APP_ROOT = Path(__file__).resolve().parents[1]
if str(APP_ROOT) not in sys.path:
    sys.path.insert(0, str(APP_ROOT))

from src.inference.edge_engine import EdgeEngine

CHUNK_SIZE = 1600
NOMINAL_FS = 64000.0
MODEL_NPZ = APP_ROOT / "results" / "models" / "anomaly_vib_v1.npz"
DATA_DIR = APP_ROOT / "docker" / "data"
MANIFEST_PATH = DATA_DIR / "manifest.json"


def get_peak_memory_bytes() -> int:
    """Read peak memory from cgroup or fall back to psutil RSS."""
    cgroup_paths = [
        Path("/sys/fs/cgroup/memory.peak"),                     # cgroups v2
        Path("/sys/fs/cgroup/memory/memory.max_usage_in_bytes"),# cgroups v1
        Path("/sys/fs/cgroup/memory.max_usage_in_bytes"),       # alternative v1
    ]
    for p in cgroup_paths:
        if p.exists():
            try:
                val = int(p.read_text().strip())
                if val > 0:
                    return val
            except Exception:
                pass

    # Fallback to psutil RSS
    return int(psutil.Process().memory_info().rss)


def main() -> None:
    if not MANIFEST_PATH.exists():
        raise FileNotFoundError(f"Manifest not found: {MANIFEST_PATH}")
    if not MODEL_NPZ.exists():
        raise FileNotFoundError(f"Model artifact not found: {MODEL_NPZ}")

    with open(MANIFEST_PATH, encoding="utf-8") as f:
        manifest = json.load(f)

    recordings = manifest["recordings"]
    engine = EdgeEngine(MODEL_NPZ)

    window_latencies_us: list[float] = []
    first_3_scores: dict[str, list[float]] = {}
    total_samples = 0
    total_windows = 0

    t_start_total = time.perf_counter()

    for idx, r in enumerate(recordings):
        npy_path = DATA_DIR / r["npy_file"]
        arr = np.load(npy_path)
        total_samples += len(arr)

        engine.reset()
        rec_scores: list[float] = []

        # Stream chunks of 1,600 samples
        for start in range(0, len(arr), CHUNK_SIZE):
            chunk = arr[start : start + CHUNK_SIZE]
            res = engine.process_chunk(chunk)
            for w in res:
                total_windows += 1
                rec_scores.append(float(w["anomaly_score"]))
                window_latencies_us.append(float(w["latency_us"]))

        if idx < 3:
            first_3_scores[r["filename"]] = rec_scores

    t_end_total = time.perf_counter()
    total_processing_time_s = t_end_total - t_start_total
    total_stream_time_s = total_samples / NOMINAL_FS
    rtf = total_processing_time_s / total_stream_time_s if total_stream_time_s > 0 else 0.0

    peak_mem_bytes = get_peak_memory_bytes()
    peak_mem_mb = peak_mem_bytes / (1024.0 * 1024.0)

    lat_arr = np.array(window_latencies_us, dtype=np.float64)
    lat_ms = lat_arr / 1000.0

    output = {
        "status": "success",
        "n_recordings": len(recordings),
        "total_samples": int(total_samples),
        "total_windows": int(total_windows),
        "total_stream_time_s": round(total_stream_time_s, 4),
        "total_processing_time_s": round(total_processing_time_s, 4),
        "real_time_factor": round(rtf, 6),
        "latency_us": {
            "mean": round(float(np.mean(lat_arr)), 2),
            "std": round(float(np.std(lat_arr)), 2),
            "p50": round(float(np.percentile(lat_arr, 50)), 2),
            "p95": round(float(np.percentile(lat_arr, 95)), 2),
            "p99": round(float(np.percentile(lat_arr, 99)), 2),
            "min": round(float(np.min(lat_arr)), 2),
            "max": round(float(np.max(lat_arr)), 2),
        },
        "latency_ms": {
            "mean": round(float(np.mean(lat_ms)), 4),
            "std": round(float(np.std(lat_ms)), 4),
            "p50": round(float(np.percentile(lat_ms, 50)), 4),
            "p95": round(float(np.percentile(lat_ms, 95)), 4),
            "p99": round(float(np.percentile(lat_ms, 99)), 4),
            "min": round(float(np.min(lat_ms)), 4),
            "max": round(float(np.max(lat_ms)), 4),
        },
        "peak_memory_bytes": int(peak_mem_bytes),
        "peak_memory_mb": round(float(peak_mem_mb), 2),
        "first_3_recordings_scores": first_3_scores,
    }

    # Print pure JSON output
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
