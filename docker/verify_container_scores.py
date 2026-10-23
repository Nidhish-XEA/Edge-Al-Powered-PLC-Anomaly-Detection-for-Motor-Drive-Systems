"""Verify container reproduces host scores within 1e-6.

Runs container to get scores for first 3 recordings,
runs host EdgeEngine on same recordings,
compares anomaly scores window by window,
asserts max absolute difference < 1e-6, and prints diff details.
"""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
from src.inference.edge_engine import EdgeEngine

import shutil

DOCKER_BIN = shutil.which("docker") or r"C:\Users\Dell\AppData\Local\Programs\DockerDesktop\resources\bin\docker.exe"


def main() -> None:
    # 1. Run container and capture JSON output
    docker_cmd = [
        DOCKER_BIN, "run", "--rm",
        "--cpus=1", "--memory=512m", "--network", "none",
        "edge-anomaly-bench:v1"
    ]
    proc = subprocess.run(docker_cmd, capture_output=True, text=True, check=True)
    c_data = json.loads(proc.stdout)
    c_scores = c_data["first_3_recordings_scores"]

    # 2. Run host EdgeEngine
    engine = EdgeEngine(ROOT / "results" / "models" / "anomaly_vib_v1.npz")
    with open(ROOT / "docker" / "data" / "manifest.json", encoding="utf-8") as f:
        manifest = json.load(f)

    all_diffs = []
    print("=========================================================================")
    print("  VERIFICATION: HOST VS CONTAINER SCORES (FIRST 3 RECORDINGS)")
    print("=========================================================================\n")

    for r in manifest["recordings"][:3]:
        fname = r["filename"]
        npy_path = ROOT / "docker" / "data" / r["npy_file"]
        arr = np.load(npy_path)

        engine.reset()
        h_scores: list[float] = []
        for start in range(0, len(arr), 1600):
            chunk = arr[start : start + 1600]
            w_res = engine.process_chunk(chunk)
            for w in w_res:
                h_scores.append(float(w["anomaly_score"]))

        c_s = np.array(c_scores[fname], dtype=np.float64)
        h_s = np.array(h_scores, dtype=np.float64)

        assert len(c_s) == len(h_s), f"Length mismatch for {fname}: container {len(c_s)} vs host {len(h_s)}"
        diff = np.abs(c_s - h_s)
        max_d = float(np.max(diff))
        all_diffs.extend(diff.tolist())

        print(f"File: {fname}")
        print(f"  Windows evaluated: {len(c_s)}")
        print(f"  Container scores (first 5): {c_s[:5].tolist()}")
        print(f"  Host scores      (first 5): {h_s[:5].tolist()}")
        print(f"  Absolute diffs   (first 5): {diff[:5].tolist()}")
        print(f"  Max absolute diff: {max_d:.2e}\n")
        assert max_d < 1e-6, f"Max diff for {fname} is {max_d} >= 1e-6"

    overall_max = float(np.max(all_diffs))
    print(f"Overall Max Absolute Difference: {overall_max:.2e}")
    assert overall_max < 1e-6, f"Overall max diff {overall_max} >= 1e-6"
    print("VERIFICATION RESULT: SUCCESS (max absolute difference < 1e-6).")


if __name__ == "__main__":
    main()
