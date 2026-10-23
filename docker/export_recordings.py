"""Export >= 24 recordings as float32 .npy files for Docker edge emulation.

Selects recordings from K005, K006, KA04, KB23, and KI04 (5 each = 25 recordings).
Uses src.data.loader.load_recording to load the raw MAT files,
extracts the vibration channel (float32), and saves to docker/data/{stem}.npy.
Writes docker/data/manifest.json containing metadata.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
from src.data.loader import load_recording

INDEX_CSV = ROOT / "data" / "processed" / "metadata" / "file_index.csv"
OUT_DIR = ROOT / "docker" / "data"
MANIFEST_PATH = OUT_DIR / "manifest.json"

TARGET_BEARINGS = ["K005", "K006", "KA04", "KB23", "KI04"]
RECORDINGS_PER_BEARING = 5


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    with open(INDEX_CSV, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    # Group recordings by bearing
    bearing_files: dict[str, list[dict]] = {b: [] for b in TARGET_BEARINGS}
    for r in rows:
        b = r["bearing"]
        if b in bearing_files:
            bearing_files[b].append(r)

    selected: list[dict] = []
    for b in TARGET_BEARINGS:
        flist = bearing_files[b]
        if len(flist) < RECORDINGS_PER_BEARING:
            raise ValueError(f"Bearing {b} only has {len(flist)} recordings, need {RECORDINGS_PER_BEARING}")
        selected.extend(flist[:RECORDINGS_PER_BEARING])

    print(f"Exporting {len(selected)} recordings to {OUT_DIR}...")
    manifest_entries = []

    for i, r in enumerate(selected, 1):
        rel_path = r["path"]
        mat_path = ROOT / rel_path
        rec = load_recording(mat_path)

        vib = rec.vibration.astype(np.float32)
        stem = Path(rec.filename).stem
        npy_name = f"{stem}.npy"
        npy_path = OUT_DIR / npy_name

        np.save(npy_path, vib)

        entry = {
            "filename": rec.filename,
            "npy_file": npy_name,
            "bearing": rec.bearing,
            "condition": rec.condition,
            "sample_count": int(len(vib)),
            "duration_s": round(float(rec.duration_s), 4),
        }
        manifest_entries.append(entry)
        print(f"  [{i:02d}/{len(selected)}] {rec.bearing:5s} | {rec.filename:30s} -> {npy_name} ({len(vib)} samples)")

    manifest_data = {
        "n_recordings": len(manifest_entries),
        "target_bearings": TARGET_BEARINGS,
        "recordings": manifest_entries,
    }

    with open(MANIFEST_PATH, "w", encoding="utf-8") as f:
        json.dump(manifest_data, f, indent=2)

    print(f"\nSaved manifest to {MANIFEST_PATH} with {len(manifest_entries)} recordings.")


if __name__ == "__main__":
    main()
