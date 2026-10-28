"""Export context signals (phase current channels + temperature) for all
recordings already in docker/data/manifest.json.

For each recording in the manifest, this script:
  - Loads the .mat file via load_recording.
  - Saves phase_current_1 and phase_current_2 as float32 .npy files next to
    the vibration .npy (named <stem>_i1.npy and <stem>_i2.npy).
  - Adds temp, npy_i1_file, npy_i2_file fields to the manifest entry.

Run once after export_recordings.py (or export_test16.py):
    python docker/export_context.py

Does NOT re-export the vibration channel or change any existing entry values.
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

INDEX_CSV  = ROOT / "data" / "processed" / "metadata" / "file_index.csv"
OUT_DIR    = ROOT / "docker" / "data"
MANIFEST   = OUT_DIR / "manifest.json"


def main() -> None:
    with open(MANIFEST, encoding="utf-8") as f:
        manifest = json.load(f)

    with open(INDEX_CSV, encoding="utf-8") as f:
        index_rows = list(csv.DictReader(f))

    # Build a lookup: filename → path
    fname_to_path: dict[str, Path] = {}
    for row in index_rows:
        fname_to_path[Path(row["path"]).name] = ROOT / row["path"]

    updated = 0
    for entry in manifest["recordings"]:
        fname = entry["filename"]
        stem  = Path(entry["npy_file"]).stem

        npy_i1 = f"{stem}_i1.npy"
        npy_i2 = f"{stem}_i2.npy"
        out_i1 = OUT_DIR / npy_i1
        out_i2 = OUT_DIR / npy_i2

        # Only export if not already done
        already_done = entry.get("npy_i1_file") and out_i1.exists() and out_i2.exists()
        if already_done:
            print(f"  [skip] {fname} – already exported")
            continue

        mat_path = fname_to_path.get(fname)
        if mat_path is None or not mat_path.exists():
            print(f"  [WARN] {fname} not found in index or on disk – skipping")
            continue

        rec = load_recording(mat_path)
        np.save(str(out_i1), rec.current_1.astype(np.float32))
        np.save(str(out_i2), rec.current_2.astype(np.float32))

        entry["npy_i1_file"] = npy_i1
        entry["npy_i2_file"] = npy_i2
        entry["temp"] = [round(float(v), 6) for v in rec.temp]
        updated += 1
        print(f"  [{updated:02d}] {fname}: i1={npy_i1}, i2={npy_i2}, temp={list(rec.temp.round(2))}")

    with open(MANIFEST, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    print(f"\nExported context for {updated} recordings. Manifest updated.")


if __name__ == "__main__":
    main()

