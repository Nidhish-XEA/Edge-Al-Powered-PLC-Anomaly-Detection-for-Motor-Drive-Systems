"""Export KB24 and KA16 npy recordings into docker/data/ and update manifest."""
import csv, json, sys
import numpy as np
from pathlib import Path

ROOT = Path(".")
sys.path.insert(0, str(ROOT))
from src.data.loader import load_recording

INDEX_CSV = ROOT / "data/processed/metadata/file_index.csv"
OUT_DIR   = ROOT / "docker/data"
MANIFEST  = OUT_DIR / "manifest.json"

with open(INDEX_CSV) as f:
    rows = list(csv.DictReader(f))

with open(MANIFEST) as f:
    manifest = json.load(f)

existing_npy = {e["npy_file"] for e in manifest["recordings"]}

for bearing in ["KB24", "KA16"]:
    candidates = [r for r in rows if r["bearing"] == bearing]
    assert candidates, f"No rows for {bearing}"
    r = candidates[0]
    mat_path = ROOT / r["path"]
    rec = load_recording(mat_path)
    vib = rec.vibration.astype(np.float32)
    stem = Path(rec.filename).stem
    npy_name = stem + ".npy"
    if npy_name in existing_npy:
        print(f"Already exported: {npy_name}")
        continue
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
    manifest["recordings"].append(entry)
    manifest["n_recordings"] = len(manifest["recordings"])
    if rec.bearing not in manifest.get("target_bearings", []):
        manifest["target_bearings"].append(rec.bearing)
    print("Exported:", bearing, "->", npy_name, len(vib), "samples")

with open(MANIFEST, "w") as f:
    json.dump(manifest, f, indent=2)

n = manifest["n_recordings"]
tb = manifest["target_bearings"]
print(f"Manifest now has {n} recordings, bearings: {tb}")
