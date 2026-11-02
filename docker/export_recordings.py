"""Export recordings for Docker edge emulation for ALL 32 Paderborn bearings.

Exports float32 vibration, phase_current_1, phase_current_2, and temperature
for each bearing into docker/data/ and updates docker/data/manifest.json.

Default mode:
    Exports 1 recording per bearing for operating condition N09_M07_F10,
    recording 1 (or lowest-numbered usable recording; never excluded files).

--all-conditions mode:
    Exports 1 recording per bearing for each of the 4 operating conditions
    (32 bearings x 4 conditions = 128 recordings).
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
from src.data.loader import load_recording
from src.inference.bearing_roles import BEARING_ROLES, get_bearing_info

INDEX_CSV = ROOT / "data" / "processed" / "metadata" / "file_index.csv"
EXCLUDED_PATH = ROOT / "configs" / "excluded_files.txt"
OUT_DIR = ROOT / "docker" / "data"
MANIFEST_PATH = OUT_DIR / "manifest.json"

DEFAULT_CONDITION = "N09_M07_F10"
ALL_CONDITIONS = ["N09_M07_F10", "N15_M07_F10", "N15_M01_F10", "N15_M07_F04"]


def load_excluded_files() -> set[str]:
    if not EXCLUDED_PATH.exists():
        return set()
    excluded = set()
    for line in EXCLUDED_PATH.read_text(encoding="utf-8").splitlines():
        line = line.split("#")[0].strip()
        if line:
            excluded.add(line)
    return excluded


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Export recordings for Docker edge runner.")
    parser.add_argument(
        "--all-conditions",
        action="store_true",
        help="Export recordings for each of the 4 operating conditions",
    )
    parser.add_argument(
        "--per-condition",
        type=int,
        default=1,
        help="Number of recordings per bearing per condition (default: 1)",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Force export even if estimated size exceeds 3 GB",
    )
    args = parser.parse_args(argv)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    excluded = load_excluded_files()

    with open(INDEX_CSV, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    # Group recordings by (bearing, condition)
    # Filter out excluded files
    candidates: dict[tuple[str, str], list[dict]] = {}
    for r in rows:
        fname = Path(r["path"]).name
        if fname in excluded or r.get("file", "") in excluded:
            continue
        key = (r["bearing"], r["condition"])
        candidates.setdefault(key, []).append(r)

    # Sort each candidate list by repeat number, then filename
    for key in candidates:
        candidates[key].sort(key=lambda x: (int(x.get("repeat", 999)), x.get("file", "")))

    conditions_to_export = ALL_CONDITIONS if args.all_conditions else [DEFAULT_CONDITION]
    all_bearings = sorted(BEARING_ROLES.keys())
    per_cond_n = max(1, args.per_condition)

    selected_rows: list[dict] = []
    for b in all_bearings:
        for c in conditions_to_export:
            key = (b, c)
            cand_list = candidates.get(key, [])
            if not cand_list:
                print(f"[WARN] No recordings found for bearing {b} under {c}!")
                continue
            # Pick lowest repeat numbers up to per_cond_n
            selected_rows.extend(cand_list[:per_cond_n])

    # Each recording exports 3 float32 npy arrays (vib, cur1, cur2), nominal ~256k samples each = ~3 MB total per recording
    # More precisely: samples * 4 bytes * 3 arrays + overhead
    total_files = len(selected_rows) * 3
    approx_bytes = sum(int(r.get("n_high", 256000)) * 4 * 3 for r in selected_rows)
    approx_mb = approx_bytes / (1024 * 1024)

    print(f"Export summary:")
    print(f"  Recordings: {len(selected_rows)} (conditions: {conditions_to_export}, per_condition: {per_cond_n})")
    print(f"  Target files: {total_files} .npy files")
    print(f"  Estimated size: {approx_mb:.1f} MB ({approx_bytes} bytes)")

    if approx_bytes > 3 * 1024 * 1024 * 1024 and not args.force:
        print(f"[ERROR] Estimated size {approx_mb:.1f} MB exceeds 3 GB limit. Use --force to proceed.", file=sys.stderr)
        sys.exit(1)

    print(f"Exporting {len(selected_rows)} recordings to {OUT_DIR} (all_conditions={args.all_conditions}, per_condition={per_cond_n})...")
    manifest_entries = []

    for i, r in enumerate(selected_rows, 1):
        rel_path = r["path"]
        mat_path = ROOT / rel_path
        fname = Path(rel_path).name
        stem = Path(rel_path).stem

        npy_vib = f"{stem}.npy"
        npy_i1 = f"{stem}_i1.npy"
        npy_i2 = f"{stem}_i2.npy"

        out_vib = OUT_DIR / npy_vib
        out_i1 = OUT_DIR / npy_i1
        out_i2 = OUT_DIR / npy_i2

        rec = load_recording(mat_path)
        vib = rec.vibration.astype(np.float32)
        cur1 = rec.current_1.astype(np.float32)
        cur2 = rec.current_2.astype(np.float32)

        if not out_vib.exists():
            np.save(str(out_vib), vib)
        if not out_i1.exists():
            np.save(str(out_i1), cur1)
        if not out_i2.exists():
            np.save(str(out_i2), cur2)

        role_info = get_bearing_info(rec.bearing)
        rep_num = int(r.get("repeat", 1))
        entry = {
            "bearing": rec.bearing,
            "group": role_info["group"],
            "p2_role": role_info["p2_role"],
            "condition": rec.condition,
            "repeat": rep_num,
            "file": rec.filename,
            "samples": int(len(vib)),
            "npy_file": npy_vib,
            "npy_i1_file": npy_i1,
            "npy_i2_file": npy_i2,
            "temp": [round(float(v), 6) for v in rec.temp],
            "duration_s": round(float(rec.duration_s), 4),
        }
        manifest_entries.append(entry)
        print(f"  [{i:03d}/{len(selected_rows)}] {rec.bearing:5s} ({role_info['p2_role']:5s}) | {fname:30s} (rep {rep_num}) -> {len(vib)} samples")

    manifest_data = {
        "n_recordings": len(manifest_entries),
        "target_bearings": all_bearings,
        "recordings": manifest_entries,
    }

    with open(MANIFEST_PATH, "w", encoding="utf-8") as f:
        json.dump(manifest_data, f, indent=2)

    print(f"\nSaved manifest to {MANIFEST_PATH} with {len(manifest_entries)} recordings across {len(all_bearings)} bearings.")


if __name__ == "__main__":
    main()
