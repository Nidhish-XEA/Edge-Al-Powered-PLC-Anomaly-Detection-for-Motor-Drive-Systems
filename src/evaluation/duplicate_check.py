"""Task 3: Check for duplicate vibration recordings across the Paderborn dataset.

1. Compare vibration arrays of N09_M07_F10_KA04_17 and _18 with np.array_equal.
2. Scan the whole file_index for pairs of recordings with identical vibration arrays
   (hash the float32 bytes of the first 64,000 samples).
3. Report counts of identical pairs within a bearing and across bearings.
"""
from __future__ import annotations

import csv
import hashlib
import sys
from pathlib import Path
from collections import defaultdict
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.loader import load_recording
INDEX_PATH = ROOT / "data" / "processed" / "metadata" / "file_index.csv"


def main() -> None:
    print("=" * 80)
    print("TASK 3: DUPLICATE VIBRATION CHECK")
    print("=" * 80)

    with open(INDEX_PATH, "r", encoding="utf-8") as fh:
        all_rows = list(csv.DictReader(fh))

    # 1. Compare N09_M07_F10_KA04_17 and _18
    r17 = next((r for r in all_rows if "N09_M07_F10_KA04_17" in r["file"]), None)
    r18 = next((r for r in all_rows if "N09_M07_F10_KA04_18" in r["file"]), None)

    assert r17 is not None, "Could not find N09_M07_F10_KA04_17"
    assert r18 is not None, "Could not find N09_M07_F10_KA04_18"

    rec17 = load_recording(ROOT / r17["path"])
    rec18 = load_recording(ROOT / r18["path"])

    v17 = rec17.vibration
    v18 = rec18.vibration

    is_equal_17_18 = np.array_equal(v17, v18)
    print(f"Comparison of N09_M07_F10_KA04_17 and _18:")
    print(f"  Shape 17: {v17.shape}, Shape 18: {v18.shape}")
    print(f"  np.array_equal(v17, v18): {is_equal_17_18}")
    if not is_equal_17_18 and len(v17) == len(v18):
        max_abs_diff = float(np.max(np.abs(v17 - v18)))
        print(f"  Max absolute difference: {max_abs_diff}")

    # 2. Scan whole index: hash float32 bytes of first 64,000 samples
    print(f"\nScanning all {len(all_rows)} recordings in file_index.csv...")
    hash_map = defaultdict(list)
    N_SAMPLES_HASH = 64000

    for idx, row in enumerate(all_rows, start=1):
        rel_path = row["path"]
        rec = load_recording(ROOT / rel_path)
        v = rec.vibration[:N_SAMPLES_HASH].astype(np.float32)

        # Hash byte representation
        h = hashlib.sha256(v.tobytes()).hexdigest()
        hash_map[h].append({
            "file": row["file"],
            "bearing": row["bearing"],
            "condition": row["condition"],
            "path": rel_path,
        })

        if idx % 500 == 0 or idx == len(all_rows):
            print(f"  Hashed {idx}/{len(all_rows)} recordings...")

    # Analyze collisions (identical hashes)
    identical_groups = [entries for entries in hash_map.values() if len(entries) > 1]
    
    within_bearing_pairs = 0
    across_bearing_pairs = 0
    identical_pair_details = []

    for group in identical_groups:
        n = len(group)
        # Count all pairs in the collision group
        for i in range(n):
            for j in range(i + 1, n):
                b_i = group[i]["bearing"]
                b_j = group[j]["bearing"]
                if b_i == b_j:
                    within_bearing_pairs += 1
                else:
                    across_bearing_pairs += 1
                identical_pair_details.append((group[i]["file"], group[j]["file"], b_i, b_j))

    print("\n" + "=" * 80)
    print("DUPLICATE SCAN RESULTS")
    print("=" * 80)
    print(f"Total recordings scanned: {len(all_rows)}")
    print(f"Total unique vibration hashes: {len(hash_map)}")
    print(f"Collision groups with >= 2 identical recordings: {len(identical_groups)}")
    print(f"Identical pairs WITHIN the same bearing: {within_bearing_pairs}")
    print(f"Identical pairs ACROSS different bearings: {across_bearing_pairs}")

    if identical_pair_details:
        print("\nIdentical pair details (first 20):")
        for f1, f2, b1, b2 in identical_pair_details[:20]:
            print(f"  {f1} == {f2} (bearings: {b1}, {b2})")


if __name__ == "__main__":
    main()
