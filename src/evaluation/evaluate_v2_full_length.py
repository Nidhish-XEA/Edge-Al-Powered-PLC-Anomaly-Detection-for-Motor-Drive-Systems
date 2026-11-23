"""Evaluate v1, C1, and C4 on the primary full-length definition (all windows of all 80 recordings).

Reports 16 rows side-by-side and per-condition flagged fractions for missed bearings.
"""
from __future__ import annotations

import csv
import json
import sys
import time
from pathlib import Path
from collections import defaultdict
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.loader import load_recording
from src.inference.edge_engine import EdgeEngine
from src.inference.edge_engine_v2 import EdgeEngineV2
INDEX_PATH = ROOT / "data" / "processed" / "metadata" / "file_index.csv"
SPLIT_PATH = ROOT / "data" / "processed" / "metadata" / "splits" / "p2.json"
V1_MODEL = ROOT / "results" / "models" / "anomaly_vib_v1.npz"
V2_MODEL = ROOT / "results" / "models" / "anomaly_vib_v2.npz"

C1_THRESHOLDS = {
    "N09_M07_F10": 19.5558,
    "N15_M07_F10": 14.4910,
    "N15_M01_F10": 14.2770,
    "N15_M07_F04": 14.2041,
}

CONDITIONS = ["N09_M07_F10", "N15_M07_F10", "N15_M01_F10", "N15_M07_F04"]


def main() -> None:
    print("=" * 110)
    print("PRIMARY DEFINITION EVALUATION ON FULL-LENGTH RECORDINGS (ALL 80 RECORDINGS PER BEARING)")
    print("=" * 110)

    with open(SPLIT_PATH, "r", encoding="utf-8") as fh:
        split = json.load(fh)
    test_bearings = sorted(split["test"]["bearings"])

    with open(INDEX_PATH, "r", encoding="utf-8") as fh:
        all_rows = list(csv.DictReader(fh))

    test_files = [r for r in all_rows if r["bearing"] in test_bearings]
    test_files.sort(key=lambda r: (r["bearing"], r["file"]))
    print(f"Total test recordings: {len(test_files)} (16 bearings x 80 recordings)")

    engine_v1 = EdgeEngine(V1_MODEL)
    engine_v2 = EdgeEngineV2(V2_MODEL)

    # Per-bearing statistics
    # bearing -> {group, total_windows, v1_above, c1_above, c4_above,
    #              by_cond: {cond -> {total, v1_above, c1_above, c4_above}}}
    stats = defaultdict(lambda: {
        "group": "",
        "total_windows": 0,
        "v1_above": 0,
        "c1_above": 0,
        "c4_above": 0,
        "by_cond": defaultdict(lambda: {"total": 0, "v1_above": 0, "c1_above": 0, "c4_above": 0})
    })

    t0 = time.time()
    for idx, row in enumerate(test_files, start=1):
        b = row["bearing"]
        grp = row["group"]
        cond = row["condition"]
        stats[b]["group"] = grp

        rec = load_recording(ROOT / row["path"])
        vib = rec.vibration

        engine_v1.reset()
        engine_v2.reset()

        v1_wins = engine_v1.process_chunk(vib)
        v2_wins = engine_v2.process_chunk(vib, condition=cond)

        n_wins = len(v1_wins)
        stats[b]["total_windows"] += n_wins
        stats[b]["by_cond"][cond]["total"] += n_wins

        thr_c1 = C1_THRESHOLDS.get(cond, 18.95)

        for w1, w2 in zip(v1_wins, v2_wins):
            s1 = w1["anomaly_score"]
            s2 = w2["anomaly_score"]
            thr_c4 = w2["threshold"]

            # v1 global
            if s1 > 18.95:
                stats[b]["v1_above"] += 1
                stats[b]["by_cond"][cond]["v1_above"] += 1

            # C1 condition-aware threshold on v1 score
            if s1 > thr_c1:
                stats[b]["c1_above"] += 1
                stats[b]["by_cond"][cond]["c1_above"] += 1

            # C4 v2 score and condition threshold
            if s2 > thr_c4:
                stats[b]["c4_above"] += 1
                stats[b]["by_cond"][cond]["c4_above"] += 1

        if idx % 320 == 0 or idx == len(test_files):
            el = time.time() - t0
            print(f"  Processed {idx}/{len(test_files)} recordings in {el:.1f}s...")

    # Summary table
    print("\n" + "=" * 120)
    print(f"{'Bearing':8s} {'Group':10s} {'Full Win':10s} {'v1 Flagged':12s} {'v1 Det':8s} {'C1 Flagged':12s} {'C1 Det':8s} {'C4 Flagged':12s} {'C4 Det':8s} {'Status (C4)'}")
    print("-" * 120)

    n_det_v1 = 0
    n_det_c1 = 0
    n_det_c4 = 0

    results_table = []
    for b in test_bearings:
        st = stats[b]
        tot = st["total_windows"]
        grp = st["group"]

        f_v1 = st["v1_above"] / tot
        f_c1 = st["c1_above"] / tot
        f_c4 = st["c4_above"] / tot

        d_v1 = f_v1 >= 0.5
        d_c1 = f_c1 >= 0.5
        d_c4 = f_c4 >= 0.5

        if grp == "real":
            if d_v1:
                n_det_v1 += 1
            if d_c1:
                n_det_c1 += 1
            if d_c4:
                n_det_c4 += 1

        status = "DETECTED" if d_c4 else ("FAR" if grp == "healthy" and f_c4 > 0.0 else "NORMAL")
        print(f"{b:8s} {grp:10s} {tot:<10d} {f_v1:<12.4f} {str(d_v1):<8s} {f_c1:<12.4f} {str(d_c1):<8s} {f_c4:<12.4f} {str(d_c4):<8s} {status}")

        results_table.append({
            "bearing": b, "group": grp, "total_windows": tot,
            "v1_flagged": f_v1, "v1_detected": d_v1,
            "c1_flagged": f_c1, "c1_detected": d_c1,
            "c4_flagged": f_c4, "c4_detected": d_c4,
        })

    print("-" * 120)
    print(f"Real-damage detection count (>= 50% full windows flagged):")
    print(f"  Baseline v1     : {n_det_v1}/14 ({n_det_v1/14:.1%})")
    print(f"  Candidate C1    : {n_det_c1}/14 ({n_det_c1/14:.1%})")
    print(f"  Primary v2 (C4) : {n_det_c4}/14 ({n_det_c4/14:.1%})")

    # Per-condition breakdown for the 5 missed bearings: KA15, KA30, KB27, KI04, KI21
    missed_bearings = ["KA15", "KA30", "KB27", "KI04", "KI21"]
    print("\n" + "=" * 120)
    print("PER-CONDITION FLAGGED FRACTIONS FOR THE 5 MISSED BEARINGS (KA15, KA30, KB27, KI04, KI21)")
    print("=" * 120)
    hdr = f"{'Bearing':8s} {'Model':16s} " + " ".join(f"{c:>18s}" for c in CONDITIONS) + f" {'Overall':>12s}"
    print(hdr)
    print("-" * 120)

    for b in missed_bearings:
        st = stats[b]
        tot = st["total_windows"]
        # v1 row
        v1_cond_str = " ".join(f"{st['by_cond'][c]['v1_above']/st['by_cond'][c]['total']:18.4f}" for c in CONDITIONS)
        print(f"{b:8s} {'Baseline v1':16s} {v1_cond_str} {st['v1_above']/tot:12.4f}")

        # C1 row
        c1_cond_str = " ".join(f"{st['by_cond'][c]['c1_above']/st['by_cond'][c]['total']:18.4f}" for c in CONDITIONS)
        print(f"{b:8s} {'Candidate C1':16s} {c1_cond_str} {st['c1_above']/tot:12.4f}")

        # C4 row
        c4_cond_str = " ".join(f"{st['by_cond'][c]['c4_above']/st['by_cond'][c]['total']:18.4f}" for c in CONDITIONS)
        print(f"{b:8s} {'Primary v2 (C4)':16s} {c4_cond_str} {st['c4_above']/tot:12.4f}")
        print("-" * 120)


if __name__ == "__main__":
    main()
