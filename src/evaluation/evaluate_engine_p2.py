"""Stage 7b: Run EdgeEngine over all recordings of the P2 TEST bearings.

Evaluates:
  - Healthy test bearings (K005, K006)
  - All 14 real-damage bearings (KA04, KA15, KA16, KA22, KA30, KB23, KB24, KB27,
    KI04, KI14, KI16, KI17, KI18, KI21)
  - All their recordings, full length.

Outputs:
  results/metrics/engine_p2_eval.csv

Performs regression check:
  Restricting to first 15 windows per recording, flags must match
  baseline_anomaly_v1_per_bearing.csv within 0.005 for all 16 bearings.

Run from project root:
    python src/evaluation/evaluate_engine_p2.py
"""
from __future__ import annotations

import csv
import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np

from src.data.loader import load_recording
from src.inference.edge_engine import STATE_ALARM, EdgeEngine

INDEX_PATH = ROOT / "data" / "processed" / "metadata" / "file_index.csv"
SPLIT_PATH = ROOT / "data" / "processed" / "metadata" / "splits" / "p2.json"
MODEL_PATH = ROOT / "results" / "models" / "anomaly_vib_v1.npz"
BASELINE_CSV = ROOT / "results" / "metrics" / "baseline_anomaly_v1_per_bearing.csv"
OUT_CSV = ROOT / "results" / "metrics" / "engine_p2_eval.csv"


def load_split_test_bearings() -> list[str]:
    raw = json.load(SPLIT_PATH.open(encoding="utf-8"))
    te = raw["test"]
    if isinstance(te, list):
        return te
    for k in ("bearings", "bearing_ids", "ids"):
        if k in te:
            return te[k]
    return list(te.values())[0]


def load_baseline_p2_vibration() -> dict[str, float]:
    out = {}
    with BASELINE_CSV.open(encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            if r["split"] == "p2" and r["feature_set"] == "vibration" and r["model"] == "mahalanobis":
                out[r["bearing"]] = float(r["flagged_fraction"])
    return out


def main() -> None:
    print(f"Loading EdgeEngine from {MODEL_PATH}...")
    engine = EdgeEngine(MODEL_PATH)
    test_bearings = sorted(load_split_test_bearings())
    baseline_flags = load_baseline_p2_vibration()

    print(f"P2 Test Bearings ({len(test_bearings)}): {test_bearings}")

    # Read file index for paths
    with INDEX_PATH.open(encoding="utf-8") as fh:
        all_rows = list(csv.DictReader(fh))

    test_files = [r for r in all_rows if r["bearing"] in test_bearings]
    test_files.sort(key=lambda r: (r["bearing"], r["file"]))
    print(f"Total recordings to evaluate: {len(test_files)} (expected {len(test_bearings)*80})")

    # Evaluation counters per bearing
    # bearing -> {full_windows, full_above, first15_windows, first15_above, recs_count, recs_alarm}
    stats = defaultdict(lambda: {
        "group": "",
        "recs_count": 0,
        "recs_alarm": 0,
        "full_windows": 0,
        "full_above": 0,
        "first15_windows": 0,
        "first15_above": 0,
    })

    t0 = time.time()
    for idx, row in enumerate(test_files, start=1):
        b = row["bearing"]
        grp = row["group"]
        stats[b]["group"] = grp
        stats[b]["recs_count"] += 1

        rel_path = row["path"]
        rec = load_recording(ROOT / rel_path)

        # Reset engine state between distinct recordings
        engine.reset()

        # Feed full vibration signal
        win_results = engine.process_chunk(rec.vibration)

        hit_alarm = any(w["alarm_state"] == STATE_ALARM for w in win_results)
        if hit_alarm:
            stats[b]["recs_alarm"] += 1

        # Full length stats
        stats[b]["full_windows"] += len(win_results)
        stats[b]["full_above"] += sum(w["anomaly_score"] > engine.threshold for w in win_results)

        # First 15 windows stats (for regression check)
        first15 = win_results[:15]
        stats[b]["first15_windows"] += len(first15)
        stats[b]["first15_above"] += sum(w["anomaly_score"] > engine.threshold for w in first15)

        if idx % 200 == 0 or idx == len(test_files):
            el = time.time() - t0
            print(f"  Processed {idx}/{len(test_files)} recordings in {el:.1f}s...")

    # Build summary rows
    results_rows = []
    regression_diffs = {}

    for b in test_bearings:
        st = stats[b]
        full_frac = st["full_above"] / st["full_windows"] if st["full_windows"] else 0.0
        first15_frac = st["first15_above"] / st["first15_windows"] if st["first15_windows"] else 0.0
        alarm_share = st["recs_alarm"] / st["recs_count"] if st["recs_count"] else 0.0
        base_frac = baseline_flags.get(b, float("nan"))
        diff = abs(first15_frac - base_frac)
        regression_diffs[b] = diff

        results_rows.append({
            "bearing": b,
            "group": st["group"],
            "recordings": st["recs_count"],
            "full_windows": st["full_windows"],
            "flagged_fraction_full": round(full_frac, 4),
            "share_recordings_alarm": round(alarm_share, 4),
            "flagged_fraction_first15": round(first15_frac, 4),
            "baseline_flagged_fraction": round(base_frac, 4),
            "diff_first15": round(diff, 6),
        })

    # Write CSV
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    with OUT_CSV.open("w", newline="", encoding="utf-8") as fh:
        fieldnames = [
            "bearing", "group", "recordings", "full_windows",
            "flagged_fraction_full", "share_recordings_alarm",
            "flagged_fraction_first15", "baseline_flagged_fraction", "diff_first15",
        ]
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results_rows)

    # Print regression report
    print("\n" + "=" * 95)
    print("EDGE ENGINE P2 EVALUATION & REGRESSION CHECK vs BASELINE")
    print("=" * 95)
    hdr = f"{'Bearing':8s} {'Group':10s} {'Full Win':10s} {'Full Flag':10s} {'Rec Alarm%':12s} {'First15':10s} {'Baseline':10s} {'Diff':10s} {'Status'}"
    print(hdr)
    print("-" * 95)

    all_passed = True
    for r in results_rows:
        b = r["bearing"]
        diff = r["diff_first15"]
        passed = diff <= 0.005
        if not passed:
            all_passed = False
        status_str = "PASS" if passed else "FAIL (>0.005)"
        line = (
            f"{b:8s} {r['group']:10s} {r['full_windows']:<10d} {r['flagged_fraction_full']:<10.4f} "
            f"{r['share_recordings_alarm']:<12.4f} {r['flagged_fraction_first15']:<10.4f} "
            f"{r['baseline_flagged_fraction']:<10.4f} {diff:<10.6f} {status_str}"
        )
        print(line)

    print("-" * 95)
    max_diff = max(regression_diffs.values())
    print(f"Max difference on first 15 windows: {max_diff:.6f} (tolerance <= 0.005)")
    print(f"Regression Check Verdict: {'PASSED (Exact match within tolerance)' if all_passed else 'FAILED'}")
    print(f"Saved evaluation output to: {OUT_CSV}")


if __name__ == "__main__":
    main()
