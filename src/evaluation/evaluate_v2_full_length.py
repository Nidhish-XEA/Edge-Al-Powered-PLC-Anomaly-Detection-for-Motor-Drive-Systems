"""Evaluate deployed v1 EdgeEngine, Candidate C1, and Candidate C4 on full-length recordings.

Evaluates all 16 P2 test bearings across all 80 recordings (~20,480 windows).
Saves results/metrics/improvement_v2_full_length.csv.
"""
from __future__ import annotations

import csv
import json
import math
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
NPZ_DATA = ROOT / "data" / "processed" / "windows" / "windows_v1.npz"
OUT_CSV = ROOT / "results" / "metrics" / "improvement_v2_full_length.csv"

CONDITIONS = ["N09_M07_F10", "N15_M07_F10", "N15_M01_F10", "N15_M07_F04"]


def load_k004_c1_thresholds() -> dict[str, float]:
    """Compute condition-specific thresholds for C1 from healthy validation bearing K004 (95th percentile of v1 scores)."""
    d = np.load(NPZ_DATA, allow_pickle=False)
    X_ALL = d["X"]
    NAMES = [str(n) for n in d["feature_names"]]
    BEAR = d["bearing"].astype(str)
    COND = d["condition"].astype(str)

    vib_indices = [i for i, n in enumerate(NAMES) if n.startswith("vibration_1__")]
    log_mask = np.array(["__band_" in n for n in np.array(NAMES)[vib_indices]], dtype=bool)

    m_tr_h = np.isin(BEAR, ["K001", "K002", "K003"])
    m_val_h = BEAR == "K004"

    Z = X_ALL[:, vib_indices].astype(np.float64)
    Z[:, log_mask] = np.log10(Z[:, log_mask] + 1e-12)

    from sklearn.preprocessing import StandardScaler
    from sklearn.covariance import LedoitWolf

    sc = StandardScaler().fit(Z[m_tr_h])
    lw = LedoitWolf().fit(sc.transform(Z[m_tr_h]))
    s_val = np.sqrt(lw.mahalanobis(sc.transform(Z[m_val_h])))
    cond_val = COND[m_val_h]

    thrs = {}
    for c in CONDITIONS:
        mc = cond_val == c
        thrs[c] = float(np.quantile(s_val[mc], 0.95))
    return thrs



def wilson_interval(k: int, n: int, conf: float = 0.95) -> tuple[float, float]:
    """Calculate Wilson score interval for a binomial proportion."""
    if n == 0:
        return (0.0, 0.0)
    z = 1.959963984540054
    p = k / n
    denom = 1.0 + (z**2) / n
    center = (p + (z**2) / (2 * n)) / denom
    margin = (z * math.sqrt((p * (1.0 - p) + (z**2) / (4 * n)) / n)) / denom
    return (max(0.0, center - margin), min(1.0, center + margin))


def run_evaluation() -> tuple[list[dict], dict, dict]:
    with open(SPLIT_PATH, "r", encoding="utf-8") as fh:
        split = json.load(fh)
    test_bearings = sorted(split["test"]["bearings"])

    with open(INDEX_PATH, "r", encoding="utf-8") as fh:
        all_rows = list(csv.DictReader(fh))

    test_files = [r for r in all_rows if r["bearing"] in test_bearings]
    test_files.sort(key=lambda r: (r["bearing"], r["file"]))

    c1_thrs = load_k004_c1_thresholds()
    print("Computed C1 thresholds from K004 validation:")
    for cond_k, thr_v in c1_thrs.items():
        print(f"  {cond_k}: {thr_v:.4f}")

    engine_v1 = EdgeEngine(V1_MODEL)
    engine_v2 = EdgeEngineV2(V2_MODEL)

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

        thr_c1 = c1_thrs.get(cond, 18.95)

        for w1, w2 in zip(v1_wins, v2_wins):
            s1 = w1["anomaly_score"]
            s2 = w2["anomaly_score"]
            thr_c4 = w2["threshold"]

            # v1 global using deployed EdgeEngine threshold
            if s1 > engine_v1.threshold:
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

    rows_out = []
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

        row_dict = {
            "bearing": b,
            "group": grp,
            "total_windows": tot,
            "v1_flagged": round(f_v1, 4),
            "v1_detected": d_v1,
            "c1_flagged": round(f_c1, 4),
            "c1_detected": d_c1,
            "c4_flagged": round(f_c4, 4),
            "c4_detected": d_c4,
        }
        for c in CONDITIONS:
            ctot = st["by_cond"][c]["total"]
            row_dict[f"v1_cond_{c}"] = round(st["by_cond"][c]["v1_above"] / ctot, 4) if ctot else 0.0
            row_dict[f"c1_cond_{c}"] = round(st["by_cond"][c]["c1_above"] / ctot, 4) if ctot else 0.0
            row_dict[f"c4_cond_{c}"] = round(st["by_cond"][c]["c4_above"] / ctot, 4) if ctot else 0.0

        rows_out.append(row_dict)

    return rows_out, stats, {"test_files_count": len(test_files), "elapsed_s": time.time() - t0}


def main() -> None:
    print("=" * 110)
    print("PRIMARY DEFINITION EVALUATION ON FULL-LENGTH RECORDINGS (ALL 80 RECORDINGS PER BEARING)")
    print("=" * 110)

    rows_out, stats, meta = run_evaluation()
    print(f"Total test recordings processed: {meta['test_files_count']} in {meta['elapsed_s']:.1f}s")

    # 1. 16-row per-bearing comparison table
    print("\n" + "=" * 120)
    print(f"{'Bearing':8s} {'Group':10s} {'Full Win':10s} {'v1 Flagged':12s} {'v1 Det':8s} {'C1 Flagged':12s} {'C1 Det':8s} {'C4 Flagged':12s} {'C4 Det':8s}")
    print("-" * 120)

    n_real = 14
    det_v1 = sum(1 for r in rows_out if r["group"] == "real" and r["v1_detected"])
    det_c1 = sum(1 for r in rows_out if r["group"] == "real" and r["c1_detected"])
    det_c4 = sum(1 for r in rows_out if r["group"] == "real" and r["c4_detected"])

    for r in rows_out:
        print(f"{r['bearing']:8s} {r['group']:10s} {r['total_windows']:<10d} {r['v1_flagged']:<12.4f} {str(r['v1_detected']):<8s} {r['c1_flagged']:<12.4f} {str(r['c1_detected']):<8s} {r['c4_flagged']:<12.4f} {str(r['c4_detected']):<8s}")

    print("-" * 120)

    # Wilson intervals
    w_v1_lo, w_v1_hi = wilson_interval(det_v1, n_real)
    w_c1_lo, w_c1_hi = wilson_interval(det_c1, n_real)
    w_c4_lo, w_c4_hi = wilson_interval(det_c4, n_real)

    print("REAL-DAMAGE DETECTED COUNTS WITH WILSON 95% INTERVALS (N=14):")
    print(f"  Baseline v1     : {det_v1}/{n_real} ({det_v1/n_real:.1%}), Wilson 95% CI: [{w_v1_lo:.4f}, {w_v1_hi:.4f}]")
    print(f"  Candidate C1    : {det_c1}/{n_real} ({det_c1/n_real:.1%}), Wilson 95% CI: [{w_c1_lo:.4f}, {w_c1_hi:.4f}]")
    print(f"  Primary v2 (C4) : {det_c4}/{n_real} ({det_c4/n_real:.1%}), Wilson 95% CI: [{w_c4_lo:.4f}, {w_c4_hi:.4f}]")

    # Healthy false alarm fractions
    k005 = next(r for r in rows_out if r["bearing"] == "K005")
    k006 = next(r for r in rows_out if r["bearing"] == "K006")
    print("\nHEALTHY FALSE-ALARM FRACTIONS (TEST BEARINGS K005, K006):")
    print(f"  K005: v1={k005['v1_flagged']:.4f}, C1={k005['c1_flagged']:.4f}, C4={k005['c4_flagged']:.4f}")
    print(f"  K006: v1={k006['v1_flagged']:.4f}, C1={k006['c1_flagged']:.4f}, C4={k006['c4_flagged']:.4f}")

    # Per-condition breakdown for the 5 missed bearings
    missed_bearings = ["KA15", "KA30", "KB27", "KI04", "KI21"]
    print("\n" + "=" * 120)
    print("PER-CONDITION FLAGGED FRACTIONS FOR THE 5 MISSED BEARINGS (KA15, KA30, KB27, KI04, KI21)")
    print("=" * 120)
    hdr = f"{'Bearing':8s} {'Model':16s} " + " ".join(f"{c:>18s}" for c in CONDITIONS) + f" {'Overall':>12s}"
    print(hdr)
    print("-" * 120)

    for b in missed_bearings:
        r = next(row for row in rows_out if row["bearing"] == b)
        # v1 row
        v1_str = " ".join(f"{r[f'v1_cond_{c}']:18.4f}" for c in CONDITIONS)
        print(f"{b:8s} {'Baseline v1':16s} {v1_str} {r['v1_flagged']:12.4f}")
        # C1 row
        c1_str = " ".join(f"{r[f'c1_cond_{c}']:18.4f}" for c in CONDITIONS)
        print(f"{b:8s} {'Candidate C1':16s} {c1_str} {r['c1_flagged']:12.4f}")
        # C4 row
        c4_str = " ".join(f"{r[f'c4_cond_{c}']:18.4f}" for c in CONDITIONS)
        print(f"{b:8s} {'Primary v2 (C4)':16s} {c4_str} {r['c4_flagged']:12.4f}")
        print("-" * 120)

    # Save to CSV
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows_out).to_csv(OUT_CSV, index=False)
    print(f"\nSaved full-length results to {OUT_CSV}")


if __name__ == "__main__":
    main()
