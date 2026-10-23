"""Stage 6b: bearing-level view of the baseline results (no retraining).
Run:  python src/training/analyze_baseline.py
Reads results/metrics/baseline_anomaly_v1_per_bearing.csv
flagged = share of a bearing's test windows scored above the healthy-validation threshold.
"""
import csv
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CSV = ROOT / "results" / "metrics" / "baseline_anomaly_v1_per_bearing.csv"
rows = list(csv.DictReader(open(CSV, encoding="utf-8")))
ORDER = {"healthy": 0, "artificial": 1, "real": 2}
SETS = ("vibration", "current", "fusion")


def build(prefix, model):
    d, grp = defaultdict(dict), {}
    for r in rows:
        if r["model"] == model and r["split"].startswith(prefix):
            d[r["bearing"]][r["feature_set"]] = float(r["flagged_fraction"])
            grp[r["bearing"]] = r["group"]
    return d, grp


for prefix, title in (("p1", "P1 (each bearing is tested exactly once across the 3 folds)"),
                      ("p2", "P2 (train healthy+artificial, test real + 2 healthy)")):
    for model in ("mahalanobis",):
        d, grp = build(prefix, model)
        print(f"\n=== {title} | model={model} ===")
        print(f"{'bearing':8s} {'group':11s} " + " ".join(f"{s:>10s}" for s in SETS))
        for b in sorted(d, key=lambda x: (ORDER[grp[x]], x)):
            print(f"{b:8s} {grp[b]:11s} " + " ".join(f"{d[b].get(s, float('nan')):10.2f}" for s in SETS))
        print("\nbearing-level summary (bearing counts as detected / false alarm if >=50% of its windows flagged):")
        for s in SETS:
            parts = []
            for g in ("healthy", "artificial", "real"):
                bs = [b for b in d if grp[b] == g and s in d[b]]
                if bs:
                    n = sum(d[b][s] >= 0.5 for b in bs)
                    label = "false-alarm bearings" if g == "healthy" else "detected"
                    parts.append(f"{g}: {n}/{len(bs)} {label}")
            print(f"  {s:10s} " + " | ".join(parts))