"""Stage 6a: healthy-only anomaly-detection baselines on the bearing-grouped splits.

Run from the project root:   python src/training/baseline_anomaly.py
Needs:  pip install scikit-learn
Reads:  data/processed/windows/windows_v1.npz, data/processed/metadata/splits/*.json
Writes: results/metrics/baseline_anomaly_v1.json, ..._per_bearing.csv

Protocol: fit scaler + model on HEALTHY windows of the train bearings only;
threshold = quantile of scores on HEALTHY validation bearings (never faulty data);
test = all windows of the test bearings. No test data is used for any choice.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
from sklearn.covariance import LedoitWolf
from sklearn.ensemble import IsolationForest
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
NPZ = ROOT / "data" / "processed" / "windows" / "windows_v1.npz"
SPLITS = ROOT / "data" / "processed" / "metadata" / "splits"
OUT = ROOT / "results" / "metrics"
OUT.mkdir(parents=True, exist_ok=True)
THR_Q = 0.95
SEED = 0

d = np.load(NPZ, allow_pickle=False)
X_ALL, NAMES = d["X"], [str(n) for n in d["feature_names"]]
BEAR, GROUP = d["bearing"].astype(str), d["group"].astype(str)

FEATURE_SETS = {
    "vibration": [i for i, n in enumerate(NAMES) if n.startswith("vibration_1__")],
    "current": [i for i, n in enumerate(NAMES) if n.startswith("phase_current")],
    "fusion": list(range(len(NAMES))),
}
LOG_COLS = [i for i, n in enumerate(NAMES) if "__band_" in n]


def load_split(path: Path) -> dict[str, set[str]]:
    raw = json.load(open(path, encoding="utf-8"))

    def bearings(v):
        if isinstance(v, list):
            return v
        if isinstance(v, dict):
            for k in ("bearings", "bearing_ids", "ids"):
                if k in v:
                    return v[k]
            for val in v.values():
                if isinstance(val, list) and val and isinstance(val[0], str):
                    return val
        raise ValueError(f"cannot read bearings from {path.name}: {str(v)[:200]}")

    if "train" not in raw:
        raise ValueError(f"unexpected split layout in {path.name}: keys={list(raw)}")
    return {s: set(bearings(raw[s])) for s in ("train", "val", "test")}


def transform(X, cols):
    Z = X[:, cols].astype(np.float64)
    for j, c in enumerate(cols):
        if c in LOG_COLS:
            Z[:, j] = np.log10(Z[:, j] + 1e-12)
    return Z


def fit_score(model_name, Ztr, Zs):
    sc = StandardScaler().fit(Ztr)
    A = sc.transform(Ztr)
    if model_name == "mahalanobis":
        m = LedoitWolf().fit(A)
        return [np.sqrt(m.mahalanobis(sc.transform(Z))) for Z in Zs]
    m = IsolationForest(n_estimators=200, random_state=SEED, n_jobs=-1).fit(A)
    return [-m.score_samples(sc.transform(Z)) for Z in Zs]


def auc(s_h, s_f):
    if len(s_h) == 0 or len(s_f) == 0:
        return float("nan")
    y = np.r_[np.zeros(len(s_h)), np.ones(len(s_f))]
    return float(roc_auc_score(y, np.r_[s_h, s_f]))


def run_split(name, sp, rows, results):
    tr = np.isin(BEAR, list(sp["train"])) & (GROUP == "healthy")
    va = np.isin(BEAR, list(sp["val"])) & (GROUP == "healthy")
    te = np.isin(BEAR, list(sp["test"]))
    assert not (set(sp["train"]) & set(sp["test"])) and not (set(sp["val"]) & set(sp["test"]))
    gte, bte = GROUP[te], BEAR[te]
    for fs_name, cols in FEATURE_SETS.items():
        Ztr, Zva, Zte = (transform(X_ALL[m], cols) for m in (tr, va, te))
        for model in ("mahalanobis", "iforest"):
            s_va, s_te = fit_score(model, Ztr, [Zva, Zte])
            thr = float(np.quantile(s_va, THR_Q))
            flag = s_te > thr
            h, a, r = (gte == "healthy"), (gte == "artificial"), (gte == "real")
            res = {
                "split": name, "feature_set": fs_name, "model": model, "thr": thr,
                "n_train_h": int(tr.sum()), "n_val_h": int(va.sum()),
                "auroc_all": auc(s_te[h], s_te[~h]),
                "auroc_artificial": auc(s_te[h], s_te[a]),
                "auroc_real": auc(s_te[h], s_te[r]),
                "far_test_healthy": float(flag[h].mean()) if h.any() else float("nan"),
                "recall_artificial": float(flag[a].mean()) if a.any() else float("nan"),
                "recall_real": float(flag[r].mean()) if r.any() else float("nan"),
            }
            results.append(res)
            for b in sorted(set(bte)):
                mb = bte == b
                rows.append([name, fs_name, model, b, gte[mb][0], int(mb.sum()),
                             round(float(flag[mb].mean()), 4)])


def main():
    results, rows = [], []
    for f in sorted(SPLITS.glob("p1_fold*.json")) + sorted(SPLITS.glob("p2*.json")):
        print("split:", f.name)
        run_split(f.stem, load_split(f), rows, results)

    (OUT / "baseline_anomaly_v1.json").write_text(json.dumps(results, indent=1), encoding="utf-8")
    with open(OUT / "baseline_anomaly_v1_per_bearing.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["split", "feature_set", "model", "bearing", "group", "n_windows", "flagged_fraction"])
        w.writerows(rows)

    keys = ["auroc_all", "auroc_artificial", "auroc_real", "far_test_healthy",
            "recall_artificial", "recall_real"]
    print(f"\nthreshold = {THR_Q:.0%} quantile of healthy-VALIDATION scores (target FAR ~{1-THR_Q:.0%})")
    print("P1 = mean over 3 folds (+/- std); P2 = single split. nan = group absent from that test set.\n")
    print(f"{'protocol':8s} {'features':10s} {'model':12s} " + " ".join(f"{k[:14]:>16s}" for k in keys))
    for proto, pick in (("P1", lambda r: r["split"].startswith("p1")), ("P2", lambda r: r["split"].startswith("p2"))):
        for fs_name in FEATURE_SETS:
            for model in ("mahalanobis", "iforest"):
                rs = [r for r in results if pick(r) and r["feature_set"] == fs_name and r["model"] == model]
                if not rs:
                    continue
                cells = []
                for k in keys:
                    v = np.array([r[k] for r in rs], dtype=float)
                    cells.append(f"{np.nanmean(v):6.3f}+/-{np.nanstd(v):5.3f}" if len(v) > 1
                                 else f"{v[0]:16.3f}")
                print(f"{proto:8s} {fs_name:10s} {model:12s} " + " ".join(f"{c:>16s}" for c in cells))
    print("\nsaved:", OUT / "baseline_anomaly_v1.json")


if __name__ == "__main__":
    main()