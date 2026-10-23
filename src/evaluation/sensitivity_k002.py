"""Task B – K002 Sensitivity Analysis (Exploratory).

Evaluates the sensitivity of the vibration-only Mahalanobis detector to bearing K002:
  Variant (i)   : Standard baseline (K002 included as in default split).
  Variant (ii)  : K002 excluded from TEST evaluation metrics only.
  Variant (iii) : K002 removed from every role (train/val/test); folds retrained without K002.

Reports AUROC (all, artificial, real), test FAR, and bearing-level detected counts
(>= 50% windows flagged) across P1 (mean +/- sample std with ddof=1, n=3 folds) and P2.
"""
from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
from sklearn.covariance import LedoitWolf
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

WINDOWS_NPZ = ROOT / "data" / "processed" / "windows" / "windows_v1.npz"
SPLITS_DIR = ROOT / "data" / "processed" / "metadata" / "splits"
OUT_CSV = ROOT / "results" / "metrics" / "sensitivity_k002.csv"
OUT_JSON = ROOT / "results" / "metrics" / "sensitivity_k002.json"

THR_Q = 0.95


def load_split(path: Path) -> dict[str, set[str]]:
    raw = json.load(path.open(encoding="utf-8"))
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
        raise ValueError(f"Unexpected split structure in {path.name}")
    return {s: set(bearings(raw[s])) for s in ("train", "val", "test")}


def auc(s_h: np.ndarray, s_f: np.ndarray) -> float:
    if len(s_h) == 0 or len(s_f) == 0:
        return float("nan")
    y = np.r_[np.zeros(len(s_h)), np.ones(len(s_f))]
    return float(roc_auc_score(y, np.r_[s_h, s_f]))


def evaluate_split(
    sp: dict[str, set[str]],
    X_ALL: np.ndarray,
    BEAR: np.ndarray,
    GROUP: np.ndarray,
    vib_indices: list[int],
    log_mask: np.ndarray,
    exclude_test_k002: bool = False,
    exclude_all_k002: bool = False,
) -> dict[str, Any]:
    train_b = set(sp["train"])
    val_b = set(sp["val"])
    test_b = set(sp["test"])

    if exclude_all_k002:
        train_b.discard("K002")
        val_b.discard("K002")
        test_b.discard("K002")

    tr_mask = np.isin(BEAR, list(train_b)) & (GROUP == "healthy")
    va_mask = np.isin(BEAR, list(val_b)) & (GROUP == "healthy")
    te_mask = np.isin(BEAR, list(test_b))

    if exclude_test_k002 and not exclude_all_k002:
        te_mask = te_mask & (BEAR != "K002")

    # Transform features
    def prep(m):
        z = X_ALL[m][:, vib_indices].astype(np.float64)
        z[:, log_mask] = np.log10(z[:, log_mask] + 1e-12)
        return z

    Ztr = prep(tr_mask)
    Zva = prep(va_mask)
    Zte = prep(te_mask)

    sc = StandardScaler().fit(Ztr)
    A_tr = sc.transform(Ztr)
    lw = LedoitWolf().fit(A_tr)

    s_va = np.sqrt(lw.mahalanobis(sc.transform(Zva)))
    s_te = np.sqrt(lw.mahalanobis(sc.transform(Zte)))

    thr = float(np.quantile(s_va, THR_Q))
    flag = s_te > thr

    gte = GROUP[te_mask]
    bte = BEAR[te_mask]

    h = (gte == "healthy")
    a = (gte == "artificial")
    r = (gte == "real")

    # Bearing-level counts (>= 50% windows flagged)
    unique_bearings = sorted(set(bte))
    h_detected, h_total = 0, 0
    a_detected, a_total = 0, 0
    r_detected, r_total = 0, 0

    for b in unique_bearings:
        mb = (bte == b)
        frac = float(flag[mb].mean())
        grp = gte[mb][0]
        detected = (frac >= 0.5)
        if grp == "healthy":
            h_total += 1
            if detected:
                h_detected += 1
        elif grp == "artificial":
            a_total += 1
            if detected:
                a_detected += 1
        elif grp == "real":
            r_total += 1
            if detected:
                r_detected += 1

    return {
        "n_train_h": int(tr_mask.sum()),
        "n_val_h": int(va_mask.sum()),
        "n_test_total": int(te_mask.sum()),
        "threshold": thr,
        "auroc_all": auc(s_te[h], s_te[~h]),
        "auroc_artificial": auc(s_te[h], s_te[a]),
        "auroc_real": auc(s_te[h], s_te[r]),
        "far_test_healthy": float(flag[h].mean()) if h.any() else float("nan"),
        "recall_artificial": float(flag[a].mean()) if a.any() else float("nan"),
        "recall_real": float(flag[r].mean()) if r.any() else float("nan"),
        "bearing_counts": {
            "healthy_false_alarm": f"{h_detected}/{h_total}",
            "artificial_detected": f"{a_detected}/{a_total}",
            "real_detected": f"{r_detected}/{r_total}",
        },
    }


def main() -> None:
    print("=========================================================================================")
    print("  EXPLORATORY ANALYSIS: K002 SENSITIVITY (Vibration Mahalanobis)")
    print("  Note: n=3 folds for P1 is tiny; sample standard deviation with ddof=1 is reported.")
    print("  Notice: K002 is retained in the default deployed model pipeline.")
    print("=========================================================================================\n")

    d = np.load(WINDOWS_NPZ, allow_pickle=False)
    X_ALL = d["X"]
    NAMES = [str(n) for n in d["feature_names"]]
    BEAR = d["bearing"].astype(str)
    GROUP = d["group"].astype(str)

    vib_indices = [i for i, n in enumerate(NAMES) if n.startswith("vibration_1__")]
    vib_names = [NAMES[i] for i in vib_indices]
    log_mask = np.array(["__band_" in n for n in vib_names], dtype=bool)

    p1_files = sorted(SPLITS_DIR.glob("p1_fold*.json"))
    p2_file = SPLITS_DIR / "p2.json"

    variants = [
        ("(i) Default (baseline)", False, False),
        ("(ii) Exclude K002 from TEST only", True, False),
        ("(iii) Exclude K002 from ALL roles", False, True),
    ]

    all_results = {}

    for var_name, ex_test, ex_all in variants:
        var_res = {"p1_folds": [], "p2": {}}

        # P1 folds
        for pf in p1_files:
            sp = load_split(pf)
            res = evaluate_split(sp, X_ALL, BEAR, GROUP, vib_indices, log_mask, ex_test, ex_all)
            res["fold"] = pf.stem
            var_res["p1_folds"].append(res)

        # P2 split
        sp2 = load_split(p2_file)
        res2 = evaluate_split(sp2, X_ALL, BEAR, GROUP, vib_indices, log_mask, ex_test, ex_all)
        res2["split"] = "p2"
        var_res["p2"] = res2

        all_results[var_name] = var_res

    # Print summary table
    print(f"{'Variant':35s} {'Split':5s} {'AUROC All':16s} {'AUROC Art':16s} {'AUROC Real':16s} {'FAR Healthy':14s} {'Art Detected':14s} {'Real Detected':14s}")
    print("-" * 135)

    summary_rows = []

    for var_name, var_res in all_results.items():
        # P1 summary (mean +/- sample std ddof=1)
        p1_f = var_res["p1_folds"]
        p1_auroc_all = [f["auroc_all"] for f in p1_f]
        p1_auroc_art = [f["auroc_artificial"] for f in p1_f]
        p1_auroc_real = [f["auroc_real"] for f in p1_f]
        p1_far = [f["far_test_healthy"] for f in p1_f]

        def fmt_m_sd(arr):
            v = np.array(arr, dtype=float)
            m = np.nanmean(v)
            sd = np.nanstd(v, ddof=1) if len(v) > 1 else 0.0
            return f"{m:6.3f} +/- {sd:5.3f}"

        # Count bearing detections across folds
        art_det_str = p1_f[0]["bearing_counts"]["artificial_detected"]
        real_det_str = p1_f[0]["bearing_counts"]["real_detected"]

        print(f"{var_name:35s} {'P1':5s} {fmt_m_sd(p1_auroc_all):16s} {fmt_m_sd(p1_auroc_art):16s} {fmt_m_sd(p1_auroc_real):16s} {fmt_m_sd(p1_far):14s} {art_det_str:14s} {real_det_str:14s}")

        # P2 summary
        p2 = var_res["p2"]
        p2_all = f"{p2['auroc_all']:6.3f}"
        p2_art = f"{p2['auroc_artificial']:6.3f}" if not np.isnan(p2['auroc_artificial']) else "   nan"
        p2_real = f"{p2['auroc_real']:6.3f}"
        p2_far = f"{p2['far_test_healthy']:6.3f}"
        p2_art_det = p2["bearing_counts"]["artificial_detected"]
        p2_real_det = p2["bearing_counts"]["real_detected"]

        print(f"{'':35s} {'P2':5s} {p2_all:16s} {p2_art:16s} {p2_real:16s} {p2_far:14s} {p2_art_det:14s} {p2_real_det:14s}")
        print("-" * 135)

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    with OUT_JSON.open("w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nSaved detailed sensitivity results to: {OUT_JSON}")


if __name__ == "__main__":
    main()
