"""Task C – Bearing-Level Uncertainty and Bootstrap Confidence Intervals.

Implements:
  1. Wilson 95% Score Intervals for bearing-level detection and false alarm counts
     (bearing flagged rule: >= 50% of windows above threshold).
  2. Stratified Percentile Bootstrap (2,000 resamples, fixed seed) for AUROC
     resampling at the BEARING level (not window level), reporting 95% CIs
     for P1 and P2 across vibration, current, and fusion feature sets.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
from sklearn.covariance import LedoitWolf
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

WINDOWS_NPZ = ROOT / "data" / "processed" / "windows" / "windows_v1.npz"
SPLITS_DIR = ROOT / "data" / "processed" / "metadata" / "splits"
PER_BEARING_CSV = ROOT / "results" / "metrics" / "baseline_anomaly_v1_per_bearing.csv"
OUT_JSON = ROOT / "results" / "metrics" / "bootstrap_ci.json"

BOOTSTRAP_RESAMPLES = 2000
BOOTSTRAP_SEED = 42
THR_Q = 0.95


def wilson_score_interval(k: int, n: int, confidence: float = 0.95) -> tuple[float, float]:
    """Compute Wilson score interval for proportion k / n."""
    if n == 0:
        return (float("nan"), float("nan"))
    z = 1.95996  # 95% confidence
    p = k / n
    denom = 1.0 + (z ** 2) / n
    center = (p + (z ** 2) / (2 * n)) / denom
    margin = (z * math.sqrt((p * (1.0 - p) + (z ** 2) / (4 * n)) / n)) / denom
    return (max(0.0, center - margin), min(1.0, center + margin))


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


def transform(X: np.ndarray, cols: list[int], log_cols: set[int]) -> np.ndarray:
    Z = X[:, cols].astype(np.float64, copy=True)
    for j, c in enumerate(cols):
        if c in log_cols:
            Z[:, j] = np.log10(Z[:, j] + 1e-12)
    return Z


def compute_wilson_intervals(df_bearing: pd.DataFrame) -> dict[str, Any]:
    """Compute Wilson 95% intervals for bearing detection counts (rule: flagged_fraction >= 0.5)."""
    results = {}
    # Focus on Mahalanobis model across splits and feature sets
    sub = df_bearing[df_bearing["model"] == "mahalanobis"]

    for (split, fs_name), group in sub.groupby(["split", "feature_set"]):
        key = f"{split}_{fs_name}"
        res_group = {}
        for grp_name in ["healthy", "artificial", "real"]:
            grp_data = group[group["group"] == grp_name]
            n_total = len(grp_data)
            n_detected = int((grp_data["flagged_fraction"] >= 0.5).sum())
            low, high = wilson_score_interval(n_detected, n_total)
            res_group[grp_name] = {
                "detected": n_detected,
                "total": n_total,
                "proportion": round(n_detected / n_total, 4) if n_total > 0 else float("nan"),
                "wilson_95_ci": [round(low, 4), round(high, 4)],
            }
        results[key] = res_group
    return results


def run_bearing_bootstrap(
    X_ALL: np.ndarray,
    NAMES: list[str],
    BEAR: np.ndarray,
    GROUP: np.ndarray,
    n_resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """Stratified percentile bootstrap for AUROC resampling BEARINGS (not windows)."""
    rng = np.random.RandomState(seed)

    feature_sets = {
        "vibration": [i for i, n in enumerate(NAMES) if n.startswith("vibration_1__")],
        "current": [i for i, n in enumerate(NAMES) if n.startswith("phase_current")],
        "fusion": list(range(len(NAMES))),
    }
    log_cols = set(i for i, n in enumerate(NAMES) if "__band_" in n)

    splits = {
        "p1_fold0": SPLITS_DIR / "p1_fold0.json",
        "p1_fold1": SPLITS_DIR / "p1_fold1.json",
        "p1_fold2": SPLITS_DIR / "p1_fold2.json",
        "p2": SPLITS_DIR / "p2.json",
    }

    bootstrap_results = {}

    for split_name, split_path in splits.items():
        sp = load_split(split_path)
        tr_mask = np.isin(BEAR, list(sp["train"])) & (GROUP == "healthy")
        va_mask = np.isin(BEAR, list(sp["val"])) & (GROUP == "healthy")
        te_mask = np.isin(BEAR, list(sp["test"]))

        gte, bte = GROUP[te_mask], BEAR[te_mask]

        # Group bearings in test set
        healthy_bearings = sorted(list(set(bte[gte == "healthy"])))
        art_bearings = sorted(list(set(bte[gte == "artificial"])))
        real_bearings = sorted(list(set(bte[gte == "real"])))
        all_dam_bearings = sorted(list(set(bte[gte != "healthy"])))

        split_dict = {
            "n_healthy_bearings": len(healthy_bearings),
            "n_artificial_bearings": len(art_bearings),
            "n_real_bearings": len(real_bearings),
            "features": {},
        }

        for fs_name, cols in feature_sets.items():
            Ztr = transform(X_ALL[tr_mask], cols, log_cols)
            Zva = transform(X_ALL[va_mask], cols, log_cols)
            Zte = transform(X_ALL[te_mask], cols, log_cols)

            sc = StandardScaler().fit(Ztr)
            lw = LedoitWolf().fit(sc.transform(Ztr))

            s_te = np.sqrt(lw.mahalanobis(sc.transform(Zte)))

            # Pre-collect window scores per bearing
            bearing_scores = {}
            for b in set(bte):
                mb = (bte == b)
                bearing_scores[b] = s_te[mb]

            # Original AUROC point estimate
            h_scores = np.concatenate([bearing_scores[b] for b in healthy_bearings]) if healthy_bearings else np.array([])
            all_dam_scores = np.concatenate([bearing_scores[b] for b in all_dam_bearings]) if all_dam_bearings else np.array([])
            art_scores = np.concatenate([bearing_scores[b] for b in art_bearings]) if art_bearings else np.array([])
            real_scores = np.concatenate([bearing_scores[b] for b in real_bearings]) if real_bearings else np.array([])

            def safe_auc(s_h, s_f):
                if len(s_h) == 0 or len(s_f) == 0:
                    return float("nan")
                y = np.r_[np.zeros(len(s_h)), np.ones(len(s_f))]
                return float(roc_auc_score(y, np.r_[s_h, s_f]))

            base_auc_all = safe_auc(h_scores, all_dam_scores)
            base_auc_art = safe_auc(h_scores, art_scores)
            base_auc_real = safe_auc(h_scores, real_scores)

            # Bearing-level bootstrap resampling
            boot_auc_all = []
            boot_auc_art = []
            boot_auc_real = []

            for _ in range(n_resamples):
                # Resample healthy bearings with replacement
                resamp_h = rng.choice(healthy_bearings, size=len(healthy_bearings), replace=True)
                s_h_boot = np.concatenate([bearing_scores[b] for b in resamp_h])

                # Resample all damaged bearings
                resamp_dam = rng.choice(all_dam_bearings, size=len(all_dam_bearings), replace=True)
                s_dam_boot = np.concatenate([bearing_scores[b] for b in resamp_dam])
                boot_auc_all.append(safe_auc(s_h_boot, s_dam_boot))

                # Artificial (if present)
                if art_bearings:
                    resamp_art = rng.choice(art_bearings, size=len(art_bearings), replace=True)
                    s_art_boot = np.concatenate([bearing_scores[b] for b in resamp_art])
                    boot_auc_art.append(safe_auc(s_h_boot, s_art_boot))

                # Real (if present)
                if real_bearings:
                    resamp_real = rng.choice(real_bearings, size=len(real_bearings), replace=True)
                    s_real_boot = np.concatenate([bearing_scores[b] for b in resamp_real])
                    boot_auc_real.append(safe_auc(s_h_boot, s_real_boot))

            def get_ci(arr):
                valid = [x for x in arr if not math.isnan(x)]
                if not valid:
                    return [float("nan"), float("nan")]
                return [round(float(np.percentile(valid, 2.5)), 4), round(float(np.percentile(valid, 97.5)), 4)]

            split_dict["features"][fs_name] = {
                "auroc_all": {"point": round(base_auc_all, 4), "ci_95": get_ci(boot_auc_all)},
                "auroc_artificial": {"point": round(base_auc_art, 4), "ci_95": get_ci(boot_auc_art)},
                "auroc_real": {"point": round(base_auc_real, 4), "ci_95": get_ci(boot_auc_real)},
            }

        bootstrap_results[split_name] = split_dict

    return bootstrap_results


def main() -> None:
    print("=========================================================================================")
    print("  BEARING-LEVEL UNCERTAINTY & STRATIFIED BEARING BOOTSTRAP (2,000 RESAMPLES)")
    print("  Resampling performed strictly at the BEARING level (clusters of windows).")
    print("=========================================================================================\n")

    d = np.load(WINDOWS_NPZ, allow_pickle=False)
    X_ALL = d["X"]
    NAMES = [str(n) for n in d["feature_names"]]
    BEAR = d["bearing"].astype(str)
    GROUP = d["group"].astype(str)

    # 1. Wilson score intervals
    df_bearing = pd.read_csv(PER_BEARING_CSV)
    wilson_res = compute_wilson_intervals(df_bearing)

    # 2. Stratified bearing bootstrap
    boot_res = run_bearing_bootstrap(X_ALL, NAMES, BEAR, GROUP)

    # Print Wilson Intervals Summary
    print("--- 1. WILSON 95% INTERVALS FOR BEARING-LEVEL DETECTION (RULE: >= 50% FLAGGED) ---")
    print(f"{'Split / Feature':25s} {'Healthy False Alarm':32s} {'Artificial Detected':32s} {'Real Detected':32s}")
    print("-" * 125)
    for k, v in wilson_res.items():
        if "mahalanobis" in k or True:
            h = v["healthy"]
            a = v["artificial"]
            r = v["real"]
            h_str = f"{h['detected']}/{h['total']} ({h['proportion']:.2f}) CI: [{h['wilson_95_ci'][0]:.2f}, {h['wilson_95_ci'][1]:.2f}]"
            a_str = f"{a['detected']}/{a['total']} ({a['proportion']:.2f}) CI: [{a['wilson_95_ci'][0]:.2f}, {a['wilson_95_ci'][1]:.2f}]" if a['total'] > 0 else "0/0 (nan)"
            r_str = f"{r['detected']}/{r['total']} ({r['proportion']:.2f}) CI: [{r['wilson_95_ci'][0]:.2f}, {r['wilson_95_ci'][1]:.2f}]"
            print(f"{k:25s} {h_str:32s} {a_str:32s} {r_str:32s}")

    print("\n--- 2. STRATIFIED BEARING-LEVEL BOOTSTRAP 95% CIs FOR AUROC (2,000 RESAMPLES) ---")
    print(f"{'Split':10s} {'Features':10s} {'Bearings (H/A/R)':18s} {'AUROC All (95% CI)':26s} {'AUROC Art (95% CI)':26s} {'AUROC Real (95% CI)':26s}")
    print("-" * 125)

    for sp_name, sdata in boot_res.items():
        n_h = sdata["n_healthy_bearings"]
        n_a = sdata["n_artificial_bearings"]
        n_r = sdata["n_real_bearings"]
        b_counts = f"{n_h}H / {n_a}A / {n_r}R"
        for fs_name, fmetrics in sdata["features"].items():
            all_m = fmetrics["auroc_all"]
            art_m = fmetrics["auroc_artificial"]
            real_m = fmetrics["auroc_real"]

            all_str = f"{all_m['point']:.3f} [{all_m['ci_95'][0]:.3f}, {all_m['ci_95'][1]:.3f}]"
            art_str = f"{art_m['point']:.3f} [{art_m['ci_95'][0]:.3f}, {art_m['ci_95'][1]:.3f}]" if not math.isnan(art_m['point']) else "nan"
            real_str = f"{real_m['point']:.3f} [{real_m['ci_95'][0]:.3f}, {real_m['ci_95'][1]:.3f}]"

            print(f"{sp_name:10s} {fs_name:10s} {b_counts:18s} {all_str:26s} {art_str:26s} {real_str:26s}")

    output_payload = {
        "wilson_score_intervals": wilson_res,
        "stratified_bearing_bootstrap_auroc": boot_res,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    with OUT_JSON.open("w", encoding="utf-8") as f:
        json.dump(output_payload, f, indent=2)

    print(f"\nSaved bootstrap and Wilson uncertainty results to: {OUT_JSON}")


if __name__ == "__main__":
    main()
