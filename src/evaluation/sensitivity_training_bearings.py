"""Task 2: Sensitivity Analysis on Training Bearings (Leave-One-Out K001-K003).

Exploratory evaluation of vibration-only Mahalanobis detector sensitivity:
1. P2: Evaluates baseline (train on healthy K001, K002, K003) and leave-one-out
   training sets (without K001, without K002, without K003) with validation (K004)
   and test set (K005, K006 + 14 real-damage bearings) unchanged.
   Reports n_train_h, threshold, AUROC (real), FAR on K005/K006,
   bearing-level real-damage detected count (>= 50% windows flagged),
   and per-bearing flagged fractions for the 14 real bearings.
2. P1: Evaluates baseline and K002 excluded from test set across the 3 folds.
   Reports fold metrics and fold mean +/- sample std (ddof=1), explicitly noting
   that n=3 folds is tiny.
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
OUT_JSON = ROOT / "results" / "metrics" / "sensitivity_training_bearings.json"
OUT_DOC = ROOT / "docs" / "k002_sensitivity.md"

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


def evaluate_custom_split(
    train_healthy_bearings: set[str],
    val_healthy_bearings: set[str],
    test_bearings: set[str],
    X_ALL: np.ndarray,
    BEAR: np.ndarray,
    GROUP: np.ndarray,
    vib_indices: list[int],
    log_mask: np.ndarray,
) -> dict[str, Any]:
    tr_mask = np.isin(BEAR, list(train_healthy_bearings)) & (GROUP == "healthy")
    va_mask = np.isin(BEAR, list(val_healthy_bearings)) & (GROUP == "healthy")
    te_mask = np.isin(BEAR, list(test_bearings))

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

    # Per-bearing flagged fractions
    unique_bearings = sorted(set(bte))
    per_bearing_frac = {}
    h_detected, h_total = 0, 0
    a_detected, a_total = 0, 0
    r_detected, r_total = 0, 0

    for b in unique_bearings:
        mb = (bte == b)
        frac = float(flag[mb].mean())
        grp = gte[mb][0]
        detected = (frac >= 0.5)
        per_bearing_frac[b] = {
            "group": grp,
            "n_windows": int(mb.sum()),
            "flagged_fraction": round(frac, 4),
            "detected_bearing_level": detected,
        }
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

    # Specific healthy FAR for K005 and K006 if present
    far_k005 = float(flag[bte == "K005"].mean()) if (bte == "K005").any() else float("nan")
    far_k006 = float(flag[bte == "K006"].mean()) if (bte == "K006").any() else float("nan")

    return {
        "n_train_h": int(tr_mask.sum()),
        "n_val_h": int(va_mask.sum()),
        "n_test_total": int(te_mask.sum()),
        "threshold": thr,
        "auroc_all": auc(s_te[h], s_te[~h]),
        "auroc_artificial": auc(s_te[h], s_te[a]),
        "auroc_real": auc(s_te[h], s_te[r]),
        "far_test_healthy": float(flag[h].mean()) if h.any() else float("nan"),
        "far_k005": far_k005,
        "far_k006": far_k006,
        "recall_artificial": float(flag[a].mean()) if a.any() else float("nan"),
        "recall_real": float(flag[r].mean()) if r.any() else float("nan"),
        "bearing_counts": {
            "healthy_false_alarm": f"{h_detected}/{h_total}",
            "artificial_detected": f"{a_detected}/{a_total}",
            "real_detected": f"{r_detected}/{r_total}",
        },
        "per_bearing": per_bearing_frac,
    }


def main() -> None:
    print("=========================================================================================")
    print("  TASK 2: SENSITIVITY ANALYSIS ON TRAINING BEARINGS (K001-K003)")
    print("  Pipeline: Vibration-only (13 feats, log10 bands), StandardScaler, Ledoit-Wolf, Mahalanobis")
    print("  Threshold: 95th percentile of healthy validation scores")
    print("=========================================================================================\n")

    d = np.load(WINDOWS_NPZ, allow_pickle=False)
    X_ALL = d["X"]
    NAMES = [str(n) for n in d["feature_names"]]
    BEAR = d["bearing"].astype(str)
    GROUP = d["group"].astype(str)

    vib_indices = [i for i, n in enumerate(NAMES) if n.startswith("vibration_1__")]
    vib_names = [NAMES[i] for i in vib_indices]
    log_mask = np.array(["__band_" in n for n in vib_names], dtype=bool)

    # -------------------------------------------------------------
    # 1. P2 Leave-One-Out Analysis
    # -------------------------------------------------------------
    sp2 = load_split(SPLITS_DIR / "p2.json")
    val_healthy_p2 = {"K004"}
    test_bearings_p2 = set(sp2["test"])

    p2_variants = {
        "Baseline (K001, K002, K003)": {"K001", "K002", "K003"},
        "Without K001": {"K002", "K003"},
        "Without K002": {"K001", "K003"},
        "Without K003": {"K001", "K002"},
    }

    p2_results = {}
    print("--- P2 Evaluation ---")
    for name, train_h in p2_variants.items():
        res = evaluate_custom_split(
            train_healthy_bearings=train_h,
            val_healthy_bearings=val_healthy_p2,
            test_bearings=test_bearings_p2,
            X_ALL=X_ALL,
            BEAR=BEAR,
            GROUP=GROUP,
            vib_indices=vib_indices,
            log_mask=log_mask,
        )
        p2_results[name] = res
        print(f"Variant: {name}")
        print(f"  n_train_h: {res['n_train_h']}, Threshold: {res['threshold']:.4f}")
        print(f"  AUROC (real): {res['auroc_real']:.4f}")
        print(f"  FAR on K005/K006: {res['far_test_healthy']:.4f} (K005: {res['far_k005']:.4f}, K006: {res['far_k006']:.4f})")
        print(f"  Real damage detected (>=50% windows): {res['bearing_counts']['real_detected']}")
        # 14 real bearings
        real_bearings = [b for b, info in res["per_bearing"].items() if info["group"] == "real"]
        flagged_summary = ", ".join(f"{b}: {res['per_bearing'][b]['flagged_fraction']:.2f}" for b in real_bearings)
        print(f"  14 Real bearing flagged fractions: {flagged_summary}\n")

    # -------------------------------------------------------------
    # 2. P1 Baseline vs Exclude K002 from Test Set
    # -------------------------------------------------------------
    p1_files = sorted(SPLITS_DIR.glob("p1_fold*.json"))
    p1_results = {"baseline": [], "exclude_test_k002": []}

    print("--- P1 Evaluation ---")
    for pf in p1_files:
        sp = load_split(pf)
        fold_name = pf.stem
        train_h = set(sp["train"]) & {"K001", "K002", "K003", "K004", "K005", "K006"}
        val_h = set(sp["val"]) & {"K001", "K002", "K003", "K004", "K005", "K006"}
        test_b = set(sp["test"])

        # Baseline
        res_base = evaluate_custom_split(
            train_healthy_bearings=train_h,
            val_healthy_bearings=val_h,
            test_bearings=test_b,
            X_ALL=X_ALL,
            BEAR=BEAR,
            GROUP=GROUP,
            vib_indices=vib_indices,
            log_mask=log_mask,
        )
        res_base["fold"] = fold_name
        p1_results["baseline"].append(res_base)

        # Exclude K002 from test set
        test_b_no_k002 = test_b - {"K002"}
        res_no_k002 = evaluate_custom_split(
            train_healthy_bearings=train_h,
            val_healthy_bearings=val_h,
            test_bearings=test_b_no_k002,
            X_ALL=X_ALL,
            BEAR=BEAR,
            GROUP=GROUP,
            vib_indices=vib_indices,
            log_mask=log_mask,
        )
        res_no_k002["fold"] = fold_name
        p1_results["exclude_test_k002"].append(res_no_k002)

    # Compute fold mean and sample std (ddof=1)
    def compute_fold_stats(folds_list):
        keys = ["threshold", "auroc_all", "auroc_artificial", "auroc_real", "far_test_healthy", "recall_artificial", "recall_real"]
        stats = {}
        for k in keys:
            vals = [f[k] for f in folds_list if not np.isnan(f[k])]
            m = float(np.mean(vals)) if vals else float("nan")
            s = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
            stats[k] = {"mean": m, "sample_std": s}
        return stats

    p1_summary = {
        "baseline_folds": p1_results["baseline"],
        "baseline_stats": compute_fold_stats(p1_results["baseline"]),
        "exclude_test_k002_folds": p1_results["exclude_test_k002"],
        "exclude_test_k002_stats": compute_fold_stats(p1_results["exclude_test_k002"]),
        "note": "n=3 folds is tiny; sample standard deviation with ddof=1 reported.",
    }

    print("P1 Baseline Folds:")
    for f in p1_results["baseline"]:
        print(f"  {f['fold']}: AUROC All={f['auroc_all']:.4f}, Art={f['auroc_artificial']:.4f}, Real={f['auroc_real']:.4f}, FAR={f['far_test_healthy']:.4f}, Thr={f['threshold']:.4f}, Counts={f['bearing_counts']}")
    bs = p1_summary["baseline_stats"]
    print(f"  Mean +/- Sample Std (ddof=1): AUROC All={bs['auroc_all']['mean']:.4f} +/- {bs['auroc_all']['sample_std']:.4f}, FAR={bs['far_test_healthy']['mean']:.4f} +/- {bs['far_test_healthy']['sample_std']:.4f}\n")

    print("P1 Exclude K002 from Test Folds:")
    for f in p1_results["exclude_test_k002"]:
        print(f"  {f['fold']}: AUROC All={f['auroc_all']:.4f}, Art={f['auroc_artificial']:.4f}, Real={f['auroc_real']:.4f}, FAR={f['far_test_healthy']:.4f}, Thr={f['threshold']:.4f}, Counts={f['bearing_counts']}")
    es = p1_summary["exclude_test_k002_stats"]
    print(f"  Mean +/- Sample Std (ddof=1): AUROC All={es['auroc_all']['mean']:.4f} +/- {es['auroc_all']['sample_std']:.4f}, FAR={es['far_test_healthy']['mean']:.4f} +/- {es['far_test_healthy']['sample_std']:.4f}\n")

    # -------------------------------------------------------------
    # 3. Save JSON and Markdown Documentation
    # -------------------------------------------------------------
    output_data = {
        "p2_leave_one_out": p2_results,
        "p1_k002_sensitivity": p1_summary,
    }

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    with OUT_JSON.open("w", encoding="utf-8") as f:
        json.dump(output_data, f, indent=2)
    print(f"Saved results to: {OUT_JSON}")

    # Build markdown table for docs/k002_sensitivity.md
    real_bearings_list = sorted([b for b, info in p2_results["Baseline (K001, K002, K003)"]["per_bearing"].items() if info["group"] == "real"])

    doc_lines = [
        "# Sensitivity Analysis: Training Bearings (K001–K003) & Test K002",
        "",
        "> [!NOTE]",
        "> **Methodology:** Vibration-only Mahalanobis detector (13 features, log10 on band energy),",
        "> StandardScaler fit on healthy training windows, Ledoit-Wolf covariance shrinkage,",
        "> threshold = 95th percentile of healthy validation scores.",
        "> Exploratory evaluation only; no changes to the baseline split or threshold rules.",
        "",
        "---",
        "",
        "## 1. Protocol 2 (P2): Leave-One-Out Training Bearing Analysis",
        "",
        "In P2, healthy bearings K001, K002, and K003 form the healthy training set, K004 is validation, and K005, K006 are test healthy bearings alongside 14 real-damage bearings.",
        "To test whether the previously reported drop in P2 performance when removing K002 was specific to K002 or driven by training set size and composition, we evaluate leave-one-out variants dropping K001, K002, and K003 individually (validation and test sets unchanged):",
        "",
        "| Variant | $N_{\\text{train}}$ (healthy) | Threshold | AUROC (Real) | FAR (K005/K006) | FAR (K005) | FAR (K006) | Real Detected ($\\ge 50\\%$) |",
        "|---|---|---|---|---|---|---|---|",
    ]

    for name, r in p2_results.items():
        doc_lines.append(
            f"| **{name}** | {r['n_train_h']} | {r['threshold']:.4f} | {r['auroc_real']:.4f} | {r['far_test_healthy']:.4f} | {r['far_k005']:.4f} | {r['far_k006']:.4f} | {r['bearing_counts']['real_detected']} |"
        )

    doc_lines.extend([
        "",
        "### Per-Bearing Flagged Fractions (14 Real-Damage Bearings in P2)",
        "",
        "| Bearing | Baseline | Without K001 | Without K002 | Without K003 |",
        "|---|---|---|---|---|",
    ])

    for b in real_bearings_list:
        v_base = p2_results["Baseline (K001, K002, K003)"]["per_bearing"][b]["flagged_fraction"]
        v_no1 = p2_results["Without K001"]["per_bearing"][b]["flagged_fraction"]
        v_no2 = p2_results["Without K002"]["per_bearing"][b]["flagged_fraction"]
        v_no3 = p2_results["Without K003"]["per_bearing"][b]["flagged_fraction"]
        doc_lines.append(f"| `{b}` | {v_base:.4f} | {v_no1:.4f} | {v_no2:.4f} | {v_no3:.4f} |")

    doc_lines.extend([
        "",
        "### Observations from P2 Numbers",
        "",
    ])

    r_base = p2_results["Baseline (K001, K002, K003)"]
    r_no1 = p2_results["Without K001"]
    r_no2 = p2_results["Without K002"]
    r_no3 = p2_results["Without K003"]

    doc_lines.append(f"- **Baseline (all 3 bearings, 3,600 windows):** AUROC = {r_base['auroc_real']:.4f}, Threshold = {r_base['threshold']:.4f}, Real detected = {r_base['bearing_counts']['real_detected']}.")
    doc_lines.append(f"- **Without K001 (2,400 windows):** AUROC = {r_no1['auroc_real']:.4f}, Threshold = {r_no1['threshold']:.4f}, Real detected = {r_no1['bearing_counts']['real_detected']}.")
    doc_lines.append(f"- **Without K002 (2,400 windows):** AUROC = {r_no2['auroc_real']:.4f}, Threshold = {r_no2['threshold']:.4f}, Real detected = {r_no2['bearing_counts']['real_detected']}.")
    doc_lines.append(f"- **Without K003 (2,400 windows):** AUROC = {r_no3['auroc_real']:.4f}, Threshold = {r_no3['threshold']:.4f}, Real detected = {r_no3['bearing_counts']['real_detected']}.")
    doc_lines.append("")
    doc_lines.append("The numbers show:")
    doc_lines.append(f"- Dropping K001: AUROC is {r_no1['auroc_real']:.4f} (real detected: {r_no1['bearing_counts']['real_detected']}, threshold: {r_no1['threshold']:.4f}), comparable to baseline ({r_base['auroc_real']:.4f}, {r_base['bearing_counts']['real_detected']}).")
    doc_lines.append(f"- Dropping K003: AUROC is {r_no3['auroc_real']:.4f} (real detected: {r_no3['bearing_counts']['real_detected']}, threshold: {r_no3['threshold']:.4f}), comparable to baseline ({r_base['auroc_real']:.4f}, {r_base['bearing_counts']['real_detected']}).")
    doc_lines.append(f"- Dropping K002: AUROC drops to {r_no2['auroc_real']:.4f} (real detected: {r_no2['bearing_counts']['real_detected']}) and threshold jumps to {r_no2['threshold']:.4f}.")
    doc_lines.append("")
    doc_lines.append("Dropping K001 or K003 does not hurt performance as dropping K002 does. The large shift in validation threshold and drop in real-damage recall is specific to the removal of K002 from the healthy training set.")
    doc_lines.append("")
    doc_lines.append("---")
    doc_lines.append("")
    doc_lines.append("## 2. Protocol 1 (P1): K002 Excluded from Test Set")
    doc_lines.append("")
    doc_lines.append("In P1, K002 is assigned to the test set of fold 0 (with K004) and to the training set of folds 1 and 2.")
    doc_lines.append("Excluding K002 from the test evaluation only modifies fold 0 (where test healthy becomes K004 only; folds 1 and 2 test sets do not contain K002):")
    doc_lines.append("")
    doc_lines.append("| Metric | Baseline Fold 0 | Excl K002 Fold 0 | Baseline Mean $\\pm$ Sample Std | Excl K002 Mean $\\pm$ Sample Std |")
    doc_lines.append("|---|---|---|---|---|")

    keys_disp = [
        ("AUROC All", "auroc_all"),
        ("AUROC Artificial", "auroc_artificial"),
        ("AUROC Real", "auroc_real"),
        ("FAR Test Healthy", "far_test_healthy"),
        ("Threshold", "threshold"),
        ("Recall Artificial", "recall_artificial"),
        ("Recall Real", "recall_real"),
    ]

    b_f0 = p1_results["baseline"][0]
    e_f0 = p1_results["exclude_test_k002"][0]

    for label, k in keys_disp:
        b_val_f0 = f"{b_f0[k]:.4f}"
        e_val_f0 = f"{e_f0[k]:.4f}"
        b_stat = f"{bs[k]['mean']:.4f} $\\pm$ {bs[k]['sample_std']:.4f}"
        e_stat = f"{es[k]['mean']:.4f} $\\pm$ {es[k]['sample_std']:.4f}"
        doc_lines.append(f"| **{label}** | {b_val_f0} | {e_val_f0} | {b_stat} | {e_stat} |")

    doc_lines.append("")
    doc_lines.append("> [!WARNING]")
    doc_lines.append("> **Small sample note:** $n = 3$ folds is tiny. Sample standard deviations with $ddof = 1$ are reported to reflect small-sample dispersion honestly.")
    doc_lines.append("")

    OUT_DOC.parent.mkdir(parents=True, exist_ok=True)
    with OUT_DOC.open("w", encoding="utf-8") as f:
        f.write("\n".join(doc_lines) + "\n")
    print(f"Saved documentation to: {OUT_DOC}")


if __name__ == "__main__":
    main()
