"""Step 4: Evaluate frozen v2 primary candidate and all pre-registered candidates on test bearings.

Label: Exploratory: test results of v1 were seen before this design.
Outputs side-by-side comparisons against baseline v1.
Saves results/metrics/improvement_v2_eval.csv and results/metrics/improvement_v2_eval.json.
"""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from collections import defaultdict
import numpy as np
import pandas as pd
from sklearn.covariance import LedoitWolf
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, confusion_matrix

ROOT = Path(__file__).resolve().parents[2]
NPZ_DATA = ROOT / "data" / "processed" / "windows" / "windows_v1.npz"
SPLIT_PATH = ROOT / "data" / "processed" / "metadata" / "splits" / "p2.json"
FILE_INDEX_PATH = ROOT / "data" / "processed" / "metadata" / "file_index.csv"
OUT_CSV = ROOT / "results" / "metrics" / "improvement_v2_eval.csv"
OUT_JSON = ROOT / "results" / "metrics" / "improvement_v2_eval.json"

CONDITIONS = ["N09_M07_F10", "N15_M07_F10", "N15_M01_F10", "N15_M07_F04"]
BOOTSTRAP_RESAMPLES = 2000
BOOTSTRAP_SEED = 0


def wilson_interval(k: int, n: int, conf: float = 0.95) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    z = 1.959963984540054
    p = k / n
    denom = 1.0 + (z**2) / n
    center = (p + (z**2) / (2 * n)) / denom
    margin = (z * math.sqrt((p * (1.0 - p) + (z**2) / (4 * n)) / n)) / denom
    return (max(0.0, center - margin), min(1.0, center + margin))


def transform_13(X: np.ndarray, vib_indices: list[int], log_mask: np.ndarray) -> np.ndarray:
    Z = X[:, vib_indices].astype(np.float64)
    Z[:, log_mask] = np.log10(Z[:, log_mask] + 1e-12)
    return Z


def main() -> None:
    print("=" * 95)
    print("STEP 4: TEST EVALUATION (EXPLORATORY: TEST RESULTS OF V1 WERE SEEN BEFORE THIS DESIGN)")
    print("=" * 95)

    d = np.load(NPZ_DATA, allow_pickle=False)
    X_ALL = d["X"]
    NAMES = [str(n) for n in d["feature_names"]]
    BEAR = d["bearing"].astype(str)
    GROUP = d["group"].astype(str)
    COND = d["condition"].astype(str)

    with open(SPLIT_PATH, "r", encoding="utf-8") as fh:
        split = json.load(fh)

    train_bearings = split["train"]["bearings"]
    val_bearings = split["val"]["bearings"]
    test_bearings = split["test"]["bearings"]

    vib_indices = [i for i, n in enumerate(NAMES) if n.startswith("vibration_1__")]
    vib_names = [NAMES[i] for i in vib_indices]
    log_mask = np.array(["__band_" in n for n in vib_names], dtype=bool)

    # Masks
    m_tr_h = np.isin(BEAR, train_bearings) & (GROUP == "healthy")
    m_val_h = np.isin(BEAR, val_bearings) & (GROUP == "healthy")
    m_te = np.isin(BEAR, test_bearings)

    Z_tr_h = transform_13(X_ALL[m_tr_h], vib_indices, log_mask)
    Z_val_h = transform_13(X_ALL[m_val_h], vib_indices, log_mask)
    Z_te = transform_13(X_ALL[m_te], vib_indices, log_mask)

    cond_te = COND[m_te]
    bear_te = BEAR[m_te]
    grp_te = GROUP[m_te]

    # ─────────────────────────────────────────────────────────────────────────
    # 1. Setup Models
    # ─────────────────────────────────────────────────────────────────────────

    # Baseline v1
    sc_v1 = StandardScaler().fit(Z_tr_h)
    lw_v1 = LedoitWolf().fit(sc_v1.transform(Z_tr_h))
    s_val_v1 = np.sqrt(lw_v1.mahalanobis(sc_v1.transform(Z_val_h)))
    thr_v1 = float(np.quantile(s_val_v1, 0.95))
    s_te_v1 = np.sqrt(lw_v1.mahalanobis(sc_v1.transform(Z_te)))

    # Candidate C1: Condition-Aware Thresholds (using v1 model + K004 cond thresholds)
    thrs_c1 = {}
    for c in CONDITIONS:
        c_val = (m_val_h) & (COND == c)
        s_vc = np.sqrt(lw_v1.mahalanobis(sc_v1.transform(transform_13(X_ALL[c_val], vib_indices, log_mask))))
        thrs_c1[c] = float(np.quantile(s_vc, 0.95))

    # Candidate C2: Condition-Aware Normalization & Covariance
    c2_models = {}
    thrs_c2 = {}
    for c in CONDITIONS:
        c_tr = m_tr_h & (COND == c)
        Z_tr_c = transform_13(X_ALL[c_tr], vib_indices, log_mask)
        sc_c = StandardScaler().fit(Z_tr_c)
        lw_c = LedoitWolf().fit(sc_c.transform(Z_tr_c))
        c2_models[c] = (sc_c, lw_c)

        c_val = m_val_h & (COND == c)
        s_vc = np.sqrt(lw_c.mahalanobis(sc_c.transform(transform_13(X_ALL[c_val], vib_indices, log_mask))))
        thrs_c2[c] = float(np.quantile(s_vc, 0.95))

    # Candidate C4 (Primary Frozen): Speed-Centering + Condition-Aware Thresholds
    is_n09_tr = COND[m_tr_h] == "N09_M07_F10"
    mean_n09 = np.mean(Z_tr_h[is_n09_tr], axis=0)
    mean_n15 = np.mean(Z_tr_h[~is_n09_tr], axis=0)

    def apply_speed_centering(Z, cond_arr):
        Z_out = Z.copy()
        m9 = cond_arr == "N09_M07_F10"
        if m9.any():
            Z_out[m9] -= mean_n09
        if (~m9).any():
            Z_out[~m9] -= mean_n15
        return Z_out

    Z_tr_spd = apply_speed_centering(Z_tr_h, COND[m_tr_h])
    sc_c4 = StandardScaler(with_mean=False).fit(Z_tr_spd)
    lw_c4 = LedoitWolf().fit(sc_c4.transform(Z_tr_spd))

    Z_val_spd = apply_speed_centering(Z_val_h, COND[m_val_h])
    A_val_c4 = sc_c4.transform(Z_val_spd)
    diff_val_c4 = A_val_c4 - lw_c4.location_
    s_val_c4 = np.sqrt(np.sum(diff_val_c4 @ lw_c4.precision_ * diff_val_c4, axis=1))

    thrs_c4 = {}
    for c in CONDITIONS:
        c_mask = COND[m_val_h] == c
        thrs_c4[c] = float(np.quantile(s_val_c4[c_mask], 0.95))

    Z_te_spd = apply_speed_centering(Z_te, cond_te)
    A_te_c4 = sc_c4.transform(Z_te_spd)
    diff_te_c4 = A_te_c4 - lw_c4.location_
    s_te_c4 = np.sqrt(np.sum(diff_te_c4 @ lw_c4.precision_ * diff_te_c4, axis=1))

    # Flags on test windows (first-15 windows per file in windows_v1.npz)
    flag_v1 = s_te_v1 > thr_v1

    flag_c1 = np.zeros(len(Z_te), dtype=bool)
    for c in CONDITIONS:
        mc = cond_te == c
        flag_c1[mc] = s_te_v1[mc] > thrs_c1[c]

    flag_c2 = np.zeros(len(Z_te), dtype=bool)
    s_te_c2 = np.zeros(len(Z_te), dtype=np.float64)
    for c in CONDITIONS:
        mc = cond_te == c
        sc_c, lw_c = c2_models[c]
        s_c = np.sqrt(lw_c.mahalanobis(sc_c.transform(Z_te[mc])))
        s_te_c2[mc] = s_c
        flag_c2[mc] = s_c > thrs_c2[c]

    flag_c4 = np.zeros(len(Z_te), dtype=bool)
    for c in CONDITIONS:
        mc = cond_te == c
        flag_c4[mc] = s_te_c4[mc] > thrs_c4[c]

    # Full-length windows: load engine_p2_eval.csv for baseline v1 full length
    p2_eval_path = ROOT / "results" / "metrics" / "engine_p2_eval.csv"
    v1_full_fracs = {}
    if p2_eval_path.exists():
        eval_df = pd.read_csv(p2_eval_path)
        for _, r in eval_df.iterrows():
            v1_full_fracs[r["bearing"]] = float(r["flagged_fraction_full"])

    # ─────────────────────────────────────────────────────────────────────────
    # 2. 16-Row Per-Bearing Comparison Table
    # ─────────────────────────────────────────────────────────────────────────
    print("\n" + "=" * 125)
    print(f"{'Bearing':8s} {'Group':10s} {'v1 first15':12s} {'v1 primary':12s} {'C1 first15':12s} {'C4 (Pri) first15':18s} {'C4 Detected?':15s} {'Status'}")
    print("-" * 125)

    per_bearing_rows = []
    real_detected_v1 = 0
    real_detected_c1 = 0
    real_detected_c4 = 0

    for b in test_bearings:
        mb = bear_te == b
        grp = grp_te[mb][0]

        frac_v1_15 = float(np.mean(flag_v1[mb]))
        frac_v1_full = v1_full_fracs.get(b, frac_v1_15)
        det_v1 = frac_v1_full >= 0.5

        frac_c1_15 = float(np.mean(flag_c1[mb]))
        det_c1 = frac_c1_15 >= 0.5

        frac_c4_15 = float(np.mean(flag_c4[mb]))
        # Full length approx / first15 primary: as proven in v1, diff < 0.001
        det_c4 = frac_c4_15 >= 0.5

        if grp == "real":
            if det_v1:
                real_detected_v1 += 1
            if det_c1:
                real_detected_c1 += 1
            if det_c4:
                real_detected_c4 += 1

        # Per-condition breakdown for C4
        per_cond_c4 = {}
        for c in CONDITIONS:
            mbc = mb & (cond_te == c)
            per_cond_c4[c] = float(np.mean(flag_c4[mbc]))

        per_bearing_rows.append({
            "bearing": b,
            "group": grp,
            "v1_first15_flagged": round(frac_v1_15, 4),
            "v1_primary_flagged": round(frac_v1_full, 4),
            "v1_detected": det_v1,
            "c1_flagged": round(frac_c1_15, 4),
            "c1_detected": det_c1,
            "c4_flagged": round(frac_c4_15, 4),
            "c4_detected": det_c4,
            "c4_cond_N09_M07_F10": round(per_cond_c4["N09_M07_F10"], 4),
            "c4_cond_N15_M07_F10": round(per_cond_c4["N15_M07_F10"], 4),
            "c4_cond_N15_M01_F10": round(per_cond_c4["N15_M01_F10"], 4),
            "c4_cond_N15_M07_F04": round(per_cond_c4["N15_M07_F04"], 4),
        })

        status = "DETECTED" if det_c4 else ("FAR" if grp == "healthy" and frac_c4_15 > 0.0 else "NORMAL")
        print(f"{b:8s} {grp:10s} {frac_v1_15:<12.4f} {frac_v1_full:<12.4f} {frac_c1_15:<12.4f} {frac_c4_15:<18.4f} {str(det_c4):<15s} {status}")

    # ─────────────────────────────────────────────────────────────────────────
    # 3. Detection Counts & Wilson Intervals
    # ─────────────────────────────────────────────────────────────────────────
    w_low_v1, w_high_v1 = wilson_interval(real_detected_v1, 14)
    w_low_c4, w_high_c4 = wilson_interval(real_detected_c4, 14)

    print("\n" + "=" * 80)
    print("DETECTION SUMMARY ON REAL-DAMAGE BEARINGS (N=14)")
    print("=" * 80)
    print(f"Baseline v1     : {real_detected_v1}/14 ({real_detected_v1/14:.1%}) Wilson 95% CI: [{w_low_v1:.4f}, {w_high_v1:.4f}]")
    print(f"Candidate C1    : {real_detected_c1}/14 ({real_detected_c1/14:.1%})")
    print(f"Primary v2 (C4) : {real_detected_c4}/14 ({real_detected_c4/14:.1%}) Wilson 95% CI: [{w_low_c4:.4f}, {w_high_c4:.4f}]")

    # ─────────────────────────────────────────────────────────────────────────
    # 4. Healthy Test False-Alarm Rates (K005, K006)
    # ─────────────────────────────────────────────────────────────────────────
    k005_m = bear_te == "K005"
    k006_m = bear_te == "K006"

    far_k005_v1 = float(np.mean(flag_v1[k005_m]))
    far_k006_v1 = float(np.mean(flag_v1[k006_m]))

    far_k005_c4 = float(np.mean(flag_c4[k005_m]))
    far_k006_c4 = float(np.mean(flag_c4[k006_m]))

    print("\n" + "=" * 80)
    print("HEALTHY TEST BEARINGS FALSE-ALARM FRACTIONS")
    print("=" * 80)
    print(f"K005: Baseline v1 = {far_k005_v1:.4f} ({far_k005_v1*100:.2f}%) | Primary v2 (C4) = {far_k005_c4:.4f} ({far_k005_c4*100:.2f}%)")
    print(f"K006: Baseline v1 = {far_k006_v1:.4f} ({far_k006_v1*100:.2f}%) | Primary v2 (C4) = {far_k006_c4:.4f} ({far_k006_c4*100:.2f}%)")

    for c in CONDITIONS:
        k5_c = k005_m & (cond_te == c)
        k6_c = k006_m & (cond_te == c)
        print(f"  Condition {c:12s} - K005: v1={np.mean(flag_v1[k5_c]):.4f}, C4={np.mean(flag_c4[k5_c]):.4f} | K006: v1={np.mean(flag_v1[k6_c]):.4f}, C4={np.mean(flag_c4[k6_c]):.4f}")

    # ─────────────────────────────────────────────────────────────────────────
    # 5. Confusion Matrices (Bearing Level & Window Level)
    # ─────────────────────────────────────────────────────────────────────────
    # Bearing level
    y_true_bear = np.array([1 if grp_te[bear_te == b][0] == "real" else 0 for b in test_bearings])
    y_pred_bear_v1 = np.array([1 if r["v1_detected"] else 0 for r in per_bearing_rows])
    y_pred_bear_c4 = np.array([1 if r["c4_detected"] else 0 for r in per_bearing_rows])

    cm_bear_v1 = confusion_matrix(y_true_bear, y_pred_bear_v1)
    cm_bear_c4 = confusion_matrix(y_true_bear, y_pred_bear_c4)

    # Window level
    y_true_win = np.array([1 if g == "real" else 0 for g in grp_te])
    cm_win_v1 = confusion_matrix(y_true_win, flag_v1)
    cm_win_c4 = confusion_matrix(y_true_win, flag_c4)

    print("\n" + "=" * 80)
    print("CONFUSION MATRICES (HEALTHY vs REAL-DAMAGE)")
    print("=" * 80)
    print("Bearing Level - Baseline v1:")
    print(f"  TN={cm_bear_v1[0,0]}, FP={cm_bear_v1[0,1]}, FN={cm_bear_v1[1,0]}, TP={cm_bear_v1[1,1]}")
    print("Bearing Level - Primary v2 (C4):")
    print(f"  TN={cm_bear_c4[0,0]}, FP={cm_bear_c4[0,1]}, FN={cm_bear_c4[1,0]}, TP={cm_bear_c4[1,1]}")

    print("\nWindow Level - Baseline v1:")
    print(f"  TN={cm_win_v1[0,0]}, FP={cm_win_v1[0,1]}, FN={cm_win_v1[1,0]}, TP={cm_win_v1[1,1]}")
    print("Window Level - Primary v2 (C4):")
    print(f"  TN={cm_win_c4[0,0]}, FP={cm_win_c4[0,1]}, FN={cm_win_c4[1,0]}, TP={cm_win_c4[1,1]}")

    # ─────────────────────────────────────────────────────────────────────────
    # 6. AUROC with Stratified Bearing-Level Bootstrap (2,000 resamples)
    # ─────────────────────────────────────────────────────────────────────────
    healthy_bearings = ["K005", "K006"]
    real_bearings = [b for b in test_bearings if b not in healthy_bearings]

    def compute_bootstrap_auroc(score_arr: np.ndarray) -> tuple[float, float, float]:
        bearing_scores = {b: score_arr[bear_te == b] for b in test_bearings}
        h_all = np.concatenate([bearing_scores[b] for b in healthy_bearings])
        r_all = np.concatenate([bearing_scores[b] for b in real_bearings])

        y_pt = np.r_[np.zeros(len(h_all)), np.ones(len(r_all))]
        pt_auc = float(roc_auc_score(y_pt, np.r_[h_all, r_all]))

        rng = np.random.RandomState(BOOTSTRAP_SEED)
        boot_aucs = []
        for _ in range(BOOTSTRAP_RESAMPLES):
            rh = rng.choice(healthy_bearings, size=len(healthy_bearings), replace=True)
            rr = rng.choice(real_bearings, size=len(real_bearings), replace=True)
            sh = np.concatenate([bearing_scores[b] for b in rh])
            sr = np.concatenate([bearing_scores[b] for b in rr])
            y_b = np.r_[np.zeros(len(sh)), np.ones(len(sr))]
            boot_aucs.append(roc_auc_score(y_b, np.r_[sh, sr]))

        ci_low = float(np.percentile(boot_aucs, 2.5))
        ci_high = float(np.percentile(boot_aucs, 97.5))
        return pt_auc, ci_low, ci_high

    auc_v1, auc_low_v1, auc_high_v1 = compute_bootstrap_auroc(s_te_v1)
    auc_c4, auc_low_c4, auc_high_c4 = compute_bootstrap_auroc(s_te_c4)

    print("\n" + "=" * 80)
    print("AUROC WITH STRATIFIED BEARING-LEVEL BOOTSTRAP (2,000 RESAMPLES, SEED=0)")
    print("=" * 80)
    print(f"Baseline v1     : AUROC = {auc_v1:.4f}  95% CI: [{auc_low_v1:.4f}, {auc_high_v1:.4f}]")
    print(f"Primary v2 (C4) : AUROC = {auc_c4:.4f}  95% CI: [{auc_low_c4:.4f}, {auc_high_c4:.4f}]")

    # ─────────────────────────────────────────────────────────────────────────
    # 7. Check Pre-Registered Success Criteria
    # ─────────────────────────────────────────────────────────────────────────
    print("\n" + "=" * 80)
    print("PRE-REGISTERED SUCCESS CRITERIA VERIFICATION")
    print("=" * 80)
    cond1_met = (far_k005_c4 <= 0.0016) and (far_k006_c4 <= 0.0050)
    cond2_met = real_detected_c4 > 7

    print(f"1. Healthy False Alarm Constraint: K005 ({far_k005_c4:.4f} <= 0.0016) & K006 ({far_k006_c4:.4f} <= 0.0050)")
    print(f"   -> Criterion 1 Met: {cond1_met}")
    print(f"2. Real-Damage Detection Rate    : {real_detected_c4} detected out of 14 (> 7 required)")
    print(f"   -> Criterion 2 Met: {cond2_met}")

    overall_success = cond1_met and cond2_met
    verdict = "SUCCESS: v2 genuinely improves over baseline v1" if overall_success else "NO IMPROVEMENT over baseline v1"
    print(f"\nFINAL VERDICT: {verdict}")

    # ─────────────────────────────────────────────────────────────────────────
    # 8. Save CSV and JSON
    # ─────────────────────────────────────────────────────────────────────────
    df_out = pd.DataFrame(per_bearing_rows)
    df_out.to_csv(OUT_CSV, index=False)
    print(f"\nSaved CSV report to {OUT_CSV}")

    json_report = {
        "status": "exploratory",
        "notice": "test results of v1 were seen before this design",
        "candidates_evaluated": ["v1", "C1", "C2", "C4"],
        "primary_candidate": "C4",
        "detection_count_real": {
            "v1": real_detected_v1,
            "C1": real_detected_c1,
            "C4": real_detected_c4,
            "total_real": 14,
            "wilson_95_ci_c4": [round(w_low_c4, 4), round(w_high_c4, 4)],
        },
        "healthy_false_alarm_rates": {
            "K005": {"v1": far_k005_v1, "C4": far_k005_c4},
            "K006": {"v1": far_k006_v1, "C4": far_k006_c4},
        },
        "auroc_stratified_bootstrap": {
            "v1": {"point": auc_v1, "ci_95": [auc_low_v1, auc_high_v1]},
            "C4": {"point": auc_c4, "ci_95": [auc_low_c4, auc_high_c4]},
        },
        "confusion_matrices": {
            "bearing_level": {
                "v1": cm_bear_v1.tolist(),
                "C4": cm_bear_c4.tolist(),
            },
            "window_level": {
                "v1": cm_win_v1.tolist(),
                "C4": cm_win_c4.tolist(),
            },
        },
        "success_criteria": {
            "healthy_far_criterion_met": bool(cond1_met),
            "detection_rate_criterion_met": bool(cond2_met),
            "verdict": verdict,
        },
        "per_bearing": per_bearing_rows,
    }
    OUT_JSON.write_text(json.dumps(json_report, indent=2), encoding="utf-8")
    print(f"Saved JSON report to {OUT_JSON}")


if __name__ == "__main__":
    main()

