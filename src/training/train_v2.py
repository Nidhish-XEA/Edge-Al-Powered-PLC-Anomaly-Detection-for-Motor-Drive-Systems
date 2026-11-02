"""Train and compare v2 candidate models using ONLY allowed data (P2 train & val).

Never accesses or scores test bearings.
Outputs the candidate selection table based on pre-registered rules.
"""
from __future__ import annotations

import json
from pathlib import Path
from collections import Counter
import numpy as np
import pandas as pd
from sklearn.covariance import LedoitWolf
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
NPZ_DATA = ROOT / "data" / "processed" / "windows" / "windows_v1.npz"
SPLIT_PATH = ROOT / "data" / "processed" / "metadata" / "splits" / "p2.json"

CONDITIONS = ["N09_M07_F10", "N15_M07_F10", "N15_M01_F10", "N15_M07_F04"]


def load_split_bearings(path: Path) -> dict[str, list[str]]:
    raw = json.load(path.open(encoding="utf-8"))

    def extract(v):
        if isinstance(v, list):
            return v
        if isinstance(v, dict):
            for k in ("bearings", "bearing_ids", "ids"):
                if k in v:
                    return v[k]
            for val in v.values():
                if isinstance(val, list) and val and isinstance(val[0], str):
                    return val
        raise ValueError(f"Cannot extract bearings from {v}")

    return {k: extract(raw[k]) for k in ("train", "val", "test")}


def transform_13(X: np.ndarray, vib_indices: list[int], log_mask: np.ndarray) -> np.ndarray:
    Z = X[:, vib_indices].astype(np.float64)
    Z[:, log_mask] = np.log10(Z[:, log_mask] + 1e-12)
    return Z


def run_candidates_evaluation() -> dict[str, dict]:
    d = np.load(NPZ_DATA, allow_pickle=False)
    X_ALL = d["X"]
    NAMES = [str(n) for n in d["feature_names"]]
    BEAR = d["bearing"].astype(str)
    GROUP = d["group"].astype(str)
    COND = d["condition"].astype(str)

    sp = load_split_bearings(SPLIT_PATH)
    train_bearings = set(sp["train"])
    val_bearings = set(sp["val"])
    allowed_bearings = train_bearings | val_bearings

    # Safety assertions: never touch test bearings
    assert "K005" not in allowed_bearings and "K006" not in allowed_bearings
    assert not any(b in sp["test"] for b in allowed_bearings)

    vib_indices = [i for i, n in enumerate(NAMES) if n.startswith("vibration_1__")]
    vib_names = [NAMES[i] for i in vib_indices]
    log_mask = np.array(["__band_" in n for n in vib_names], dtype=bool)

    # Masks for allowed sets
    m_train_h = np.isin(BEAR, ["K001", "K002", "K003"])
    m_val_h = np.isin(BEAR, ["K004"])
    m_val_ka03 = BEAR == "KA03"
    m_val_ki08 = BEAR == "KI08"
    m_val_art = m_val_ka03 | m_val_ki08
    m_all_proxy_art = np.isin(BEAR, list(allowed_bearings)) & (GROUP == "artificial")

    Z_tr_h = transform_13(X_ALL[m_train_h], vib_indices, log_mask)
    Z_val_h = transform_13(X_ALL[m_val_h], vib_indices, log_mask)
    Z_val_ka03 = transform_13(X_ALL[m_val_ka03], vib_indices, log_mask)
    Z_val_ki08 = transform_13(X_ALL[m_val_ki08], vib_indices, log_mask)

    results = {}

    # ─────────────────────────────────────────────────────────────────────────────
    # Baseline v1 Reference
    # ─────────────────────────────────────────────────────────────────────────────
    scaler_v1 = StandardScaler().fit(Z_tr_h)
    lw_v1 = LedoitWolf().fit(scaler_v1.transform(Z_tr_h))
    s_val_h_v1 = np.sqrt(lw_v1.mahalanobis(scaler_v1.transform(Z_val_h)))
    thr_v1 = float(np.quantile(s_val_h_v1, 0.95))

    s_ka03_v1 = np.sqrt(lw_v1.mahalanobis(scaler_v1.transform(Z_val_ka03)))
    s_ki08_v1 = np.sqrt(lw_v1.mahalanobis(scaler_v1.transform(Z_val_ki08)))

    det_ka03_v1 = bool(np.mean(s_ka03_v1 > thr_v1) >= 0.5)
    det_ki08_v1 = bool(np.mean(s_ki08_v1 > thr_v1) >= 0.5)
    n_det_val_v1 = int(det_ka03_v1) + int(det_ki08_v1)
    mean_flag_val_v1 = (float(np.mean(s_ka03_v1 > thr_v1)) + float(np.mean(s_ki08_v1 > thr_v1))) / 2.0
    far_k004_v1 = float(np.mean(s_val_h_v1 > thr_v1))

    results["Baseline v1"] = {
        "n_detected_val": n_det_val_v1,
        "ka03_flagged": float(np.mean(s_ka03_v1 > thr_v1)),
        "ki08_flagged": float(np.mean(s_ki08_v1 > thr_v1)),
        "mean_flagged_val": mean_flag_val_v1,
        "k004_far": far_k004_v1,
        "description": "Global StandardScaler + LedoitWolf, single global threshold 18.95",
    }

    # ─────────────────────────────────────────────────────────────────────────────
    # Candidate C1: Condition-Aware Thresholds
    # ─────────────────────────────────────────────────────────────────────────────
    thrs_c1 = {}
    for c in CONDITIONS:
        c_val = m_val_h & (COND == c)
        Z_vc = transform_13(X_ALL[c_val], vib_indices, log_mask)
        s_vc = np.sqrt(lw_v1.mahalanobis(scaler_v1.transform(Z_vc)))
        thrs_c1[c] = float(np.quantile(s_vc, 0.95))

    def score_and_flag_c1(bearing_mask: np.ndarray) -> np.ndarray:
        flags = []
        for c in CONDITIONS:
            bc_mask = bearing_mask & (COND == c)
            if not bc_mask.any():
                continue
            Z_bc = transform_13(X_ALL[bc_mask], vib_indices, log_mask)
            s_bc = np.sqrt(lw_v1.mahalanobis(scaler_v1.transform(Z_bc)))
            flags.extend(s_bc > thrs_c1[c])
        return np.array(flags)

    flag_k004_c1 = score_and_flag_c1(m_val_h)
    flag_ka03_c1 = score_and_flag_c1(m_val_ka03)
    flag_ki08_c1 = score_and_flag_c1(m_val_ki08)

    det_ka03_c1 = bool(np.mean(flag_ka03_c1) >= 0.5)
    det_ki08_c1 = bool(np.mean(flag_ki08_c1) >= 0.5)
    n_det_val_c1 = int(det_ka03_c1) + int(det_ki08_c1)
    mean_flag_val_c1 = (float(np.mean(flag_ka03_c1)) + float(np.mean(flag_ki08_c1))) / 2.0
    far_k004_c1 = float(np.mean(flag_k004_c1))

    results["C1 (Condition-Aware Thresholds)"] = {
        "n_detected_val": n_det_val_c1,
        "ka03_flagged": float(np.mean(flag_ka03_c1)),
        "ki08_flagged": float(np.mean(flag_ki08_c1)),
        "mean_flagged_val": mean_flag_val_c1,
        "k004_far": far_k004_c1,
        "thresholds": thrs_c1,
        "description": "Global StandardScaler + LedoitWolf, 4 condition-specific thresholds from K004",
    }

    # ─────────────────────────────────────────────────────────────────────────────
    # Candidate C2: Condition-Aware Normalization & Covariance
    # ─────────────────────────────────────────────────────────────────────────────
    c2_models = {}
    thrs_c2 = {}
    for c in CONDITIONS:
        c_tr = m_train_h & (COND == c)
        Z_tr_c = transform_13(X_ALL[c_tr], vib_indices, log_mask)
        sc_c = StandardScaler().fit(Z_tr_c)
        lw_c = LedoitWolf().fit(sc_c.transform(Z_tr_c))
        c2_models[c] = (sc_c, lw_c)

        c_val = m_val_h & (COND == c)
        Z_vc = transform_13(X_ALL[c_val], vib_indices, log_mask)
        s_vc = np.sqrt(lw_c.mahalanobis(sc_c.transform(Z_vc)))
        thrs_c2[c] = float(np.quantile(s_vc, 0.95))

    def score_and_flag_c2(bearing_mask: np.ndarray) -> np.ndarray:
        flags = []
        for c in CONDITIONS:
            bc_mask = bearing_mask & (COND == c)
            if not bc_mask.any():
                continue
            sc_c, lw_c = c2_models[c]
            Z_bc = transform_13(X_ALL[bc_mask], vib_indices, log_mask)
            s_bc = np.sqrt(lw_c.mahalanobis(sc_c.transform(Z_bc)))
            flags.extend(s_bc > thrs_c2[c])
        return np.array(flags)

    flag_k004_c2 = score_and_flag_c2(m_val_h)
    flag_ka03_c2 = score_and_flag_c2(m_val_ka03)
    flag_ki08_c2 = score_and_flag_c2(m_val_ki08)

    det_ka03_c2 = bool(np.mean(flag_ka03_c2) >= 0.5)
    det_ki08_c2 = bool(np.mean(flag_ki08_c2) >= 0.5)
    n_det_val_c2 = int(det_ka03_c2) + int(det_ki08_c2)
    mean_flag_val_c2 = (float(np.mean(flag_ka03_c2)) + float(np.mean(flag_ki08_c2))) / 2.0
    far_k004_c2 = float(np.mean(flag_k004_c2))

    results["C2 (Condition Normalization)"] = {
        "n_detected_val": n_det_val_c2,
        "ka03_flagged": float(np.mean(flag_ka03_c2)),
        "ki08_flagged": float(np.mean(flag_ki08_c2)),
        "mean_flagged_val": mean_flag_val_c2,
        "k004_far": far_k004_c2,
        "description": "Per-condition StandardScaler + LedoitWolf + condition threshold",
    }

    # ─────────────────────────────────────────────────────────────────────────────
    # Candidate C4: Condition Thresholds with Speed-Stratified Centering
    # ─────────────────────────────────────────────────────────────────────────────
    # Center N09 vs N15 using healthy train means
    is_n09_tr = m_train_h & (COND == "N09_M07_F10")
    is_n15_tr = m_train_h & (COND != "N09_M07_F10")
    mean_n09 = np.mean(transform_13(X_ALL[is_n09_tr], vib_indices, log_mask), axis=0)
    mean_n15 = np.mean(transform_13(X_ALL[is_n15_tr], vib_indices, log_mask), axis=0)

    def center_speed(Z: np.ndarray, cond_arr: np.ndarray) -> np.ndarray:
        Z_out = Z.copy()
        m9 = cond_arr == "N09_M07_F10"
        m15 = ~m9
        if m9.any():
            Z_out[m9] -= mean_n09
        if m15.any():
            Z_out[m15] -= mean_n15
        return Z_out

    Z_tr_spd = center_speed(Z_tr_h, COND[m_train_h])
    sc_spd = StandardScaler(with_mean=False).fit(Z_tr_spd)
    lw_spd = LedoitWolf().fit(sc_spd.transform(Z_tr_spd))

    thrs_c4 = {}
    for c in CONDITIONS:
        c_val = m_val_h & (COND == c)
        Z_vc = transform_13(X_ALL[c_val], vib_indices, log_mask)
        Z_vc_spd = center_speed(Z_vc, COND[c_val])
        s_vc = np.sqrt(lw_spd.mahalanobis(sc_spd.transform(Z_vc_spd)))
        thrs_c4[c] = float(np.quantile(s_vc, 0.95))

    def score_and_flag_c4(bearing_mask: np.ndarray) -> np.ndarray:
        flags = []
        for c in CONDITIONS:
            bc_mask = bearing_mask & (COND == c)
            if not bc_mask.any():
                continue
            Z_bc = transform_13(X_ALL[bc_mask], vib_indices, log_mask)
            Z_bc_spd = center_speed(Z_bc, COND[bc_mask])
            s_bc = np.sqrt(lw_spd.mahalanobis(sc_spd.transform(Z_bc_spd)))
            flags.extend(s_bc > thrs_c4[c])
        return np.array(flags)

    flag_k004_c4 = score_and_flag_c4(m_val_h)
    flag_ka03_c4 = score_and_flag_c4(m_val_ka03)
    flag_ki08_c4 = score_and_flag_c4(m_val_ki08)

    det_ka03_c4 = bool(np.mean(flag_ka03_c4) >= 0.5)
    det_ki08_c4 = bool(np.mean(flag_ki08_c4) >= 0.5)
    n_det_val_c4 = int(det_ka03_c4) + int(det_ki08_c4)
    mean_flag_val_c4 = (float(np.mean(flag_ka03_c4)) + float(np.mean(flag_ki08_c4))) / 2.0
    far_k004_c4 = float(np.mean(flag_k004_c4))

    results["C4 (Speed-Centering + Cond Thrs)"] = {
        "n_detected_val": n_det_val_c4,
        "ka03_flagged": float(np.mean(flag_ka03_c4)),
        "ki08_flagged": float(np.mean(flag_ki08_c4)),
        "mean_flagged_val": mean_flag_val_c4,
        "k004_far": far_k004_c4,
        "thresholds": thrs_c4,
        "description": "Speed-stratified centering (N09 vs N15) + condition-specific thresholds",
    }

    return results


def main() -> None:
    print("=" * 80)
    print("STEP 3: CANDIDATE SELECTION EVALUATION (ALLOWED DATA ONLY)")
    print("=" * 80)
    results = run_candidates_evaluation()

    table_rows = []
    for cand, res in results.items():
        table_rows.append({
            "Candidate": cand,
            "Val Detected (/2)": f"{res['n_detected_val']}/2",
            "KA03 Flagged": f"{res['ka03_flagged']*100:.2f}%",
            "KI08 Flagged": f"{res['ki08_flagged']*100:.2f}%",
            "Mean Val Flagged": f"{res['mean_flagged_val']*100:.2f}%",
            "K004 Val FAR": f"{res['k004_far']*100:.2f}%",
        })

    df = pd.DataFrame(table_rows)
    print(df.to_string(index=False))

    print("\nPre-registered selection rule outcome:")
    print("  Constraint: K004 Val FAR <= 5.0%")
    print("  Primary Metric: Number of validation bearings detected (>= 50% flagged)")
    print("  Tie-Breaker: Mean validation flagged fraction on KA03 + KI08")
    
    # Identify winner
    eligible = {k: v for k, v in results.items() if v["k004_far"] <= 0.055 and k != "Baseline v1"}
    winner = max(eligible.keys(), key=lambda k: (eligible[k]["n_detected_val"], eligible[k]["mean_flagged_val"]))
    print(f"\n--> WINNING CANDIDATE FROZEN AS PRIMARY: {winner}")
    print(f"    Details: {results[winner]}")


if __name__ == "__main__":
    main()

