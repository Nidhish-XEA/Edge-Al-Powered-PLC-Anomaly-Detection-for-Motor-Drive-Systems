"""Export the vibration-only Mahalanobis anomaly detection model v2.

Pre-registered Candidate C4 (Speed-Centering + Condition-Aware Thresholds),
with full backward-compatible fallback threshold and per-condition threshold lookup.

Generates:
  results/models/anomaly_vib_v2.npz   (NumPy arrays for pure-NumPy edge inference)
  results/models/anomaly_vib_v2.json  (Human-readable model metadata & provenance)

Run from project root:
    python src/models/export_model_v2.py
"""
from __future__ import annotations

import datetime
import json
from pathlib import Path

import numpy as np
from sklearn.covariance import LedoitWolf
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
NPZ_DATA = ROOT / "data" / "processed" / "windows" / "windows_v1.npz"
SPLIT_PATH = ROOT / "data" / "processed" / "metadata" / "splits" / "p2.json"
MODELS_DIR = ROOT / "results" / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)

OUT_NPZ = MODELS_DIR / "anomaly_vib_v2.npz"
OUT_JSON = MODELS_DIR / "anomaly_vib_v2.json"

THR_Q = 0.95
NOMINAL_FS = 64000.0
WINDOW_SAMPLES = 16000
N_BANDS = 8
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


def main() -> None:
    print("Loading window data and P2 split for Model v2 export...")
    d = np.load(NPZ_DATA, allow_pickle=False)
    X_ALL = d["X"]
    NAMES = [str(n) for n in d["feature_names"]]
    BEAR = d["bearing"].astype(str)
    GROUP = d["group"].astype(str)
    COND = d["condition"].astype(str)

    sp = load_split_bearings(SPLIT_PATH)
    train_bearings = sp["train"]
    val_bearings = sp["val"]

    # Safety assertion: verify no test bearings used in fitting
    test_bearings = set(sp["test"])
    assert not (set(train_bearings) & test_bearings)
    assert not (set(val_bearings) & test_bearings)

    # Vibration-only channel features (13 features)
    vib_indices = [i for i, n in enumerate(NAMES) if n.startswith("vibration_1__")]
    vib_names = [NAMES[i] for i in vib_indices]
    log_mask = np.array(["__band_" in n for n in vib_names], dtype=bool)

    # Masks for healthy training and validation windows
    tr_mask = np.isin(BEAR, train_bearings) & (GROUP == "healthy")
    va_mask = np.isin(BEAR, val_bearings) & (GROUP == "healthy")

    print(f"Training healthy windows   : {int(tr_mask.sum())} from {sorted(set(BEAR[tr_mask]))}")
    print(f"Validation healthy windows : {int(va_mask.sum())} from {sorted(set(BEAR[va_mask]))}")

    # Log10 transform on FFT sub-bands
    def transform_feat(X_in):
        Z = X_in[:, vib_indices].astype(np.float64)
        Z[:, log_mask] = np.log10(Z[:, log_mask] + 1e-12)
        return Z

    Z_tr = transform_feat(X_ALL[tr_mask])
    Z_va = transform_feat(X_ALL[va_mask])

    # Compute speed-stratified centering offsets on healthy train windows (N09 vs N15)
    is_n09_tr = COND[tr_mask] == "N09_M07_F10"
    is_n15_tr = ~is_n09_tr
    mean_n09 = np.mean(Z_tr[is_n09_tr], axis=0)
    mean_n15 = np.mean(Z_tr[is_n15_tr], axis=0)

    def apply_speed_centering(Z, cond_arr):
        Z_out = Z.copy()
        m9 = cond_arr == "N09_M07_F10"
        m15 = ~m9
        if m9.any():
            Z_out[m9] -= mean_n09
        if m15.any():
            Z_out[m15] -= mean_n15
        return Z_out

    Z_tr_centered = apply_speed_centering(Z_tr, COND[tr_mask])
    scaler = StandardScaler(with_mean=False).fit(Z_tr_centered)
    A_tr = scaler.transform(Z_tr_centered)

    model = LedoitWolf().fit(A_tr)

    # Compute validation scores per condition on K004
    Z_va_centered = apply_speed_centering(Z_va, COND[va_mask])
    A_va = scaler.transform(Z_va_centered)
    diff_va = A_va - model.location_
    dist_va = np.sqrt(np.sum(diff_va @ model.precision_ * diff_va, axis=1))

    # Condition-specific thresholds (95th percentile per condition)
    cond_thresholds = {}
    for c in CONDITIONS:
        c_mask = COND[va_mask] == c
        cond_thresholds[c] = float(np.quantile(dist_va[c_mask], THR_Q))
        print(f"  Condition threshold {c:12s}: {cond_thresholds[c]:.4f}")

    global_fallback_thr = float(np.quantile(dist_va, THR_Q))
    print(f"  Global fallback threshold  : {global_fallback_thr:.4f}")

    # Export NPZ artifact
    cond_keys_arr = np.array(CONDITIONS)
    cond_thrs_arr = np.array([cond_thresholds[c] for c in CONDITIONS], dtype=np.float64)

    np.savez_compressed(
        OUT_NPZ,
        feature_names=np.array(vib_names),
        log_col_mask=log_mask,
        mean_n09=mean_n09.astype(np.float64),
        mean_n15=mean_n15.astype(np.float64),
        scaler_scale=scaler.scale_.astype(np.float64),
        center=model.location_.astype(np.float64),
        precision=model.precision_.astype(np.float64),
        threshold=np.float64(global_fallback_thr),
        condition_keys=cond_keys_arr,
        condition_thresholds=cond_thrs_arr,
        nominal_fs=np.float64(NOMINAL_FS),
        window_samples=np.int32(WINDOW_SAMPLES),
        n_bands=np.int32(N_BANDS),
    )

    # Export JSON artifact
    meta = {
        "version": "v2",
        "created_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "model_type": "mahalanobis_speed_stratified_cond_thresholds",
        "candidate": "C4",
        "feature_set": "vibration_only",
        "feature_count": len(vib_names),
        "feature_names": vib_names,
        "threshold_global_fallback": global_fallback_thr,
        "condition_thresholds": cond_thresholds,
        "quantile": THR_Q,
        "nominal_fs": NOMINAL_FS,
        "window_samples": WINDOW_SAMPLES,
        "window_s": WINDOW_SAMPLES / NOMINAL_FS,
        "n_bands": N_BANDS,
        "protocol": "P2",
        "train_healthy_bearings": sorted(list(set(BEAR[tr_mask]))),
        "val_healthy_bearings": sorted(list(set(BEAR[va_mask]))),
        "n_train_windows": int(tr_mask.sum()),
        "n_val_windows": int(va_mask.sum()),
        "note": "Pre-registered Model v2: Speed-stratified centering + condition-specific thresholds.",
    }
    OUT_JSON.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    npz_size_kb = OUT_NPZ.stat().st_size / 1024
    json_size_kb = OUT_JSON.stat().st_size / 1024
    print(f"\nModel v2 artifacts exported successfully:")
    print(f"  {OUT_NPZ} ({npz_size_kb:.2f} KB)")
    print(f"  {OUT_JSON} ({json_size_kb:.2f} KB)")


if __name__ == "__main__":
    main()

