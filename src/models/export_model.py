"""Export the vibration-only Mahalanobis anomaly detection model trained on P2.

Generates:
  results/models/anomaly_vib_v1.npz   (NumPy arrays for pure-NumPy edge inference)
  results/models/anomaly_vib_v1.json  (Human-readable model metadata & provenance)

Run from project root:
    python src/models/export_model.py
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

OUT_NPZ = MODELS_DIR / "anomaly_vib_v1.npz"
OUT_JSON = MODELS_DIR / "anomaly_vib_v1.json"

THR_Q = 0.95
NOMINAL_FS = 64000.0
WINDOW_SAMPLES = 16000
N_BANDS = 8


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
    print("Loading window data and P2 split...")
    d = np.load(NPZ_DATA, allow_pickle=False)
    X_ALL = d["X"]
    NAMES = [str(n) for n in d["feature_names"]]
    BEAR = d["bearing"].astype(str)
    GROUP = d["group"].astype(str)

    sp = load_split_bearings(SPLIT_PATH)
    train_bearings = sp["train"]
    val_bearings = sp["val"]

    # Vibration-only channel features
    vib_indices = [i for i, n in enumerate(NAMES) if n.startswith("vibration_1__")]
    vib_names = [NAMES[i] for i in vib_indices]
    log_mask = np.array(["__band_" in n for n in vib_names], dtype=bool)

    # Filter to healthy training and validation windows
    tr_mask = np.isin(BEAR, train_bearings) & (GROUP == "healthy")
    va_mask = np.isin(BEAR, val_bearings) & (GROUP == "healthy")

    print(f"Training healthy windows   : {int(tr_mask.sum())} from {sorted(set(BEAR[tr_mask]))}")
    print(f"Validation healthy windows : {int(va_mask.sum())} from {sorted(set(BEAR[va_mask]))}")

    # Feature transformation (log10 on FFT sub-bands)
    Z_tr = X_ALL[tr_mask][:, vib_indices].astype(np.float64)
    Z_tr[:, log_mask] = np.log10(Z_tr[:, log_mask] + 1e-12)

    Z_va = X_ALL[va_mask][:, vib_indices].astype(np.float64)
    Z_va[:, log_mask] = np.log10(Z_va[:, log_mask] + 1e-12)

    # Fit Scaler & LedoitWolf on healthy training windows
    scaler = StandardScaler().fit(Z_tr)
    A_tr = scaler.transform(Z_tr)

    model = LedoitWolf().fit(A_tr)
    A_va = scaler.transform(Z_va)

    # Threshold = 95th percentile of validation scores
    s_va = np.sqrt(model.mahalanobis(A_va))
    threshold = float(np.quantile(s_va, THR_Q))

    # Verify pure-NumPy precision calculation matches scikit-learn
    diff_va = A_va - model.location_
    dist_np = np.sqrt(np.sum(diff_va @ model.precision_ * diff_va, axis=1))
    max_err = float(np.max(np.abs(s_va - dist_np)))
    print(f"Model precision verified (max error vs sklearn: {max_err:.2e})")
    print(f"Calibrated Threshold (Q{int(THR_Q*100)}): {threshold:.4f}")

    # Export NPZ artifact for pure-NumPy EdgeEngine
    np.savez_compressed(
        OUT_NPZ,
        feature_names=np.array(vib_names),
        log_col_mask=log_mask,
        scaler_mean=scaler.mean_.astype(np.float64),
        scaler_scale=scaler.scale_.astype(np.float64),
        center=model.location_.astype(np.float64),
        precision=model.precision_.astype(np.float64),
        threshold=np.float64(threshold),
        nominal_fs=np.float64(NOMINAL_FS),
        window_samples=np.int32(WINDOW_SAMPLES),
        n_bands=np.int32(N_BANDS),
    )

    # Export JSON artifact for provenance & documentation
    meta = {
        "version": "v1",
        "created_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "model_type": "mahalanobis_ledoit_wolf",
        "feature_set": "vibration_only",
        "feature_count": len(vib_names),
        "feature_names": vib_names,
        "threshold": threshold,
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
        "note": "Windows desktop emulation artifact; pure NumPy inference compatible.",
    }
    OUT_JSON.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    npz_size_kb = OUT_NPZ.stat().st_size / 1024
    json_size_kb = OUT_JSON.stat().st_size / 1024
    print(f"\nArtifacts exported successfully:")
    print(f"  {OUT_NPZ} ({npz_size_kb:.2f} KB)")
    print(f"  {OUT_JSON} ({json_size_kb:.2f} KB)")


if __name__ == "__main__":
    main()
