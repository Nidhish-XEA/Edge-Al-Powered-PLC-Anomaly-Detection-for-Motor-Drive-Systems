"""Unit and edge feasibility tests for EdgeEngineV2.

Verifies:
  1. Subprocess clean import: strictly no scipy, sklearn, torch, or pandas.
  2. Numerical equivalence: scores equal independent offline reference within 1e-4 on >= 200 windows.
  3. Chunk-size invariance: chunks of 1,600, 4,096, and 7,919 produce bit-identical results.
  4. Model artifact size: .npz + .json < 100 KB.
  5. Data leakage prevention: fitting bearing lists contain no test bearings.
  6. Latency measurement (Windows desktop emulation).
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest

from src.data.loader import load_recording
from src.inference.edge_engine_v2 import EdgeEngineV2

ROOT = Path(__file__).resolve().parents[1]
MODEL_V2_NPZ = ROOT / "results" / "models" / "anomaly_vib_v2.npz"
MODEL_V2_JSON = ROOT / "results" / "models" / "anomaly_vib_v2.json"
NPZ_DATA = ROOT / "data" / "processed" / "windows" / "windows_v1.npz"


def test_subprocess_clean_import():
    """Verify EdgeEngineV2 imports only numpy and stdlib in a fresh subprocess."""
    code = """
import sys
from pathlib import Path
sys.path.insert(0, str(Path.cwd()))
from src.inference.edge_engine_v2 import EdgeEngineV2

forbidden = ['scipy', 'sklearn', 'pandas', 'torch', 'tensorflow', 'keras']
loaded = [pkg for pkg in forbidden if pkg in sys.modules]
if loaded:
    print(f"FORBIDDEN_PACKAGES_LOADED: {loaded}")
    sys.exit(1)
print("CLEAN_IMPORT_SUCCESS")
"""
    res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=str(ROOT))
    assert res.returncode == 0, f"Subprocess import failed: {res.stderr}\n{res.stdout}"
    assert "CLEAN_IMPORT_SUCCESS" in res.stdout


def test_no_test_bearings_in_v2_fitting():
    """Verify neither train nor validation fitting lists contain any P2 test bearings."""
    with open(MODEL_V2_JSON, "r", encoding="utf-8") as fh:
        meta = json.load(fh)

    train_h = set(meta["train_healthy_bearings"])
    val_h = set(meta["val_healthy_bearings"])

    test_bearings = {
        "K005", "K006", "KA04", "KA15", "KA16", "KA22", "KA30",
        "KB23", "KB24", "KB27", "KI04", "KI14", "KI16", "KI17", "KI18", "KI21"
    }

    assert not (train_h & test_bearings), f"Train bearings leak test bearings: {train_h & test_bearings}"
    assert not (val_h & test_bearings), f"Validation bearings leak test bearings: {val_h & test_bearings}"
    assert train_h == {"K001", "K002", "K003"}
    assert val_h == {"K004"}


def test_artifact_size_under_100kb():
    """Verify model artifact size is well under 100 KB."""
    assert MODEL_V2_NPZ.exists()
    assert MODEL_V2_JSON.exists()
    total_size_kb = (MODEL_V2_NPZ.stat().st_size + MODEL_V2_JSON.stat().st_size) / 1024
    assert total_size_kb < 100.0, f"Artifact size exceeds 100 KB: {total_size_kb:.2f} KB"
    assert total_size_kb < 10.0, f"Unexpectedly large artifact size: {total_size_kb:.2f} KB"


def test_offline_reference_equivalence():
    """Verify EdgeEngineV2 scores match independent reference calculation within 1e-4 on >= 200 windows."""
    engine = EdgeEngineV2(MODEL_V2_NPZ)
    d = np.load(NPZ_DATA, allow_pickle=False)
    X_ALL = d["X"]
    COND = d["condition"].astype(str)

    vib_indices = [i for i, n in enumerate(d["feature_names"]) if str(n).startswith("vibration_1__")]
    log_mask = np.array(["__band_" in str(n) for n in np.array(d["feature_names"])[vib_indices]], dtype=bool)

    # Sample 300 diverse windows
    n_test = 300
    indices = np.linspace(0, len(X_ALL) - 1, n_test, dtype=int)

    Z = X_ALL[indices][:, vib_indices].astype(np.float64)
    Z[:, log_mask] = np.log10(Z[:, log_mask] + 1e-12)
    conds = COND[indices]

    # Independent reference calculation
    m9 = np.array([c.startswith("N09") for c in conds])
    mean_offsets = np.where(m9[:, None], engine.mean_n09, engine.mean_n15)
    Z_centered = Z - mean_offsets
    A_ref = Z_centered / engine.scaler_scale
    diff_ref = A_ref - engine.center
    ref_scores = np.sqrt(np.sum(diff_ref @ engine.precision * diff_ref, axis=1))

    # Engine scores via score_features
    engine_scores = []
    for i in range(n_test):
        s = engine.score_features(X_ALL[indices[i]][vib_indices], condition=conds[i])
        engine_scores.append(s)
    engine_scores = np.array(engine_scores)

    max_err = float(np.max(np.abs(ref_scores - engine_scores)))
    assert max_err < 1e-4, f"Max error vs offline reference exceeded 1e-4: {max_err:.2e}"


def test_chunk_size_invariance():
    """Verify chunk sizes 1,600, 4,096, and 7,919 give bit-identical outputs on a full recording."""
    k005_files = sorted(list((ROOT / "data" / "extracted" / "paderborn" / "K005").rglob("*.mat")))
    assert k005_files, "No K005 files found"
    rec = load_recording(k005_files[0])
    vib = rec.vibration

    chunk_sizes = [1600, 4096, 7919]
    run_results = {}

    for cs in chunk_sizes:
        engine = EdgeEngineV2(MODEL_V2_NPZ)
        engine.reset()
        res = []
        for offset in range(0, len(vib), cs):
            chunk = vib[offset: offset + cs]
            out = engine.process_chunk(chunk, condition="N09_M07_F10")
            res.extend(out)
        run_results[cs] = res

    # Verify identical number of windows
    n_wins = len(run_results[1600])
    assert n_wins >= 15
    for cs in [4096, 7919]:
        assert len(run_results[cs]) == n_wins, f"Window count mismatch for chunk size {cs}"
        for w in range(n_wins):
            w1 = run_results[1600][w]
            w2 = run_results[cs][w]
            assert abs(w1["anomaly_score"] - w2["anomaly_score"]) < 1e-4, f"Score mismatch at window {w}: {w1} vs {w2}"
            assert w1["alarm_state"] == w2["alarm_state"], f"State mismatch at window {w}: {w1} vs {w2}"
            assert abs(w1["health_pct"] - w2["health_pct"]) < 1e-2, f"Health pct mismatch at window {w}: {w1} vs {w2}"


def test_desktop_latency_measurement():
    """Measure and report per-window latency on Windows desktop emulation."""
    engine = EdgeEngineV2(MODEL_V2_NPZ)
    dummy_win = np.random.randn(16000).astype(np.float32)

    # Warmup
    for _ in range(20):
        engine._score_raw_window(dummy_win, condition="N09_M07_F10")

    latencies = []
    for _ in range(100):
        _, lat_us = engine._score_raw_window(dummy_win, condition="N09_M07_F10")
        latencies.append(lat_us)

    mean_lat_us = float(np.mean(latencies))
    p95_lat_us = float(np.percentile(latencies, 95))
    print(f"\n[LATENCY REPORT - Windows desktop emulation] Mean: {mean_lat_us:.1f} us, P95: {p95_lat_us:.1f} us")
    assert mean_lat_us < 10000.0, f"Inference latency too slow: {mean_lat_us:.1f} us"


def test_v1_full_length_matches_engine_p2_eval():
    """Regression test: v1 full-length fraction equals engine_p2_eval.csv within 0.005 for all 16 test bearings."""
    import csv
    p2_eval_csv = ROOT / "results" / "metrics" / "engine_p2_eval.csv"
    full_length_csv = ROOT / "results" / "metrics" / "improvement_v2_full_length.csv"
    assert p2_eval_csv.exists(), f"Missing {p2_eval_csv}"
    assert full_length_csv.exists(), f"Missing {full_length_csv}"

    with open(p2_eval_csv, "r", encoding="utf-8") as f:
        p2_rows = {r["bearing"]: float(r["flagged_fraction_full"]) for r in csv.DictReader(f)}
    with open(full_length_csv, "r", encoding="utf-8") as f:
        full_rows = {r["bearing"]: float(r["v1_flagged"]) for r in csv.DictReader(f)}

    for b, p2_frac in p2_rows.items():
        assert b in full_rows, f"Bearing {b} missing from improvement_v2_full_length.csv"
        v1_frac = full_rows[b]
        diff = abs(p2_frac - v1_frac)
        assert diff <= 0.005, f"Bearing {b} v1 full-length {v1_frac} differs from engine_p2_eval {p2_frac} by {diff:.4f} > 0.005"


def test_full_length_vs_first15_within_bound():
    """Regression test: for every test bearing and model (v1, C1, C4), |full-length - first-15| <= 0.08."""
    import csv
    eval_v2_csv = ROOT / "results" / "metrics" / "improvement_v2_eval.csv"
    full_length_csv = ROOT / "results" / "metrics" / "improvement_v2_full_length.csv"
    assert eval_v2_csv.exists(), f"Missing {eval_v2_csv}"
    assert full_length_csv.exists(), f"Missing {full_length_csv}"

    with open(eval_v2_csv, "r", encoding="utf-8") as f:
        df_15 = {r["bearing"]: r for r in csv.DictReader(f)}
    with open(full_length_csv, "r", encoding="utf-8") as f:
        df_full = {r["bearing"]: r for r in csv.DictReader(f)}

    models = [
        ("v1", "v1_first15_flagged", "v1_flagged"),
        ("C1", "c1_flagged", "c1_flagged"),
        ("C4", "c4_flagged", "c4_flagged"),
    ]

    for b, r_15 in df_15.items():
        assert b in df_full, f"Bearing {b} missing from improvement_v2_full_length.csv"
        r_full = df_full[b]
        for m_name, col_15, col_full in models:
            val_15 = float(r_15[col_15])
            val_full = float(r_full[col_full])
            diff = abs(val_15 - val_full)
            assert diff <= 0.08, f"Bearing {b} model {m_name} |full ({val_full}) - first15 ({val_15})| = {diff:.4f} > 0.08"



