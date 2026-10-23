"""Tests for pure-NumPy EdgeEngine inference, stream independence, and state machine."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from sklearn.covariance import LedoitWolf
from sklearn.preprocessing import StandardScaler

from src.inference.edge_engine import (
    STATE_ALARM,
    STATE_NORMAL,
    STATE_WARNING,
    EdgeEngine,
)

ROOT = Path(__file__).resolve().parents[1]
MODEL_NPZ = ROOT / "results" / "models" / "anomaly_vib_v1.npz"
WINDOWS_NPZ = ROOT / "data" / "processed" / "windows" / "windows_v1.npz"


@pytest.fixture(scope="module")
def engine():
    return EdgeEngine(MODEL_NPZ)


SPLIT_P2_PATH = ROOT / "data" / "processed" / "metadata" / "splits" / "p2.json"


def test_engine_scores_match_sklearn_reference(engine: EdgeEngine):
    """(a) Engine scores equal independent sklearn pipeline fitted from scratch within 1e-4 on >=200 windows."""
    import json

    # 1. Load P2 train split bearings and window dataset
    with SPLIT_P2_PATH.open(encoding="utf-8") as f:
        p2_split = json.load(f)
    train_bearings = p2_split["train"]["bearings"] if isinstance(p2_split["train"], dict) else p2_split["train"]

    d = np.load(WINDOWS_NPZ, allow_pickle=False)
    X_ALL = d["X"]
    NAMES = [str(n) for n in d["feature_names"]]
    BEAR = d["bearing"].astype(str)
    GROUP = d["group"].astype(str)

    # 2. Extract vibration-only features and log mask
    vib_indices = [i for i, n in enumerate(NAMES) if n.startswith("vibration_1__")]
    vib_names = [NAMES[i] for i in vib_indices]
    log_mask = np.array(["__band_" in n for n in vib_names], dtype=bool)

    tr_mask = np.isin(BEAR, train_bearings) & (GROUP == "healthy")
    X_tr_raw = X_ALL[tr_mask][:, vib_indices].astype(np.float64)

    # 3. Fit independent scikit-learn reference pipeline
    X_tr_log = X_tr_raw.copy()
    X_tr_log[:, log_mask] = np.log10(X_tr_log[:, log_mask] + 1e-12)

    scaler_ref = StandardScaler()
    A_tr = scaler_ref.fit_transform(X_tr_log)

    lw_ref = LedoitWolf()
    lw_ref.fit(A_tr)

    # 4. Select >= 200 evaluation windows (take 300 test windows from different bearings)
    te_mask = ~tr_mask
    X_te_raw = X_ALL[te_mask][:300][:, vib_indices].astype(np.float64)
    assert len(X_te_raw) >= 200, f"Expected >= 200 windows, got {len(X_te_raw)}"

    # 5. Compute sklearn reference scores
    X_te_log = X_te_raw.copy()
    X_te_log[:, log_mask] = np.log10(X_te_log[:, log_mask] + 1e-12)
    A_te = scaler_ref.transform(X_te_log)
    ref_scores = np.sqrt(lw_ref.mahalanobis(A_te))

    # 6. Compute pure-NumPy EdgeEngine scores via score_features
    engine_scores = engine.score_features(X_te_raw)

    max_diff = float(np.max(np.abs(ref_scores - engine_scores)))
    print(f"\nMeasured max abs difference vs independent sklearn pipeline: {max_diff:.4e}")
    assert max_diff < 1e-4, f"Engine scores deviate from independent sklearn pipeline: max diff {max_diff}"


def test_chunk_size_independence(engine: EdgeEngine):
    """(b) Identical window scores and states for chunk sizes 1,600 / 4,096 / 7,919."""
    # Generate 5 full windows of synthetic signal (5 * 16,000 = 80,000 samples)
    np.random.seed(42)
    signal = np.random.randn(80_000).astype(np.float32)

    chunk_sizes = [1600, 4096, 7919]
    run_outputs = []

    for chunk_sz in chunk_sizes:
        engine.reset()
        outputs = []
        for i in range(0, len(signal), chunk_sz):
            chunk = signal[i : i + chunk_sz]
            res = engine.process_chunk(chunk)
            outputs.extend(res)
        run_outputs.append(outputs)

    # Verify all chunk sizes emitted exactly 5 windows
    assert len(run_outputs[0]) == 5
    for outputs in run_outputs[1:]:
        assert len(outputs) == 5

    # Assert exact match of outputs across chunk sizes
    for w in range(5):
        w0 = run_outputs[0][w]
        w1 = run_outputs[1][w]
        w2 = run_outputs[2][w]

        assert w0["window_index"] == w1["window_index"] == w2["window_index"]
        assert np.isclose(w0["anomaly_score"], w1["anomaly_score"], atol=1e-4)
        assert np.isclose(w0["anomaly_score"], w2["anomaly_score"], atol=1e-4)
        assert w0["alarm_state"] == w1["alarm_state"] == w2["alarm_state"]
        assert np.isclose(w0["health_pct"], w1["health_pct"], atol=1e-2)


def test_no_heavy_dependencies_in_subprocess():
    """(c) Subprocess importing EdgeEngine must not have sklearn/scipy/pandas in sys.modules."""
    code = (
        "import sys\n"
        "from src.inference.edge_engine import EdgeEngine\n"
        "loaded = set(sys.modules.keys())\n"
        "forbidden = {'sklearn', 'scipy', 'pandas'}\n"
        "intersection = loaded & forbidden\n"
        "if intersection:\n"
        "    print(f'FAILED: {intersection}')\n"
        "    sys.exit(1)\n"
        "print('SUCCESS')\n"
    )

    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        cwd=str(ROOT),
    )
    assert proc.returncode == 0, f"Subprocess failed:\n{proc.stdout}\n{proc.stderr}"
    assert "SUCCESS" in proc.stdout


def test_alarm_state_machine_debounce_and_recovery(engine: EdgeEngine):
    """(d) Debounced state machine: NORMAL -> WARNING (1-2) -> ALARM (>=3) -> recovery after 3."""
    engine.reset()
    thr = engine.threshold
    above = thr + 5.0
    below = thr - 5.0

    # 1. Normal state initially
    assert engine.alarm_state == STATE_NORMAL

    # 2. Window 1 above threshold -> WARNING
    s = engine._update_state_machine(above)
    assert s == STATE_WARNING
    assert engine.consecutive_above == 1

    # 3. Window 2 above threshold -> WARNING
    s = engine._update_state_machine(above)
    assert s == STATE_WARNING
    assert engine.consecutive_above == 2

    # 4. Window 3 above threshold -> ALARM (>= 3 consecutive)
    s = engine._update_state_machine(above)
    assert s == STATE_ALARM
    assert engine.consecutive_above == 3

    # 5. Window 4 above threshold -> remains ALARM
    s = engine._update_state_machine(above)
    assert s == STATE_ALARM

    # 6. Window 5 below threshold -> remains ALARM (debounce 1/3)
    s = engine._update_state_machine(below)
    assert s == STATE_ALARM
    assert engine.consecutive_below == 1

    # 7. Window 6 below threshold -> remains ALARM (debounce 2/3)
    s = engine._update_state_machine(below)
    assert s == STATE_ALARM
    assert engine.consecutive_below == 2

    # 8. Window 7 below threshold -> recovers to NORMAL (debounce 3/3)
    s = engine._update_state_machine(below)
    assert s == STATE_NORMAL
    assert engine.consecutive_below == 3
