"""Tests for baseline anomaly detection outputs and validation protocol."""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
METRICS_DIR = ROOT / "results" / "metrics"
JSON_PATH = METRICS_DIR / "baseline_anomaly_v1.json"
CSV_PATH = METRICS_DIR / "baseline_anomaly_v1_per_bearing.csv"
SPLITS_DIR = ROOT / "data" / "processed" / "metadata" / "splits"
NPZ_PATH = ROOT / "data" / "processed" / "windows" / "windows_v1.npz"


def load_split_bearings(path: Path) -> dict[str, set[str]]:
    raw = json.load(path.open(encoding="utf-8"))

    def extract(v):
        if isinstance(v, list):
            return set(v)
        if isinstance(v, dict):
            for k in ("bearings", "bearing_ids", "ids"):
                if k in v:
                    return set(v[k])
            for val in v.values():
                if isinstance(val, list) and val and isinstance(val[0], str):
                    return set(val)
        raise ValueError(f"Cannot extract bearings from {v}")

    return {k: extract(raw[k]) for k in ("train", "val", "test")}


def test_baseline_files_exist_and_parse():
    """Assert output files exist and parse properly."""
    assert JSON_PATH.exists(), f"Missing {JSON_PATH}"
    assert CSV_PATH.exists(), f"Missing {CSV_PATH}"

    data = json.loads(JSON_PATH.read_text(encoding="utf-8"))
    assert isinstance(data, list)
    assert len(data) == 24  # 4 splits x 3 feature sets x 2 models

    with CSV_PATH.open(encoding="utf-8") as fh:
        reader = list(csv.DictReader(fh))
        assert len(reader) > 0
        expected_cols = {"split", "feature_set", "model", "bearing", "group", "n_windows", "flagged_fraction"}
        assert set(reader[0].keys()) == expected_cols


def test_no_bearing_overlap_in_splits():
    """Assert no bearing appears in more than one of train/val/test in any split."""
    split_files = sorted(SPLITS_DIR.glob("p1_fold*.json")) + sorted(SPLITS_DIR.glob("p2*.json"))
    assert len(split_files) >= 4, f"Expected at least 4 split files in {SPLITS_DIR}"

    for sp_file in split_files:
        sp = load_split_bearings(sp_file)
        tr, va, te = sp["train"], sp["val"], sp["test"]
        assert not (tr & va), f"Train/Val overlap in {sp_file.name}: {tr & va}"
        assert not (tr & te), f"Train/Test overlap in {sp_file.name}: {tr & te}"
        assert not (va & te), f"Val/Test overlap in {sp_file.name}: {va & te}"


def test_threshold_uses_healthy_validation_windows_only():
    """Assert n_val_h equals exactly the healthy windows in the validation set."""
    npz = np.load(NPZ_PATH, allow_pickle=False)
    bearings = npz["bearing"].astype(str)
    groups = npz["group"].astype(str)

    data = json.loads(JSON_PATH.read_text(encoding="utf-8"))

    split_files = {f.stem: f for f in sorted(SPLITS_DIR.glob("p1_fold*.json")) + sorted(SPLITS_DIR.glob("p2*.json"))}

    for row in data:
        sp_name = row["split"]
        assert sp_name in split_files, f"Unknown split {sp_name}"
        sp = load_split_bearings(split_files[sp_name])

        val_bearings = sp["val"]
        # Exactly healthy validation windows
        is_val_h = np.isin(bearings, list(val_bearings)) & (groups == "healthy")
        expected_n_val_h = int(is_val_h.sum())

        assert row["n_val_h"] == expected_n_val_h, (
            f"Row {row['split']} {row['feature_set']} {row['model']} has n_val_h={row['n_val_h']} "
            f"but expected {expected_n_val_h}"
        )
        assert expected_n_val_h > 0, f"Expected non-zero healthy val windows in {sp_name}"

        # Confirm val bearings that are non-healthy are not counted in n_val_h
        val_all_windows = int(np.isin(bearings, list(val_bearings)).sum())
        val_non_healthy = val_all_windows - expected_n_val_h
        if val_non_healthy > 0:
            assert row["n_val_h"] < val_all_windows, (
                f"Split {sp_name} has {val_non_healthy} non-healthy val windows, but n_val_h "
                f"matched total val windows ({row['n_val_h']})"
            )


def test_all_metric_values_in_valid_range():
    """Assert all metrics are in [0, 1] or NaN."""
    data = json.loads(JSON_PATH.read_text(encoding="utf-8"))
    metric_keys = [
        "auroc_all",
        "auroc_artificial",
        "auroc_real",
        "far_test_healthy",
        "recall_artificial",
        "recall_real",
    ]

    for r in data:
        for k in metric_keys:
            val = r[k]
            assert val is not None, f"Metric {k} is None in {r}"
            if math.isnan(val):
                continue
            assert 0.0 <= val <= 1.0, f"Metric {k}={val} outside [0, 1] in {r}"

    with CSV_PATH.open(encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            ff = float(row["flagged_fraction"])
            assert 0.0 <= ff <= 1.0, f"flagged_fraction={ff} outside [0, 1] in {row}"
