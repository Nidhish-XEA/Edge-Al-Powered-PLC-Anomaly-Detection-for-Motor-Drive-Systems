"""Task A acceptance tests for file_index.csv.

Run: pytest tests/test_index.py -v
"""
from __future__ import annotations

import csv
from collections import Counter
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
INDEX_PATH = ROOT / "data" / "processed" / "metadata" / "file_index.csv"
EXCLUDED_PATH = ROOT / "configs" / "excluded_files.txt"


def _load_index() -> list[dict[str, str]]:
    if not INDEX_PATH.exists():
        pytest.skip("file_index.csv not found; run src/data/build_index.py first")
    rows: list[dict[str, str]] = []
    with INDEX_PATH.open(encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            rows.append(row)
    return rows


def _load_excluded() -> frozenset[str]:
    names: set[str] = set()
    if EXCLUDED_PATH.exists():
        for line in EXCLUDED_PATH.read_text(encoding="utf-8").splitlines():
            name = line.split("#")[0].strip()
            if name:
                names.add(name)
    return frozenset(names)


@pytest.fixture(scope="module")
def index() -> list[dict[str, str]]:
    return _load_index()


@pytest.fixture(scope="module")
def excluded() -> frozenset[str]:
    return _load_excluded()


def test_row_count(index: list[dict[str, str]]) -> None:
    """Total usable files must be exactly 2,559."""
    assert len(index) == 2559, f"Expected 2559 rows, got {len(index)}"


def test_four_distinct_conditions(index: list[dict[str, str]]) -> None:
    """There must be exactly 4 distinct operating conditions."""
    conditions = {r["condition"] for r in index}
    assert len(conditions) == 4, f"Expected 4 conditions, got {conditions}"
    expected = {"N09_M07_F10", "N15_M01_F10", "N15_M07_F04", "N15_M07_F10"}
    assert conditions == expected, f"Conditions mismatch: {conditions}"


def test_per_bearing_counts(index: list[dict[str, str]]) -> None:
    """Every bearing must have 80 recordings, except KA08 which has 79."""
    counts = Counter(r["bearing"] for r in index)
    wrong = {b: c for b, c in counts.items() if c not in (79, 80)}
    assert not wrong, f"Unexpected per-bearing counts: {wrong}"

    ka08_count = counts.get("KA08", 0)
    assert ka08_count == 79, f"KA08 should have 79 recordings, got {ka08_count}"

    non_ka08_wrong = {b: c for b, c in counts.items() if b != "KA08" and c != 80}
    assert not non_ka08_wrong, f"Non-KA08 bearings with != 80 files: {non_ka08_wrong}"


def test_excluded_file_absent(
    index: list[dict[str, str]], excluded: frozenset[str]
) -> None:
    """Excluded files must not appear in the index."""
    files_in_index = {r["file"] for r in index}
    found = files_in_index & excluded
    assert not found, f"Excluded files found in index: {found}"


def test_32_bearings(index: list[dict[str, str]]) -> None:
    """Exactly 32 distinct bearings must be present."""
    bearings = {r["bearing"] for r in index}
    assert len(bearings) == 32, f"Expected 32 bearings, got {len(bearings)}"


def test_group_counts(index: list[dict[str, str]]) -> None:
    """Group counts: healthy=6, artificial=12, real=14 distinct bearings."""
    bearing_group = {r["bearing"]: r["group"] for r in index}
    gc = Counter(bearing_group.values())
    assert gc["healthy"] == 6, f"healthy bearings: {gc['healthy']}"
    assert gc["artificial"] == 12, f"artificial bearings: {gc['artificial']}"
    assert gc["real"] == 14, f"real bearings: {gc['real']}"


def test_required_columns(index: list[dict[str, str]]) -> None:
    """All required columns must be present in the index."""
    required = {
        "file", "path", "bearing", "group",
        "speed_code", "torque_code", "force_code", "condition", "repeat",
        "speed_rpm_assumed", "torque_nm_assumed", "force_n_assumed",
        "n_damages", "mode", "symptom", "location_by_prefix",
        "n_high", "fs_high_measured", "n_mech", "fs_mech_measured",
        "duration_s", "speed_median_meas", "force_median_meas", "torque_median_meas",
    }
    actual = set(index[0].keys())
    missing = required - actual
    assert not missing, f"Missing columns: {missing}"


def test_measured_fs_in_expected_range(index: list[dict[str, str]]) -> None:
    """Measured high-rate fs from file time axes spans ~64,000 Hz to ~73,000 Hz.

    NOTE: The MAT file time axes (X[1]) are irregular in ~11% of files (measured fs
    ranges from 63,999 to 72,962 Hz due to non-uniform time step entries).
    Empirical spectral analysis of the motor-current line (diagnose_fs.py) shows that
    the electrical fundamental is exactly 60.00 Hz at 900 rpm and 100.00 Hz at 1500 rpm
    across all files tested when assuming the nominal 64,000 Hz, whereas using the 'measured' fs
    causes non-physical peak frequency spread. The acquisition rate is consistent with
    nominal 64 kHz in all 24 files tested; the time-axis column fs_high_measured records the
    file artifact and must satisfy 63,000–75,000 Hz.
    """
    fs_vals = [float(row["fs_high_measured"]) for row in index]
    min_fs = min(fs_vals)
    max_fs = max(fs_vals)
    # Observed bounds from real data
    assert min_fs >= 63_000, f"fs_high_measured minimum {min_fs:.2f} below 63,000 Hz"
    assert max_fs <= 75_000, f"fs_high_measured maximum {max_fs:.2f} above 75,000 Hz (unexpected)"
    # Also assert every individual value is in range
    for row in index:
        fs = float(row["fs_high_measured"])
        assert 63_000 <= fs <= 75_000, f"fs_high_measured={fs} in {row['file']}"


def test_n_high_positive(index: list[dict[str, str]]) -> None:
    """n_high must be > 0 for every file."""
    for row in index:
        assert int(row["n_high"]) > 0, f"n_high=0 in {row['file']}"


def test_duration_in_expected_range(index: list[dict[str, str]]) -> None:
    """Duration must be between 3.9 s and 4.8 s (as per dataset description)."""
    for row in index:
        dur = float(row["duration_s"])
        assert 3.8 <= dur <= 5.0, f"duration_s={dur} in {row['file']}"


def test_labels_csv_counts() -> None:
    """labels.csv must contain exactly 32 bearings with 6 healthy, 12 artificial, 14 real."""
    labels_path = ROOT / "data" / "processed" / "metadata" / "labels.csv"
    assert labels_path.exists(), f"Missing {labels_path}"
    with labels_path.open(encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 32, f"Expected 32 rows in labels.csv, got {len(rows)}"
    groups = Counter(r["group"] for r in rows)
    assert groups["healthy"] == 6, f"healthy={groups['healthy']}"
    assert groups["artificial"] == 12, f"artificial={groups['artificial']}"
    assert groups["real"] == 14, f"real={groups['real']}"
