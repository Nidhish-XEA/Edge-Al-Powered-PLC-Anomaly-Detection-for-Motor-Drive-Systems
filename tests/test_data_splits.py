"""Task B acceptance tests for split files.

Run: pytest tests/test_data_splits.py -v
"""
from __future__ import annotations

import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[1]
SPLITS_DIR = ROOT / "data" / "processed" / "metadata" / "splits"
INDEX_PATH = ROOT / "data" / "processed" / "metadata" / "file_index.csv"
EXCLUDED_PATH = ROOT / "configs" / "excluded_files.txt"


# ── Helpers ───────────────────────────────────────────────────────────────────


def _load_index() -> list[dict[str, str]]:
    if not INDEX_PATH.exists():
        pytest.skip("file_index.csv not found; run src/data/build_index.py")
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


def _load_split(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _no_overlap(split: dict[str, Any]) -> None:
    """Assert no bearing appears in more than one of train/val/test."""
    sets = {
        "train": set(split["train"]["bearings"]),
        "val": set(split["val"]["bearings"]),
        "test": set(split["test"]["bearings"]),
    }
    tv = sets["train"] & sets["val"]
    tt = sets["train"] & sets["test"]
    vt = sets["val"] & sets["test"]
    assert not tv, f"train∩val bearings: {tv}"
    assert not tt, f"train∩test bearings: {tt}"
    assert not vt, f"val∩test bearings: {vt}"


def _all_bearings_covered(split: dict[str, Any], all_bearings: set[str]) -> None:
    """Assert union of train+val+test = all_bearings."""
    union = (
        set(split["train"]["bearings"])
        | set(split["val"]["bearings"])
        | set(split["test"]["bearings"])
    )
    assert union == all_bearings, (
        f"Union of split sets != all bearings.\n"
        f"Missing: {all_bearings - union}\n"
        f"Extra: {union - all_bearings}"
    )


def _bearings_consistent_with_files(
    split: dict[str, Any],
    bearing_to_files: dict[str, set[str]],
) -> None:
    """Assert all recordings of a bearing are in the same set."""
    for split_name in ("train", "val", "test"):
        part = split[split_name]
        for b in part["bearings"]:
            expected_files = bearing_to_files[b]
            actual_files = set(part["files"]) & expected_files
            assert actual_files == expected_files, (
                f"Bearing {b}: some files are not in {split_name}.\n"
                f"Missing: {expected_files - actual_files}"
            )
            # Also assert none of this bearing's files appear in other sets
            for other_name in ("train", "val", "test"):
                if other_name == split_name:
                    continue
                other_files = set(split[other_name]["files"]) & expected_files
                assert not other_files, (
                    f"Bearing {b} files found in {other_name} as well as {split_name}: "
                    f"{other_files}"
                )


def _excluded_absent(split: dict[str, Any], excluded: frozenset[str]) -> None:
    """Assert excluded files do not appear in any split."""
    all_files = (
        set(split["train"]["files"])
        | set(split["val"]["files"])
        | set(split["test"]["files"])
    )
    found = all_files & excluded
    assert not found, f"Excluded files found in split: {found}"


def _print_group_proportions(split: dict[str, Any], grp_labels: dict[str, str], label: str) -> None:
    print(f"\n  {label}")
    for part_name in ("train", "val", "test"):
        c: Counter[str] = Counter()
        for b in split[part_name]["bearings"]:
            c[grp_labels[b]] += 1
        print(f"    {part_name:5s}: {dict(c)}  (n_bearings={len(split[part_name]['bearings'])}"
              f"  n_recordings={split[part_name]['n_recordings']})")


# ── Fixtures ──────────────────────────────────────────────────────────────────


@pytest.fixture(scope="module")
def index_rows() -> list[dict[str, str]]:
    return _load_index()


@pytest.fixture(scope="module")
def excluded() -> frozenset[str]:
    return _load_excluded()


@pytest.fixture(scope="module")
def all_bearings(index_rows: list[dict[str, str]]) -> set[str]:
    return {r["bearing"] for r in index_rows}


@pytest.fixture(scope="module")
def bearing_to_files(index_rows: list[dict[str, str]]) -> dict[str, set[str]]:
    btf: dict[str, set[str]] = defaultdict(set)
    for r in index_rows:
        btf[r["bearing"]].add(r["file"])
    return dict(btf)


@pytest.fixture(scope="module")
def grp_labels(index_rows: list[dict[str, str]]) -> dict[str, str]:
    return {r["bearing"]: r["group"] for r in index_rows}


@pytest.fixture(scope="module")
def p1_splits() -> list[dict[str, Any]]:
    if not SPLITS_DIR.exists():
        pytest.skip("Splits directory not found; run src/data/make_splits.py")
    folds = []
    for i in range(3):
        p = SPLITS_DIR / f"p1_fold{i}.json"
        if not p.exists():
            pytest.skip(f"p1_fold{i}.json not found")
        folds.append(_load_split(p))
    return folds


@pytest.fixture(scope="module")
def p2_split() -> dict[str, Any]:
    p = SPLITS_DIR / "p2.json"
    if not p.exists():
        pytest.skip("p2.json not found; run src/data/make_splits.py")
    return _load_split(p)


# ── P1 tests ──────────────────────────────────────────────────────────────────


def test_p1_no_bearing_overlap(
    p1_splits: list[dict[str, Any]],
) -> None:
    """No bearing appears in >1 of train/val/test within any fold."""
    for fold in p1_splits:
        _no_overlap(fold)


def test_p1_all_bearings_covered(
    p1_splits: list[dict[str, Any]], all_bearings: set[str]
) -> None:
    """Union of train+val+test = all bearings in every fold."""
    for fold in p1_splits:
        _all_bearings_covered(fold, all_bearings)


def test_p1_bearings_consistent_with_files(
    p1_splits: list[dict[str, Any]], bearing_to_files: dict[str, set[str]]
) -> None:
    """All recordings of a bearing must be in the same split part."""
    for fold in p1_splits:
        _bearings_consistent_with_files(fold, bearing_to_files)


def test_p1_excluded_absent(
    p1_splits: list[dict[str, Any]], excluded: frozenset[str]
) -> None:
    """Excluded files must not appear in any P1 split."""
    for fold in p1_splits:
        _excluded_absent(fold, excluded)


def test_p1_test_has_2_healthy(
    p1_splits: list[dict[str, Any]], grp_labels: dict[str, str]
) -> None:
    """Each P1 fold test set must contain exactly 2 healthy bearings."""
    for fold in p1_splits:
        h_count = sum(1 for b in fold["test"]["bearings"] if grp_labels[b] == "healthy")
        assert h_count == 2, (
            f"Fold {fold['fold']} test set has {h_count} healthy bearings (expected 2)"
        )


def test_p1_val_has_at_least_1_healthy(
    p1_splits: list[dict[str, Any]], grp_labels: dict[str, str]
) -> None:
    """Each P1 fold val set must contain at least 1 healthy bearing."""
    for fold in p1_splits:
        h_count = sum(1 for b in fold["val"]["bearings"] if grp_labels[b] == "healthy")
        assert h_count >= 1, (
            f"Fold {fold['fold']} val set has {h_count} healthy bearings (need ≥1)"
        )


def test_p1_group_proportions(
    p1_splits: list[dict[str, Any]], grp_labels: dict[str, str]
) -> None:
    """Print group proportions for P1 (informational, always passes)."""
    print("\nP1 group proportions:")
    for fold in p1_splits:
        _print_group_proportions(fold, grp_labels, f"Fold {fold['fold']}")


# ── P2 tests ──────────────────────────────────────────────────────────────────


def test_p2_no_bearing_overlap(p2_split: dict[str, Any]) -> None:
    """No bearing appears in >1 of train/val/test in P2."""
    _no_overlap(p2_split)


def test_p2_all_bearings_covered(
    p2_split: dict[str, Any], all_bearings: set[str]
) -> None:
    """Union of P2 train+val+test = all bearings."""
    _all_bearings_covered(p2_split, all_bearings)


def test_p2_bearings_consistent_with_files(
    p2_split: dict[str, Any], bearing_to_files: dict[str, set[str]]
) -> None:
    """All recordings of a bearing are in the same P2 split part."""
    _bearings_consistent_with_files(p2_split, bearing_to_files)


def test_p2_excluded_absent(
    p2_split: dict[str, Any], excluded: frozenset[str]
) -> None:
    """Excluded files must not appear in P2 split."""
    _excluded_absent(p2_split, excluded)


def test_p2_all_real_in_test(
    p2_split: dict[str, Any], grp_labels: dict[str, str]
) -> None:
    """All 14 real-damage bearings must be in the P2 test set only."""
    real_bearings = {b for b, g in grp_labels.items() if g == "real"}
    test_bearings = set(p2_split["test"]["bearings"])
    assert real_bearings <= test_bearings, (
        f"Real bearings not in P2 test: {real_bearings - test_bearings}"
    )
    train_real = {b for b in p2_split["train"]["bearings"] if grp_labels[b] == "real"}
    val_real = {b for b in p2_split["val"]["bearings"] if grp_labels[b] == "real"}
    assert not train_real, f"Real bearings in P2 train: {train_real}"
    assert not val_real, f"Real bearings in P2 val: {val_real}"


def test_p2_healthy_split(
    p2_split: dict[str, Any], grp_labels: dict[str, str]
) -> None:
    """P2 healthy assignment: K001-K003=train, K004=val, K005-K006=test."""
    train_h = {b for b in p2_split["train"]["bearings"] if grp_labels[b] == "healthy"}
    val_h = {b for b in p2_split["val"]["bearings"] if grp_labels[b] == "healthy"}
    test_h = {b for b in p2_split["test"]["bearings"] if grp_labels[b] == "healthy"}

    assert train_h == {"K001", "K002", "K003"}, f"P2 train healthy: {train_h}"
    assert val_h == {"K004"}, f"P2 val healthy: {val_h}"
    assert test_h == {"K005", "K006"}, f"P2 test healthy: {test_h}"


def test_p2_val_has_one_ka_one_ki(
    p2_split: dict[str, Any], grp_labels: dict[str, str]
) -> None:
    """P2 val set must contain exactly 1 KA* and 1 KI* artificial bearing."""
    val_artificial = [
        b for b in p2_split["val"]["bearings"] if grp_labels[b] == "artificial"
    ]
    ka_val = [b for b in val_artificial if b.startswith("KA")]
    ki_val = [b for b in val_artificial if b.startswith("KI")]
    assert len(ka_val) == 1, f"P2 val should have 1 KA* artificial, got {ka_val}"
    assert len(ki_val) == 1, f"P2 val should have 1 KI* artificial, got {ki_val}"


def test_p2_group_proportions(
    p2_split: dict[str, Any], grp_labels: dict[str, str]
) -> None:
    """Print P2 group proportions (informational, always passes)."""
    print("\nP2 group proportions:")
    _print_group_proportions(p2_split, grp_labels, "P2")
