"""Task C acceptance tests: preprocessing, loader, streaming windower.

Run: pytest tests/test_preprocessing.py -v -s
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
EXTRACTED = ROOT / "data" / "extracted" / "paderborn"
EXCLUDED_PATH = ROOT / "configs" / "excluded_files.txt"


# ── Helpers ───────────────────────────────────────────────────────────────────


def _load_excluded() -> frozenset[str]:
    names: set[str] = set()
    if EXCLUDED_PATH.exists():
        for line in EXCLUDED_PATH.read_text(encoding="utf-8").splitlines():
            name = line.split("#")[0].strip()
            if name:
                names.add(name)
    return frozenset(names)


def _find_mat(pattern: str) -> Path:
    files = sorted(EXTRACTED.rglob(pattern))
    if not files:
        pytest.skip(f"No MAT file matching '{pattern}' found in {EXTRACTED}")
    return files[0]


# ── 1. Streaming output == offline output ─────────────────────────────────────


class TestStreamingEqualsOffline:
    """StreamingWindower must produce identical windows as window_signal."""

    @pytest.fixture(autouse=True)
    def _import_preprocess(self) -> None:
        from src.data.preprocess import StreamingWindower, window_signal
        self.window_signal = window_signal
        self.StreamingWindower = StreamingWindower

    def _check(self, signal: np.ndarray, win: int, hop: int, chunk_size: int) -> None:
        # Offline reference
        offline = self.window_signal(signal, win, hop)

        # Streaming with fixed chunk size
        sw = self.StreamingWindower(win, hop)
        collected: list[np.ndarray] = []
        for start in range(0, len(signal), chunk_size):
            sw.feed(signal[start : start + chunk_size])
            collected.extend(sw.flush_windows())

        if len(offline) == 0:
            assert len(collected) == 0
            return

        streaming = np.stack(collected)
        assert streaming.shape == offline.shape, (
            f"shape mismatch: streaming={streaming.shape} offline={offline.shape}"
            f" (win={win} hop={hop} chunk={chunk_size})"
        )
        np.testing.assert_array_equal(streaming, offline, err_msg=(
            f"window values differ (win={win} hop={hop} chunk={chunk_size})"
        ))

    def test_chunk_equals_window(self) -> None:
        """Chunk size == window size."""
        rng = np.random.default_rng(0)
        x = rng.standard_normal(50_000).astype(np.float32)
        self._check(x, win=1024, hop=1024, chunk_size=1024)

    def test_chunk_1(self) -> None:
        """Chunk size of 1 sample (worst case)."""
        rng = np.random.default_rng(1)
        x = rng.standard_normal(4096).astype(np.float32)
        self._check(x, win=512, hop=512, chunk_size=1)

    def test_chunk_1000(self) -> None:
        """Chunk size of 1000 samples (does not align with window)."""
        rng = np.random.default_rng(2)
        x = rng.standard_normal(32000).astype(np.float32)
        self._check(x, win=16000, hop=16000, chunk_size=1000)

    def test_chunk_prime_7919(self) -> None:
        """Chunk size of 7919 (prime, does not align with 16000-sample window)."""
        rng = np.random.default_rng(3)
        x = rng.standard_normal(130_000).astype(np.float32)
        self._check(x, win=16000, hop=16000, chunk_size=7919)

    def test_overlapping_windows(self) -> None:
        """50% overlap: hop = win/2."""
        rng = np.random.default_rng(4)
        x = rng.standard_normal(20_000).astype(np.float32)
        self._check(x, win=4096, hop=2048, chunk_size=333)


# ── 2. Synthetic sine features ────────────────────────────────────────────────


class TestSineFeatures:
    """A sine wave of known amplitude A has RMS = A/sqrt(2)."""

    def test_rms_of_sine(self) -> None:
        from src.data.preprocess import extract_features

        fs = 1000.0
        win_s = 1.0
        n = int(fs * win_s)
        f0 = 50.0
        A = 3.0
        t = np.arange(n) / fs
        x = (A * np.sin(2 * np.pi * f0 * t)).astype(np.float32)

        features, names = extract_features(x, fs=fs, n_bands=8)
        rms_idx = names.index("rms")
        rms_measured = float(features[rms_idx])
        rms_expected = A / math.sqrt(2)

        assert abs(rms_measured - rms_expected) < 1e-3, (
            f"RMS mismatch: measured={rms_measured:.6f} expected={rms_expected:.6f}"
        )

    def test_peak_band_contains_sine(self) -> None:
        """The band containing f0 should have strictly higher energy than its neighbours."""
        from src.data.preprocess import extract_features

        fs = 1000.0
        n = 4096
        f0 = 100.0
        A = 5.0
        t = np.arange(n) / fs
        x = (A * np.sin(2 * np.pi * f0 * t)).astype(np.float32)

        features, names = extract_features(x, fs=fs, n_bands=8)
        band_names = [nm for nm in names if nm.startswith("band_")]
        band_vals = np.array([float(features[names.index(nm)]) for nm in band_names])

        # f0=100 Hz, fs/2=500 Hz → log-spaced over [1, 500] Hz
        # band with peak energy should clearly dominate
        peak_band = int(np.argmax(band_vals))
        assert band_vals[peak_band] > band_vals.sum() * 0.5, (
            f"Peak band {peak_band} has only {band_vals[peak_band]:.4f} "
            f"energy out of total {band_vals.sum():.4f} – "
            f"sine energy not concentrated as expected.\nBand energies: {band_vals}"
        )

    def test_feature_dtype_float32(self) -> None:
        """extract_features must return float32."""
        from src.data.preprocess import extract_features

        x = np.random.default_rng(5).standard_normal(16000).astype(np.float32)
        features, names = extract_features(x, fs=64000.0, n_bands=8)
        assert features.dtype == np.float32, f"dtype={features.dtype}"
        assert len(features) == len(names) == 5 + 8

    def test_feature_names_stable(self) -> None:
        """Feature name list must be identical across two calls (deterministic order)."""
        from src.data.preprocess import extract_features

        x = np.ones(1024, dtype=np.float32)
        _, names1 = extract_features(x, fs=64000.0, n_bands=8)
        _, names2 = extract_features(x, fs=64000.0, n_bands=8)
        assert names1 == names2


# ── 3. Loader tests ───────────────────────────────────────────────────────────


class TestLoader:
    """loader.load_recording returns expected channel lengths and types."""

    def test_healthy_file(self) -> None:
        """Load a healthy bearing file; check shapes and dtypes."""
        from src.data.loader import load_recording

        mat_path = _find_mat("N09_M07_F10_K001_1.mat")
        rec = load_recording(mat_path)

        assert rec.bearing == "K001"
        assert rec.condition == "N09_M07_F10"
        assert rec.repeat == 1

        # Channels are float32
        for arr_name in ("vibration", "current_1", "current_2", "force", "speed", "torque", "temp"):
            arr = getattr(rec, arr_name)
            assert arr.dtype == np.float32, f"{arr_name}.dtype={arr.dtype}"

        # High-rate channels have same length
        assert len(rec.vibration) == len(rec.current_1) == len(rec.current_2)
        assert len(rec.vibration) == len(rec.t_high)

        # Mech channels have same length
        assert len(rec.force) == len(rec.speed) == len(rec.torque) == len(rec.t_mech)

        # Reasonable sizes
        assert 200_000 < len(rec.vibration) < 400_000, (
            f"vibration length={len(rec.vibration)} out of expected range"
        )
        assert 14_000 < len(rec.force) < 20_000, (
            f"force length={len(rec.force)} out of expected range"
        )
        assert 3 <= len(rec.temp) <= 6

        # fs is reasonable
        assert 63_000 < rec.fs_high < 65_500
        assert 3_900 < rec.fs_mech < 4_100

        print(
            f"\n  healthy K001: vibration={rec.vibration.shape} "
            f"fs_high={rec.fs_high:.1f} duration={rec.duration_s:.4f}s"
        )

    def test_damaged_file(self) -> None:
        """Load a damaged bearing file (artificial: KA01)."""
        from src.data.loader import load_recording

        mat_path = _find_mat("*KA01_1.mat")
        rec = load_recording(mat_path)

        assert rec.bearing == "KA01"
        assert rec.vibration.dtype == np.float32
        assert len(rec.vibration) > 0

        print(
            f"\n  damaged KA01: vibration={rec.vibration.shape} "
            f"fs_high={rec.fs_high:.1f} duration={rec.duration_s:.4f}s"
        )

    def test_excluded_file_raises(self) -> None:
        """Loading the excluded file must raise RecordingLoadError."""
        from src.data.loader import RecordingLoadError, load_recording

        excluded = _load_excluded()
        assert excluded, "No excluded files found – check configs/excluded_files.txt"

        for fname in excluded:
            # Find the file on disk (it still physically exists)
            matches = sorted(EXTRACTED.rglob(fname))
            if not matches:
                pytest.skip(f"Excluded file {fname} not found on disk (may have been removed)")
            path = matches[0]
            with pytest.raises(RecordingLoadError, match="excluded"):
                load_recording(path)
            print(f"\n  Confirmed RecordingLoadError for excluded file: {fname}")


# ── 4. Mech context helper ────────────────────────────────────────────────────


class TestMechContext:
    """mech_context_for_window returns sensible values."""

    def test_exact_overlap(self) -> None:
        from src.data.preprocess import mech_context_for_window

        t_mech = np.array([0.0, 0.25, 0.5, 0.75, 1.0])
        force = np.array([10.0, 20.0, 30.0, 40.0, 50.0], dtype=np.float32)
        speed = np.array([100.0, 200.0, 300.0, 400.0, 500.0], dtype=np.float32)
        torque = np.array([1.0, 2.0, 3.0, 4.0, 5.0], dtype=np.float32)

        mf, ms, mt = mech_context_for_window(0.25, 0.75, t_mech, force, speed, torque)
        assert mf == pytest.approx(30.0)   # mean of [20, 30, 40]
        assert ms == pytest.approx(300.0)
        assert mt == pytest.approx(3.0)

    def test_no_overlap_falls_back_to_nearest(self) -> None:
        from src.data.preprocess import mech_context_for_window

        t_mech = np.array([0.0, 1.0, 2.0])
        force = np.array([10.0, 20.0, 30.0], dtype=np.float32)
        speed = np.array([1.0, 2.0, 3.0], dtype=np.float32)
        torque = np.array([0.1, 0.2, 0.3], dtype=np.float32)

        # Window at 0.3–0.4 s; nearest mech sample is at 0.0 s
        mf, ms, mt = mech_context_for_window(0.3, 0.4, t_mech, force, speed, torque)
        assert mf == pytest.approx(10.0)
        assert ms == pytest.approx(1.0)
        assert mt == pytest.approx(0.1)
