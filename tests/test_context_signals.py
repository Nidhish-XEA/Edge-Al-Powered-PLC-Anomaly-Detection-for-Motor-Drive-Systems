"""Unit tests for src/inference/context_signals.py.

Covers:
  - RMS of a pure sine (analytically known: A/sqrt(2))
  - Peak-to-peak of a linear ramp (max - min = known value)
  - temp_for_window slot mapping at window indices 0, 3, 4, 8, 15 for a
    4-element array
  - Empty temp array returns NaN
"""
from __future__ import annotations

import math
from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.inference.context_signals import temp_for_window, window_current_stats


# ── window_current_stats ──────────────────────────────────────────────────────

class TestWindowCurrentStats:
    N = 16_000  # one full window

    def _sine(self, amplitude: float, freq_hz: float = 50.0, fs: float = 64_000.0) -> np.ndarray:
        t = np.arange(self.N, dtype=np.float64) / fs
        return (amplitude * np.sin(2.0 * math.pi * freq_hz * t)).astype(np.float32)

    def _ramp(self, start: float, stop: float) -> np.ndarray:
        return np.linspace(start, stop, self.N, dtype=np.float32)

    def test_rms_known_sine(self):
        """RMS of A*sin should be A/sqrt(2)."""
        A = 3.0
        sig = self._sine(A)
        stats = window_current_stats(sig, sig)
        expected_rms = A / math.sqrt(2.0)
        assert abs(stats["rms_i1"] - expected_rms) < 1e-3, (
            f"rms_i1={stats['rms_i1']:.6f} expected≈{expected_rms:.6f}"
        )
        assert abs(stats["rms_i2"] - expected_rms) < 1e-3

    def test_rms_two_channels_different_amplitudes(self):
        A1, A2 = 2.0, 5.0
        s1 = self._sine(A1)
        s2 = self._sine(A2)
        stats = window_current_stats(s1, s2)
        assert abs(stats["rms_i1"] - A1 / math.sqrt(2.0)) < 1e-3
        assert abs(stats["rms_i2"] - A2 / math.sqrt(2.0)) < 1e-3

    def test_p2p_ramp(self):
        """p2p of a ramp from lo to hi should equal hi - lo."""
        lo, hi = -4.0, 7.0
        ramp = self._ramp(lo, hi)
        stats = window_current_stats(ramp, ramp)
        expected_p2p = hi - lo
        assert abs(stats["p2p_i1"] - expected_p2p) < 0.01, (
            f"p2p_i1={stats['p2p_i1']:.6f} expected≈{expected_p2p:.6f}"
        )
        assert abs(stats["p2p_i2"] - expected_p2p) < 0.01

    def test_constant_signal_p2p_zero_rms_nonzero(self):
        const = np.full(self.N, 2.5, dtype=np.float32)
        stats = window_current_stats(const, const)
        assert stats["p2p_i1"] == pytest.approx(0.0, abs=1e-6)
        assert stats["rms_i1"] == pytest.approx(2.5, abs=1e-6)

    def test_zero_signal(self):
        zero = np.zeros(self.N, dtype=np.float32)
        stats = window_current_stats(zero, zero)
        assert stats["rms_i1"] == 0.0
        assert stats["p2p_i1"] == 0.0

    def test_return_keys(self):
        z = np.zeros(self.N, dtype=np.float32)
        stats = window_current_stats(z, z)
        assert set(stats.keys()) == {"rms_i1", "rms_i2", "p2p_i1", "p2p_i2"}

    def test_all_values_float(self):
        z = np.zeros(self.N, dtype=np.float32)
        stats = window_current_stats(z, z)
        for k, v in stats.items():
            assert isinstance(v, float), f"{k} is {type(v)}"


# ── temp_for_window ───────────────────────────────────────────────────────────

class TestTempForWindow:
    # 4-element array: slot 0→T0, slot 1→T1, slot 2→T2, slot 3→T3
    TEMP4 = np.array([10.0, 20.0, 30.0, 40.0], dtype=np.float32)
    WINDOW_S = 0.25  # 16,000 samples / 64,000 Hz

    def test_window_0_slot_0(self):
        # start_s = 0 * 0.25 = 0.0  → k = 0
        assert temp_for_window(self.TEMP4, 0, self.WINDOW_S) == pytest.approx(10.0)

    def test_window_3_slot_0(self):
        # start_s = 3 * 0.25 = 0.75 → k = 0
        assert temp_for_window(self.TEMP4, 3, self.WINDOW_S) == pytest.approx(10.0)

    def test_window_4_slot_1(self):
        # start_s = 4 * 0.25 = 1.0  → k = 1
        assert temp_for_window(self.TEMP4, 4, self.WINDOW_S) == pytest.approx(20.0)

    def test_window_8_slot_2(self):
        # start_s = 8 * 0.25 = 2.0  → k = 2
        assert temp_for_window(self.TEMP4, 8, self.WINDOW_S) == pytest.approx(30.0)

    def test_window_15_slot_clamped(self):
        # start_s = 15 * 0.25 = 3.75 → k = 3 (last index; len-1 = 3)
        assert temp_for_window(self.TEMP4, 15, self.WINDOW_S) == pytest.approx(40.0)

    def test_window_16_clamps_to_last(self):
        # start_s = 16 * 0.25 = 4.0 → k = min(4, 3) = 3
        assert temp_for_window(self.TEMP4, 16, self.WINDOW_S) == pytest.approx(40.0)

    def test_empty_returns_nan(self):
        result = temp_for_window(np.array([], dtype=np.float32), 0, self.WINDOW_S)
        assert math.isnan(result), f"Expected NaN, got {result}"

    def test_empty_list_returns_nan(self):
        result = temp_for_window([], 5, self.WINDOW_S)
        assert math.isnan(result)

    def test_five_element_array_slot_4(self):
        temp5 = np.array([10.0, 20.0, 30.0, 40.0, 50.0], dtype=np.float32)
        # window 16: start_s=4.0 → k=4
        assert temp_for_window(temp5, 16, self.WINDOW_S) == pytest.approx(50.0)

    def test_returns_float(self):
        result = temp_for_window(self.TEMP4, 0, self.WINDOW_S)
        assert isinstance(result, float)

