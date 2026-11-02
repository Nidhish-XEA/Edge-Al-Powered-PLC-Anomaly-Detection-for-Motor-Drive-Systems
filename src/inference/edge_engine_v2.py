"""Stage 7b: Pure NumPy Edge Inference Engine v2 with Condition-Aware Adaptation.

Contains the EdgeEngineV2 class that:
  - Depends strictly on NumPy and Python stdlib (NO sklearn, scipy, pandas, or torch).
  - Uses StreamingWindower to process streaming chunks of arbitrary size.
  - Computes time-domain statistics and FFT log sub-bands via pure NumPy.
  - Applies speed-stratified centering (N09 vs N15) and Ledoit-Wolf Mahalanobis distance scoring.
  - Applies condition-specific calibrated thresholds for industrial drive operation.
  - Implements the 3-window debounced state machine (NORMAL -> WARNING -> ALARM).
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np

from src.data.preprocess import StreamingWindower, extract_features

# State machine constants
STATE_NORMAL = 0
STATE_WARNING = 1
STATE_ALARM = 2


class EdgeEngineV2:
    """NumPy-only streaming inference engine v2 with condition-aware thresholding."""

    def __init__(
        self,
        artifact_path: str | Path,
        alarm_persistence: int = 3,
        recovery_persistence: int = 3,
    ) -> None:
        """Initialize engine from exported model v2 artifact (.npz).

        Parameters
        ----------
        artifact_path:
            Path to the anomaly_vib_v2.npz file.
        alarm_persistence:
            Number of consecutive anomalous windows required to transition to ALARM.
        recovery_persistence:
            Number of consecutive normal windows required to recover to NORMAL.
        """
        self.artifact_path = Path(artifact_path)
        if not self.artifact_path.exists():
            raise FileNotFoundError(f"Model artifact not found: {self.artifact_path}")

        # Load exported NumPy parameters
        data = np.load(self.artifact_path, allow_pickle=False)
        self.feature_names = [str(n) for n in data["feature_names"]]
        self.log_col_mask = np.asarray(data["log_col_mask"], dtype=bool)
        self.mean_n09 = np.asarray(data["mean_n09"], dtype=np.float64)
        self.mean_n15 = np.asarray(data["mean_n15"], dtype=np.float64)
        self.scaler_scale = np.asarray(data["scaler_scale"], dtype=np.float64)
        self.center = np.asarray(data["center"], dtype=np.float64)
        self.precision = np.asarray(data["precision"], dtype=np.float64)
        self.global_threshold = float(data["threshold"])
        self.nominal_fs = float(data["nominal_fs"])
        self.window_samples = int(data["window_samples"])
        self.n_bands = int(data["n_bands"])

        # Condition threshold map
        cond_keys = [str(k) for k in data["condition_keys"]]
        cond_thrs = [float(t) for t in data["condition_thresholds"]]
        self.condition_thresholds: dict[str, float] = dict(zip(cond_keys, cond_thrs))

        # Persistence thresholds
        self.alarm_persistence = int(alarm_persistence)
        self.recovery_persistence = int(recovery_persistence)

        # Internal state
        self.windower = StreamingWindower(
            win=self.window_samples,
            hop=self.window_samples,
        )
        self.window_counter = 0
        self.consecutive_above = 0
        self.consecutive_below = 0
        self.alarm_state = STATE_NORMAL

    def reset(self) -> None:
        """Reset internal streaming buffer and state machine counters."""
        self.windower.reset()
        self.window_counter = 0
        self.consecutive_above = 0
        self.consecutive_below = 0
        self.alarm_state = STATE_NORMAL

    def get_threshold(self, condition: str = "") -> float:
        """Return condition-specific threshold or global fallback."""
        if condition in self.condition_thresholds:
            return self.condition_thresholds[condition]
        return self.global_threshold

    def _score_raw_window(self, win: np.ndarray, condition: str = "") -> tuple[float, float]:
        """Extract features and calculate Mahalanobis distance with latency measurement."""
        t0 = time.perf_counter()

        # 1. Feature extraction via pure NumPy (13 vibration features)
        feats, _ = extract_features(win, self.nominal_fs, self.n_bands)

        # 2. Log10 transformation on frequency sub-band features
        x = feats.astype(np.float64)
        x[self.log_col_mask] = np.log10(x[self.log_col_mask] + 1e-12)

        # 3. Speed-stratified centering (N09 vs N15)
        mean_offset = self.mean_n09 if condition.startswith("N09") else self.mean_n15
        x_centered = x - mean_offset

        # 4. Scaling
        z = x_centered / self.scaler_scale

        # 5. Mahalanobis distance: sqrt((z - mu)^T * P * (z - mu))
        diff = z - self.center
        d_sq = float(np.sum(diff @ self.precision * diff))
        score = float(np.sqrt(max(0.0, d_sq)))

        t1 = time.perf_counter()
        latency_us = (t1 - t0) * 1e6
        return score, latency_us

    def score_features(self, feats: np.ndarray, condition: str = "") -> np.ndarray:
        """Score pre-extracted feature vector(s) using pure NumPy."""
        x = np.array(feats, dtype=np.float64, copy=True)
        single = (x.ndim == 1)
        if single:
            x = x.reshape(1, -1)
        x[:, self.log_col_mask] = np.log10(x[:, self.log_col_mask] + 1e-12)

        mean_offset = self.mean_n09 if condition.startswith("N09") else self.mean_n15
        x_centered = x - mean_offset
        z = x_centered / self.scaler_scale

        diff = z - self.center
        d_sq = np.sum(diff @ self.precision * diff, axis=1)
        scores = np.sqrt(np.maximum(0.0, d_sq))
        return scores[0] if single else scores

    def _update_state_machine(self, score: float, threshold: float) -> int:
        """Update debounced alarm state machine according to score and active threshold."""
        if score > threshold:
            self.consecutive_above += 1
            self.consecutive_below = 0

            if self.consecutive_above >= self.alarm_persistence:
                self.alarm_state = STATE_ALARM
            elif self.alarm_state == STATE_ALARM:
                pass
            else:
                self.alarm_state = STATE_WARNING
        else:
            self.consecutive_below += 1
            self.consecutive_above = 0

            if self.consecutive_below >= self.recovery_persistence:
                self.alarm_state = STATE_NORMAL

        return self.alarm_state

    def process_chunk(self, chunk: np.ndarray, condition: str = "") -> list[dict[str, Any]]:
        """Feed a stream chunk and return evaluation results for completed windows.

        Parameters
        ----------
        chunk:
            1D array of raw vibration audio samples (float32 or float64).
        condition:
            Operating condition string (e.g. 'N09_M07_F10', 'N15_M07_F10').

        Returns
        -------
        list of dict:
            Metrics for each window completed during this chunk ingestion.
        """
        active_thresh = self.get_threshold(condition)
        self.windower.feed(chunk)
        windows = self.windower.flush_windows()
        results = []

        for win in windows:
            self.window_counter += 1
            score, latency_us = self._score_raw_window(win, condition=condition)
            alarm_state = self._update_state_machine(score, active_thresh)

            # Monotone display mapping: 100% when score=0, 50% at threshold, 0% at 2*threshold
            health_pct = float(np.clip(100.0 * (1.0 - score / (2.0 * active_thresh)), 0.0, 100.0))

            results.append({
                "window_index": self.window_counter,
                "anomaly_score": round(score, 4),
                "threshold": round(active_thresh, 4),
                "condition": condition,
                "health_pct": round(health_pct, 2),
                "alarm_state": alarm_state,
                "latency_us": round(latency_us, 1),
            })

        return results

