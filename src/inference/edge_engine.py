"""Stage 7: Pure NumPy Edge Inference Engine for Bearing Anomaly Detection.

Contains the EdgeEngine class that:
  - Depends strictly on NumPy and Python stdlib (NO sklearn, scipy, or pandas).
  - Uses StreamingWindower to process streaming chunks of arbitrary size.
  - Computes time-domain statistics and FFT log sub-bands via pure NumPy.
  - Performs standardization and Ledoit-Wolf Mahalanobis distance scoring.
  - Implements a debounced state machine:
      NORMAL (0): Score <= threshold.
      WARNING (1): Score > threshold for 1-2 consecutive windows.
      ALARM (2): Score > threshold for >= 3 consecutive windows.
      Recovers to NORMAL after >= 3 consecutive windows below threshold.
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


class EdgeEngine:
    """NumPy-only streaming inference engine for edge anomaly detection."""

    def __init__(
        self,
        artifact_path: str | Path,
        alarm_persistence: int = 3,
        recovery_persistence: int = 3,
    ) -> None:
        """Initialize engine from exported model artifact (.npz).

        Parameters
        ----------
        artifact_path:
            Path to the anomaly_vib_v1.npz file.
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
        self.scaler_mean = np.asarray(data["scaler_mean"], dtype=np.float64)
        self.scaler_scale = np.asarray(data["scaler_scale"], dtype=np.float64)
        self.center = np.asarray(data["center"], dtype=np.float64)
        self.precision = np.asarray(data["precision"], dtype=np.float64)
        self.threshold = float(data["threshold"])
        self.nominal_fs = float(data["nominal_fs"])
        self.window_samples = int(data["window_samples"])
        self.n_bands = int(data["n_bands"])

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

    def _score_raw_window(self, win: np.ndarray) -> tuple[float, float]:
        """Extract features and calculate Mahalanobis distance with latency measurement."""
        t0 = time.perf_counter()

        # 1. Feature extraction via pure NumPy (13 features)
        feats, _ = extract_features(win, self.nominal_fs, self.n_bands)

        # 2. Log10 transformation on frequency sub-band features
        x = feats.astype(np.float64)
        x[self.log_col_mask] = np.log10(x[self.log_col_mask] + 1e-12)

        # 3. Standardization: z = (x - mean) / scale
        z = (x - self.scaler_mean) / self.scaler_scale

        # 4. Mahalanobis distance: sqrt((z - mu)^T * P * (z - mu))
        diff = z - self.center
        d_sq = float(np.sum(diff @ self.precision * diff))
        score = float(np.sqrt(max(0.0, d_sq)))

        t1 = time.perf_counter()
        latency_us = (t1 - t0) * 1e6
        return score, latency_us

    def score_features(self, feats: np.ndarray) -> np.ndarray:
        """Score pre-extracted feature vector(s) (13 vibration features) using pure NumPy."""
        x = np.array(feats, dtype=np.float64, copy=True)
        single = (x.ndim == 1)
        if single:
            x = x.reshape(1, -1)
        x[:, self.log_col_mask] = np.log10(x[:, self.log_col_mask] + 1e-12)
        z = (x - self.scaler_mean) / self.scaler_scale
        diff = z - self.center
        d_sq = np.sum(diff @ self.precision * diff, axis=1)
        scores = np.sqrt(np.maximum(0.0, d_sq))
        return scores[0] if single else scores

    def _update_state_machine(self, score: float) -> int:
        """Update debounced alarm state machine according to score and threshold."""
        if score > self.threshold:
            self.consecutive_above += 1
            self.consecutive_below = 0

            if self.consecutive_above >= self.alarm_persistence:
                self.alarm_state = STATE_ALARM
            elif self.alarm_state == STATE_ALARM:
                # Retain ALARM while score remains above threshold
                pass
            else:
                self.alarm_state = STATE_WARNING
        else:
            self.consecutive_below += 1
            self.consecutive_above = 0

            if self.consecutive_below >= self.recovery_persistence:
                self.alarm_state = STATE_NORMAL
            # Otherwise remains in current state until recovery threshold is reached

        return self.alarm_state

    def process_chunk(self, chunk: np.ndarray) -> list[dict[str, Any]]:
        """Feed a stream chunk and return evaluation results for completed windows.

        Parameters
        ----------
        chunk:
            1D array of raw vibration audio samples (float32 or float64).

        Returns
        -------
        list of dict:
            Metrics for each window completed during this chunk ingestion.
        """
        self.windower.feed(chunk)
        windows = self.windower.flush_windows()
        results = []

        for win in windows:
            self.window_counter += 1
            score, latency_us = self._score_raw_window(win)
            alarm_state = self._update_state_machine(score)

            # Monotone display mapping: 100% when score=0, 50% at threshold, 0% at 2*threshold
            health_pct = float(np.clip(100.0 * (1.0 - score / (2.0 * self.threshold)), 0.0, 100.0))

            results.append({
                "window_index": self.window_counter,
                "anomaly_score": round(score, 4),
                "threshold": round(self.threshold, 4),
                "health_pct": round(health_pct, 2),
                "alarm_state": alarm_state,
                "latency_us": round(latency_us, 1),
            })

        return results
