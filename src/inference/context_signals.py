"""Context signals for motor bearing monitoring.

Computes phase current statistics and temperature slot for a given vibration
window.  NumPy + stdlib only; no sklearn/scipy/pandas.

These signals are displayed alongside the anomaly score for situational
awareness.  They do NOT influence the anomaly score, health percentage, alarm
state or decision threshold — all of those are vibration-only.

Temperature convention
----------------------
The Paderborn dataset stores one temperature sample per ~1 second of recording
(nominal 1 Hz; 4 or 5 samples per 4-second recording).  The actual time axis
in the .mat file (X[XIndex-1].Data) confirms samples sit at approximately
t = 0, 1, 2, 3 [, 4] seconds.  We therefore use the floor of the window's
start time (in seconds) as the integer sample index.  This is documented in
``temp_for_window``.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np


def window_current_stats(
    win_i1: np.ndarray,
    win_i2: np.ndarray,
) -> dict[str, float]:
    """Compute phase-current statistics for one 16,000-sample window.

    Parameters
    ----------
    win_i1, win_i2:
        1-D float32/float64 arrays of exactly one window's samples from
        phase_current_1 and phase_current_2.  Units are whatever the .mat
        file stores (not labelled in the files).

    Returns
    -------
    dict with keys:
        rms_i1, rms_i2  – root-mean-square amplitude (float)
        p2p_i1, p2p_i2  – peak-to-peak amplitude (float)
    """
    w1 = np.asarray(win_i1, dtype=np.float64)
    w2 = np.asarray(win_i2, dtype=np.float64)

    rms_i1 = float(math.sqrt(float(np.mean(w1 * w1))))
    rms_i2 = float(math.sqrt(float(np.mean(w2 * w2))))
    p2p_i1 = float(np.max(w1) - np.min(w1))
    p2p_i2 = float(np.max(w2) - np.min(w2))

    return {
        "rms_i1": rms_i1,
        "rms_i2": rms_i2,
        "p2p_i1": p2p_i1,
        "p2p_i2": p2p_i2,
    }


def temp_for_window(
    temp_array: np.ndarray,
    window_index_in_recording: int,
    window_s: float = 0.25,
) -> float:
    """Return the temperature sample whose 1 Hz slot covers the window.

    The Paderborn temperature channel is sampled at nominal 1 Hz.  Sample k
    covers the 1-second interval starting at k seconds from the recording
    start.  We find k by flooring the window's start time.

    ``XIndex``-based verification on 10 recordings from different bearings
    and conditions confirms that samples sit at t ≈ 0, 1, 2, 3 [, 4] s
    (worst deviation < 5 ms from integer seconds).  The 1 Hz assumption is
    therefore used directly: ``k = int(start_s)`` clamped to [0, len-1].

    Parameters
    ----------
    temp_array:
        1-D array of temperature values (typically 4 or 5 elements).
    window_index_in_recording:
        0-based window index *within the current recording* (reset to 0 at
        the start of each recording; do NOT use the running global counter).
    window_s:
        Duration of one window in seconds (default 0.25 s = 16,000 / 64,000).

    Returns
    -------
    float
        Temperature value for the covering 1-second slot, or ``float('nan')``
        if ``temp_array`` is empty.
    """
    arr = np.asarray(temp_array, dtype=np.float64)
    if arr.size == 0:
        return float("nan")
    start_s = window_index_in_recording * window_s
    k = min(int(start_s), arr.size - 1)
    return float(arr[k])

