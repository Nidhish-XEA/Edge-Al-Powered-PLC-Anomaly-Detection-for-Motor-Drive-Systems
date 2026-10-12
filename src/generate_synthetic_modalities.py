"""
Generates synthetic CURRENT and TEMPERATURE signals for every vibration
window in cwru_windowed_dataset.npz, driven by that window's real,
known ground truth (fault_type, severity, load, rpm) - NOT randomly.

This is a disclosed, physics-informed synthetic augmentation layer.
Vibration is real (CWRU). Current and temperature are calculated, not
measured - state this clearly in your paper's methodology section.

CURRENT MODEL (Motor Current Signature Analysis - MCSA):
    A healthy motor draws a clean sine wave at line frequency (60Hz).
    A bearing fault mechanically disturbs the motor at a specific
    "fault frequency" (different for each fault location), which shows
    up as a small extra oscillation riding on the main current wave.
    Fault frequencies are computed from standard bearing geometry
    equations using the CWRU drive-end bearing's known dimensions.

TEMPERATURE MODEL (first-order thermal heating):
    Temperature rises slowly towards a steady-state value that depends
    on load and fault severity (more friction = more heat), following
    the standard exponential heating curve used in motor thermal models.

Usage:
    pip install numpy
    python generate_synthetic_modalities.py
"""

import numpy as np

IN_FILE = "../data/cwru_windowed_dataset.npz"
OUT_FILE = "../data/cwru_multimodal_dataset.npz"

SAMPLE_RATE = 48000      # Hz, matches the vibration data
LINE_FREQ = 60            # Hz, US AC supply frequency

# CWRU drive-end bearing (SKF 6205-2RS JEM) geometry - these are the
# standard published dimensions used across CWRU-based papers.
N_BALLS = 9
BALL_DIAM = 0.3126        # inches
PITCH_DIAM = 1.537        # inches
CONTACT_ANGLE_DEG = 0

SEVERITY_TO_FLOAT = {"0.000": 0.0, "0.007": 0.007, "0.014": 0.014, "0.021": 0.021}


def fault_frequency_hz(fault_type, rpm):
    """
    Standard bearing fault characteristic frequency equations.
    fr = shaft rotation frequency (Hz)
    Returns the frequency (Hz) at which a fault of this type
    mechanically disturbs the bearing once per rotation cycle.
    """
    fr = rpm / 60.0
    ratio = (BALL_DIAM / PITCH_DIAM) * np.cos(np.radians(CONTACT_ANGLE_DEG))

    if fault_type == "InnerRace":
        return (N_BALLS / 2) * fr * (1 + ratio)
    elif fault_type in ("OuterRace6", "OuterRace3", "OuterRace12", "OuterRace"):
        return (N_BALLS / 2) * fr * (1 - ratio)
    elif fault_type == "Ball":
        return (PITCH_DIAM / (2 * BALL_DIAM)) * fr * (1 - ratio ** 2)
    else:  # Normal - no fault frequency
        return 0.0


def generate_current(n_samples, rpm, fault_type, severity_val, load):
    """One synthetic current window, same length as the vibration window."""
    t = np.arange(n_samples) / SAMPLE_RATE

    # Base current amplitude scales with load (more load = more current draw)
    base_amplitude = 1.0 + 0.3 * load
    current = base_amplitude * np.sin(2 * np.pi * LINE_FREQ * t)

    if fault_type != "Normal":
        f_fault = fault_frequency_hz(fault_type, rpm)

        # --- Modulation depth: partly grounded, partly assumed ---
        # REAL, CITED FACT: published MCSA studies report bearing-fault
        # current sidebands generally falling in the -60dB to -40dB range
        # below the fundamental (a real, published range).
        # ASSUMED, NOT CITED: no study links CWRU's specific defect sizes
        # (0.007"/0.014"/0.021") to an exact dB value - because current was
        # never recorded for these bearings, that data simply doesn't exist.
        # We ASSUME a monotonic mapping (bigger defect -> stronger effect,
        # spread evenly across the real range) as a disclosed modeling
        # choice, not a measured correspondence:
        #   0.007" -> -60 dB (weak end of the real range)
        #   0.014" -> -50 dB (midpoint)
        #   0.021" -> -40 dB (strong end of the real range)
        # State this assumption explicitly in your paper's methodology.
        db_by_severity = {0.007: -60, 0.014: -50, 0.021: -40}
        db = db_by_severity.get(severity_val, -55)
        realistic_modulation_depth = 10 ** (db / 20)  # dB -> linear ratio, e.g. -40dB -> 0.01

        # --- Disclosed amplification for learnability ---
        # A truly realistic 0.1-1% modulation is extremely subtle relative
        # to sensor noise and this model's small capacity. We amplify it by
        # a fixed, documented factor so the signal is learnable in a
        # proof-of-concept setting. Set to 1.0 to use the physically
        # realistic (much harder) version instead - report BOTH in your
        # paper if you have time, as a robustness/sensitivity comparison.
        AMPLIFICATION_FACTOR = 15.0
        modulation_depth = realistic_modulation_depth * AMPLIFICATION_FACTOR

        sideband = modulation_depth * np.sin(2 * np.pi * f_fault * t)
        current = current * (1 + sideband)

    # Realistic sensor/measurement noise
    current += np.random.normal(0, 0.02, size=n_samples)
    return current.astype(np.float32)


def generate_temperature(load, severity_val, file_progress):
    """
    One scalar temperature value per window.
    file_progress: 0.0 (start of recording) to 1.0 (end) - simulates
    gradual heating over the course of one recording.
    """
    ambient = 25.0  # deg C, typical lab ambient
    # Steady-state temperature rise: bigger with more load and worse fault
    steady_state_rise = 5.0 * load + 40.0 * severity_val
    tau = 0.3  # heating time-constant, in units of "fraction of file duration"

    rise_now = steady_state_rise * (1 - np.exp(-file_progress / tau))
    temperature = ambient + rise_now + np.random.normal(0, 0.3)  # sensor noise
    return np.float32(temperature)


def main():
    d = np.load(IN_FILE, allow_pickle=True)
    X_vib = d["X"]
    fault_type = d["fault_type"]
    severity = d["severity"]
    load = d["load"]
    rpm = d["rpm"]
    n = X_vib.shape[0]
    window_len = X_vib.shape[1]

    print(f"Generating current + temperature for {n} windows...")

    X_current = np.zeros_like(X_vib)
    temperature = np.zeros(n, dtype=np.float32)

    # Track position-within-file for the temperature ramp, since windows
    # from the same file appear consecutively (as produced by preprocess_cwru.py)
    prev_key = None
    idx_in_file = 0
    file_group_sizes = {}
    for i in range(n):
        key = (fault_type[i], severity[i], load[i], rpm[i])
        if key != prev_key:
            idx_in_file = 0
            prev_key = key
        idx_in_file += 1
        file_group_sizes[key] = idx_in_file  # will end up = total count per file after loop

    prev_key = None
    idx_in_file = 0
    for i in range(n):
        sev_val = SEVERITY_TO_FLOAT[str(severity[i])]
        key = (fault_type[i], severity[i], load[i], rpm[i])
        if key != prev_key:
            idx_in_file = 0
            prev_key = key
        total_in_file = file_group_sizes[key]
        progress = idx_in_file / max(total_in_file - 1, 1)
        idx_in_file += 1

        X_current[i] = generate_current(window_len, rpm[i], fault_type[i], sev_val, load[i])
        temperature[i] = generate_temperature(load[i], sev_val, progress)

        if (i + 1) % 5000 == 0:
            print(f"  {i + 1}/{n} done")

    np.savez_compressed(
        OUT_FILE,
        X_vibration=X_vib,
        X_current=X_current,
        temperature=temperature,
        fault_type=fault_type,
        severity=severity,
        load=load,
        rpm=rpm,
    )

    print(f"\nSaved multi-modal dataset to '{OUT_FILE}'")
    print(f"  X_vibration: {X_vib.shape}")
    print(f"  X_current:   {X_current.shape}")
    print(f"  temperature: {temperature.shape}, range "
          f"{temperature.min():.1f}-{temperature.max():.1f} C")


if __name__ == "__main__":
    main()