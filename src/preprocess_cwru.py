"""
Loads every .mat file in CWRU_48k_data/, extracts the drive-end (DE)
vibration signal, slices it into fixed-size windows, and labels each
window with its fault type, fault severity, load, and RPM.

Output: one file, cwru_windowed_dataset.npz, containing:
    X          - (N, WINDOW_SIZE) vibration windows
    fault_type - (N,) e.g. "Normal", "InnerRace", "Ball", "OuterRace6", ...
    severity   - (N,) e.g. "0.000", "0.007", "0.014", "0.021" (inches)
    load       - (N,) integer 0-3 (HP)
    rpm        - (N,) integer, from the filename (approx. rated RPM)

Usage:
    pip install scipy numpy
    python preprocess_cwru.py
"""

import os
import re
import glob
import numpy as np
from scipy.io import loadmat

# Run this script from inside src/ - reads raw data one level up,
# writes the processed dataset into data/ (not mixed in with the scripts)
DATA_DIR = "../data/CWRU_48k_data"
OUT_FILE = "../data/cwru_windowed_dataset.npz"

WINDOW_SIZE = 1024   # samples per window (~21ms at 48kHz)
STRIDE = 512         # overlap between windows (512 = 50% overlap -> more samples)


def parse_filename(fname):
    """
    Filenames look like:
        Normal_load0_1797rpm_id97.mat
        0.007-InnerRace_load1_1772rpm_id110.mat
        0.007-OuterRace6_load2_1750rpm_id137.mat
    Extract fault_type, severity, load, rpm from the name itself.
    """
    base = os.path.basename(fname).replace(".mat", "")

    load_match = re.search(r"load(\d)", base)
    rpm_match = re.search(r"(\d+)rpm", base)
    load = int(load_match.group(1)) if load_match else -1
    rpm = int(rpm_match.group(1)) if rpm_match else -1

    if base.startswith("Normal"):
        fault_type = "Normal"
        severity = "0.000"
    else:
        # e.g. "0.007-InnerRace" -> severity="0.007", fault_type="InnerRace"
        sev_and_type = base.split("_")[0]  # "0.007-InnerRace"
        severity, fault_type = sev_and_type.split("-", 1)

    return fault_type, severity, load, rpm


def find_de_time_key(mat_dict):
    """CWRU .mat files store the signal under a key like 'X097_DE_time'."""
    for key in mat_dict.keys():
        if key.endswith("_DE_time"):
            return key
    return None


def window_signal(signal, window_size, stride):
    """Slice a 1D signal into overlapping fixed-size windows."""
    windows = []
    for start in range(0, len(signal) - window_size + 1, stride):
        windows.append(signal[start:start + window_size])
    return np.array(windows)


def main():
    files = sorted(glob.glob(os.path.join(DATA_DIR, "*.mat")))
    if not files:
        print(f"No .mat files found in '{DATA_DIR}'. Check the folder name/path.")
        return

    all_X, all_fault, all_sev, all_load, all_rpm = [], [], [], [], []

    for f in files:
        mat = loadmat(f)
        de_key = find_de_time_key(mat)
        if de_key is None:
            print(f"SKIP (no DE_time signal found): {os.path.basename(f)}")
            continue

        signal = mat[de_key].flatten().astype(np.float32)
        fault_type, severity, load, rpm = parse_filename(f)

        windows = window_signal(signal, WINDOW_SIZE, STRIDE)
        n = len(windows)

        all_X.append(windows)
        all_fault.extend([fault_type] * n)
        all_sev.extend([severity] * n)
        all_load.extend([load] * n)
        all_rpm.extend([rpm] * n)

        print(f"OK   {os.path.basename(f):45s} -> {n:4d} windows "
              f"({fault_type}, {severity}in, load {load}, {rpm}rpm)")

    X = np.concatenate(all_X, axis=0)
    fault_type = np.array(all_fault)
    severity = np.array(all_sev)
    load = np.array(all_load, dtype=np.int32)
    rpm = np.array(all_rpm, dtype=np.int32)

    np.savez_compressed(
        OUT_FILE,
        X=X,
        fault_type=fault_type,
        severity=severity,
        load=load,
        rpm=rpm,
    )

    print(f"\nSaved {X.shape[0]} windows, each {X.shape[1]} samples long, to '{OUT_FILE}'")
    print(f"Class balance (fault_type):")
    for cls, count in zip(*np.unique(fault_type, return_counts=True)):
        print(f"  {cls:15s}: {count}")


if __name__ == "__main__":
    main()