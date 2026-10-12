"""
Inspects every .mat file in the CWRU_48k_data folder (from the download
script) and prints what's inside each one: variable names, signal length,
duration, and basic stats. Run this first before writing any preprocessing
code, just to see exactly what you're working with.

Usage:
    pip install scipy numpy
    inspect_cwru_mat.py
"""

import os
import glob
import numpy as np
from scipy.io import loadmat

DATA_DIR = "CWRU_48k_data"
SAMPLE_RATE = 48000  # Hz, since these are all 48k Drive End files


def inspect_file(path):
    mat = loadmat(path)

    # Real variables only (scipy adds __header__, __version__, __globals__)
    real_keys = [k for k in mat.keys() if not k.startswith("__")]

    print(f"\n{'='*70}")
    print(f"File: {os.path.basename(path)}")
    print(f"Variables found: {real_keys}")

    for key in real_keys:
        arr = mat[key]
        if isinstance(arr, np.ndarray) and arr.size > 1:
            flat = arr.flatten()
            duration_sec = len(flat) / SAMPLE_RATE
            print(f"  {key}: shape={arr.shape}, length={len(flat)}, "
                  f"~{duration_sec:.2f}s @ {SAMPLE_RATE}Hz, "
                  f"min={flat.min():.4f}, max={flat.max():.4f}")
        else:
            print(f"  {key}: {arr}")  # e.g. RPM, which is often a small/scalar array


def main():
    files = sorted(glob.glob(os.path.join(DATA_DIR, "*.mat")))
    if not files:
        print(f"No .mat files found in '{DATA_DIR}'. "
              f"Run the download script first, or check the folder name.")
        return

    print(f"Found {len(files)} .mat files. Inspecting each one:\n")

    for f in files:
        try:
            inspect_file(f)
        except Exception as e:
            print(f"\nCould not read {f}: {e}")

    print(f"\n{'='*70}")
    print(f"Done. Inspected {len(files)} files.")
    print("Look for variable names ending in '_DE_time' (drive-end vibration, "
          "the one you want), '_FE_time' (fan-end, optional), and 'RPM'.")


if __name__ == "__main__":
    main()