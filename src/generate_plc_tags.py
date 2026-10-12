"""
Generates PLC-style operational tags for every window and merges them
into the final multi-modal dataset (vibration + current + temperature +
PLC tags), ready for the fusion model.

IMPORTANT - what PLC tags do NOT include, and why:
    A real PLC reports what it measures/controls: load, speed, run state.
    It does NOT know whether a fault exists - that's what your model is
    trying to detect. So fault_type/severity are NEVER turned into PLC
    tags or fed as model input - they stay as labels (the answer key)
    only. Including them as an input would be data leakage: the model
    would be handed the answer instead of learning to detect it.

PLC tags generated (Modbus-style, scaled integers - real PLC registers
store integers, not clean decimals):
    plc_load_percent : 0-10000, representing 0.00%-100.00% (fixed-point,
                        2 decimals folded into the integer, as Modbus
                        register scaling commonly does)
    plc_rpm           : raw integer RPM, exactly as a real speed sensor
                        feeding a PLC register would report it
    plc_run_state     : 1 = running (constant here - all CWRU recordings
                        are taken while running; included for format
                        realism/completeness, e.g. if later mixed with
                        idle-state data)

Usage:
    pip install numpy
    python generate_plc_tags.py
"""

import numpy as np

IN_FILE = "../data/cwru_multimodal_dataset.npz"
OUT_FILE = "../data/cwru_multimodal_dataset.npz"  # overwrite with PLC tags added

MAX_LOAD_HP = 3  # CWRU's load conditions run 0-3 HP


def generate_plc_tags(load, rpm):
    """
    load: integer 0-3 (HP)
    rpm: integer RPM
    Returns PLC-style tag values, Modbus-register-formatted (integers).
    """
    load_percent_fixed_point = int(round((load / MAX_LOAD_HP) * 10000))  # e.g. 3/3 -> 10000 = 100.00%
    plc_rpm = int(rpm)  # already an integer, kept as-is for clarity
    run_state = 1  # all CWRU data is recorded while the motor is running
    return load_percent_fixed_point, plc_rpm, run_state


def main():
    d = np.load(IN_FILE, allow_pickle=True)

    load = d["load"]
    rpm = d["rpm"]
    n = len(load)

    plc_load_percent = np.zeros(n, dtype=np.int32)
    plc_rpm = np.zeros(n, dtype=np.int32)
    plc_run_state = np.zeros(n, dtype=np.int32)

    for i in range(n):
        lp, r, rs = generate_plc_tags(load[i], rpm[i])
        plc_load_percent[i] = lp
        plc_rpm[i] = r
        plc_run_state[i] = rs

    # Re-save everything that was already in the file, plus the 3 new PLC tags.
    # (fault_type and severity are kept ONLY as labels - never as PLC tags.)
    np.savez_compressed(
        OUT_FILE,
        X_vibration=d["X_vibration"],
        X_current=d["X_current"],
        temperature=d["temperature"],
        plc_load_percent=plc_load_percent,
        plc_rpm=plc_rpm,
        plc_run_state=plc_run_state,
        fault_type=d["fault_type"],   # LABEL ONLY - not a model input tag
        severity=d["severity"],       # LABEL ONLY - not a model input tag
        load=d["load"],
        rpm=d["rpm"],
    )

    print(f"Added PLC tags to '{OUT_FILE}'")
    print(f"  plc_load_percent range: {plc_load_percent.min()}-{plc_load_percent.max()} "
          f"(0-10000 = 0.00%-100.00%)")
    print(f"  plc_rpm range: {plc_rpm.min()}-{plc_rpm.max()}")
    print(f"  plc_run_state unique values: {np.unique(plc_run_state)}")
    print(f"\nDataset now contains: X_vibration, X_current, temperature, "
          f"plc_load_percent, plc_rpm, plc_run_state")
    print(f"(fault_type/severity kept as labels only - not used as PLC input tags)")


if __name__ == "__main__":
    main()