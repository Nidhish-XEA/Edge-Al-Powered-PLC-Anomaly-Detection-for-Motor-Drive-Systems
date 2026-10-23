"""Part 2E – Full Electrical-Line Consistency Check (all 2,559 recordings).

For every recording, computes the dominant spectral line of phase_current_1
in 20–500 Hz using nominal 64 kHz sampling, and compares it with
4 × shaft_frequency_Hz (= 4 × speed_rpm / 60) derived from the speed channel.

Reports how many recordings agree within 1 Hz.
Saves results/inspection/line_check_all.csv.
"""
from __future__ import annotations

import csv
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import scipy.io as sio

IDX_PATH = ROOT / "data" / "processed" / "metadata" / "file_index.csv"
OUT_CSV = ROOT / "results" / "inspection" / "line_check_all.csv"
NOMINAL_FS = 64000.0


def load_mat_channels(path: Path) -> dict:
    """Load phase_current_1 and speed channels from a MAT file."""
    d = sio.loadmat(str(path), struct_as_record=False, squeeze_me=True)
    top = d[[k for k in d if not k.startswith("__")][0]]
    Y = {y.Name: y for y in top.Y}
    return Y


def main() -> None:
    print("==========================================================================")
    print("  FULL ELECTRICAL-LINE CHECK (all 2,559 recordings)")
    print("  Dominant phase_current_1 line in 20-500 Hz vs 4 × shaft_freq")
    print("  Using nominal fs = 64,000 Hz")
    print("==========================================================================\n")

    idx_rows = list(csv.DictReader(open(IDX_PATH, encoding="utf-8")))
    total = len(idx_rows)
    print(f"Total recordings: {total}")

    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    out_rows = []
    agree_count = 0
    disagree_count = 0
    error_count = 0

    t0 = time.perf_counter()

    for i, r in enumerate(idx_rows, 1):
        fpath = ROOT / r["path"]
        try:
            Y = load_mat_channels(fpath)

            # Get phase_current_1
            i1 = np.asarray(Y["phase_current_1"].Data, dtype=np.float32)

            # Get speed (median RPM)
            speed_rpm = float(np.median(np.asarray(Y["speed"].Data, dtype=np.float32)))
            shaft_freq = speed_rpm / 60.0
            expected_elec_hz = 4.0 * shaft_freq  # 2 pole pairs × 2 (for 3-phase)

            # Hanning-windowed FFT at nominal 64 kHz
            n = len(i1)
            x = (i1 - i1.mean()) * np.hanning(n).astype(np.float32)
            spec = np.abs(np.fft.rfft(x))
            k = np.arange(len(spec))
            hz_nom = k / n * NOMINAL_FS

            # Search 20-500 Hz band
            mask = (hz_nom >= 20.0) & (hz_nom <= 500.0)
            kp = int(k[mask][np.argmax(spec[mask])])
            peak_hz = kp / n * NOMINAL_FS

            diff_hz = abs(peak_hz - expected_elec_hz)
            agrees = diff_hz <= 1.0

            if agrees:
                agree_count += 1
            else:
                disagree_count += 1

            out_rows.append({
                "file": r["file"],
                "bearing": r["bearing"],
                "condition": r["condition"],
                "speed_rpm": round(speed_rpm, 2),
                "shaft_freq_hz": round(shaft_freq, 4),
                "expected_elec_hz": round(expected_elec_hz, 4),
                "peak_current_hz": round(peak_hz, 4),
                "diff_hz": round(diff_hz, 4),
                "agrees_within_1hz": agrees,
            })

        except Exception as e:
            error_count += 1
            out_rows.append({
                "file": r["file"],
                "bearing": r["bearing"],
                "condition": r.get("condition", ""),
                "speed_rpm": "",
                "shaft_freq_hz": "",
                "expected_elec_hz": "",
                "peak_current_hz": "",
                "diff_hz": "",
                "agrees_within_1hz": f"ERROR: {e}",
            })

        if i % 200 == 0 or i == total:
            elapsed = time.perf_counter() - t0
            print(f"  Processed {i}/{total} ({elapsed:.1f}s) | Agree: {agree_count} | Disagree: {disagree_count} | Errors: {error_count}")

    # Write CSV
    fieldnames = ["file", "bearing", "condition", "speed_rpm", "shaft_freq_hz",
                  "expected_elec_hz", "peak_current_hz", "diff_hz", "agrees_within_1hz"]
    with OUT_CSV.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(out_rows)

    elapsed_total = time.perf_counter() - t0
    pct_agree = agree_count / total * 100 if total > 0 else 0

    print(f"\n{'='*70}")
    print(f"RESULTS:")
    print(f"  Total recordings:    {total}")
    print(f"  Agree within 1 Hz:   {agree_count} ({pct_agree:.1f}%)")
    print(f"  Disagree > 1 Hz:     {disagree_count} ({disagree_count/total*100:.1f}%)")
    print(f"  Errors:              {error_count}")
    print(f"  Total time:          {elapsed_total:.1f}s")
    print(f"  Saved to:            {OUT_CSV}")
    print(f"{'='*70}")


if __name__ == "__main__":
    main()
