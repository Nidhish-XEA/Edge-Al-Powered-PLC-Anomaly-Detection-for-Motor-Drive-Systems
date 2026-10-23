"""Stage 1c: (A) diagnose the file that failed to load,
(B) derive sampling rate / duration / NaN status for every file.
Run:  python src/inspect_rates.py
Writes results/inspection/file_meta.csv
"""
import csv
import statistics
from collections import Counter
from pathlib import Path

import numpy as np
import scipy.io as sio

ROOT = Path(r"D:\New folder\NEW PRJ_109\Motor-Anomaly-Detection")
EXTRACTED = ROOT / "data" / "extracted" / "paderborn"
OUT = ROOT / "results" / "inspection"
OUT.mkdir(parents=True, exist_ok=True)
BAD = "N15_M01_F10_KA08_2.mat"


def load(path):
    d = sio.loadmat(path, struct_as_record=False, squeeze_me=True)
    return d[[k for k in d if not k.startswith("__")][0]]


def as_list(v):
    if isinstance(v, np.ndarray) and v.dtype == object:
        return list(v.ravel())
    if isinstance(v, np.ndarray) and v.ndim == 0:
        return [v.item()]
    return [v]


def diagnose():
    p = next(EXTRACTED.rglob(BAD))
    sibs = [q.stat().st_size for q in p.parent.glob("*.mat")]
    print(f"--- A) diagnose {p}")
    print(f"size: {p.stat().st_size:,} B | folder median: "
          f"{int(statistics.median(sibs)):,} B | min {min(sibs):,} max {max(sibs):,}")
    try:
        print("whosmat:", sio.whosmat(p))
    except Exception as e:  # noqa: BLE001
        print("whosmat failed:", repr(e))
    for label, kw in [("default", {}),
                      ("squeeze_me", {"squeeze_me": True}),
                      ("struct_as_record=False", {"struct_as_record": False})]:
        try:
            d = sio.loadmat(p, **kw)
            print(f"loadmat[{label}] OK keys:", [k for k in d if not k.startswith('__')])
        except Exception as e:  # noqa: BLE001
            print(f"loadmat[{label}] FAILED:", repr(e))


def rate_and_dur(t):
    t = np.asarray(t, dtype=float).ravel()
    dur = float(t[-1] - t[0])
    return (len(t) - 1) / dur, dur


def scan():
    print("\n--- B) rates / durations / NaN scan")
    rows, errs = [], []
    hi, me, nan_files, mismatch = Counter(), Counter(), [], []
    durs_hi, durs_me = [], []
    for p in sorted(EXTRACTED.rglob("*.mat")):
        try:
            top = load(p)
            X = as_list(top.X)
            Y = {y.Name: y for y in as_list(top.Y)}
            fs_m, d_m = rate_and_dur(X[0].Data)
            fs_h, d_h = rate_and_dur(X[1].Data)
            hi[round(fs_h)] += 1
            me[round(fs_m)] += 1
            durs_hi.append(d_h)
            durs_me.append(d_m)
            bad_vals = any(
                not np.all(np.isfinite(np.asarray(Y[n].Data, dtype=float)))
                for n in ("vibration_1", "phase_current_1", "phase_current_2",
                          "force", "speed", "torque"))
            if bad_vals:
                nan_files.append(p.name)
            if len(Y["vibration_1"].Data) != len(X[1].Data):
                mismatch.append(p.name)
            rows.append([p.parent.name, p.name, len(X[1].Data), round(fs_h, 2),
                         round(d_h, 3), len(X[0].Data), round(fs_m, 2),
                         round(d_m, 3), int(bad_vals)])
        except Exception as e:  # noqa: BLE001
            errs.append((p.name, repr(e)))
    with open(OUT / "file_meta.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["folder", "file", "n_high", "fs_high", "dur_high_s",
                    "n_mech", "fs_mech", "dur_mech_s", "has_nan_inf"])
        w.writerows(rows)
    print(f"ok: {len(rows)} | errors: {len(errs)}")
    print("high-rate fs (Hz, rounded) -> files:", dict(hi.most_common(6)))
    print("mech fs (Hz, rounded) -> files:", dict(me.most_common(6)))
    print(f"high-rate duration s: min {min(durs_hi):.3f} "
          f"median {statistics.median(durs_hi):.3f} max {max(durs_hi):.3f}")
    print(f"mech duration s: min {min(durs_me):.3f} "
          f"median {statistics.median(durs_me):.3f} max {max(durs_me):.3f}")
    print("files with NaN/Inf:", len(nan_files), nan_files[:5])
    print("vibration length != time-axis length:", len(mismatch), mismatch[:5])
    for e in errs[:5]:
        print("ERR", e)


if __name__ == "__main__":
    diagnose()
    scan()