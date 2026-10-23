"""Diagnose the high-rate sampling-rate variability (read-only).
Run:  python src/diagnose_fs.py
Needs data/processed/metadata/file_index.csv (built by build_index.py).
"""
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np
import scipy.io as sio

ROOT = Path(r"D:\New folder\NEW PRJ_109\Motor-Anomaly-Detection")
IDX = ROOT / "data" / "processed" / "metadata" / "file_index.csv"
NOMINAL = 64000.0

rows = list(csv.DictReader(open(IDX, encoding="utf-8")))
for r in rows:
    r["fs"] = float(r["fs_high_measured"])
    r["cond"] = "_".join(r["file"].split("_")[:3])
fs = np.array([r["fs"] for r in rows])

print("== 1) measured fs distribution (all files) ==")
pcts = [0, 1, 5, 25, 50, 75, 95, 99, 100]
print({f"p{p}": round(float(np.percentile(fs, p)), 1) for p in pcts})
bins = [(0, 64100), (64100, 65000), (65000, 68000), (68000, 1e9)]
print({f"{a:.0f}-{b:.0f}": int(((fs >= a) & (fs < b)).sum()) for a, b in bins})
by_c = defaultdict(list)
by_b = defaultdict(list)
for r in rows:
    by_c[r["cond"]].append(r["fs"])
    by_b[r["bearing"]].append(r["fs"])
print("per condition (n, median, max):")
for c, v in sorted(by_c.items()):
    print(f"  {c}: {len(v)}, {np.median(v):.1f}, {max(v):.1f}")
frac = sorted(((np.mean(np.array(v) > 65000), b) for b, v in by_b.items()), reverse=True)
print("bearings with highest share of files above 65 kHz:",
      [(b, round(f, 2)) for f, b in frac[:10] if f > 0])


def load(path):
    d = sio.loadmat(path, struct_as_record=False, squeeze_me=True)
    top = d[[k for k in d if not k.startswith("__")][0]]
    Y = {y.Name: y for y in top.Y}
    X = list(top.X)
    return Y, X


print("\n== 2+3) per-file checks: time-axis uniformity and current peak ==")
print("(peak = strongest spectral line of phase_current_1 between 20 and 500 Hz)")
hdr = ("cond", "file", "fs_meas", "fs_from_med_dt", "dt_outliers",
       "peakHz@nominal", "peakHz@measured", "ratio@nominal")
print(" | ".join(hdr))
spread = defaultdict(lambda: {"nom": [], "meas": []})
for cond in sorted(by_c):
    cr = sorted((r for r in rows if r["cond"] == cond), key=lambda r: r["fs"])
    pick = [cr[0], cr[1], cr[len(cr) // 2], cr[-3], cr[-2], cr[-1]]
    for r in pick:
        Y, X = load(ROOT / r["path"])
        t = np.asarray(X[1].Data, dtype=float)
        dt = np.diff(t)
        med = float(np.median(dt))
        outl = int(((dt > 1.5 * med) | (dt < 0.5 * med)).sum())
        x = np.asarray(Y["phase_current_1"].Data, dtype=float)
        x = (x - x.mean()) * np.hanning(len(x))
        spec = np.abs(np.fft.rfft(x))
        n = len(x)
        k = np.arange(len(spec))
        hz_nom = k / n * NOMINAL
        hz_meas = k / n * r["fs"]
        m = (hz_nom >= 20) & (hz_nom <= 500)
        kp = int(k[m][np.argmax(spec[m])])
        speed = float(np.median(np.asarray(Y["speed"].Data, dtype=float)))
        pn, pm = kp / n * NOMINAL, kp / n * r["fs"]
        spread[cond]["nom"].append(pn)
        spread[cond]["meas"].append(pm)
        print(f"{cond} | {r['file']} | {r['fs']:.0f} | {1/med:.0f} | {outl} | "
              f"{pn:.2f} | {pm:.2f} | {pn/(speed/60):.3f}")

print("\n== summary: spread of the peak frequency across the 6 files per condition ==")
print("(the smaller spread = the more plausible sampling rate)")
for cond, d in sorted(spread.items()):
    sn = max(d["nom"]) - min(d["nom"])
    sm = max(d["meas"]) - min(d["meas"])
    verdict = "nominal" if sn < sm else "measured"
    print(f"{cond}: spread@nominal={sn:.2f} Hz  spread@measured={sm:.2f} Hz  -> {verdict}")