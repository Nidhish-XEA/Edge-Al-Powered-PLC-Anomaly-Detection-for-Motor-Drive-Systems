"""Stage 1: verify extraction + inspect Paderborn .mat files.
Run from the project root:  python src/inspect_paderborn.py [--scan]
Read-only. Writes results/inspection/mat_scan.csv with --scan.
"""
import csv
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import scipy.io as sio

ROOT = Path(r"D:\New folder\NEW PRJ_109\Motor-Anomaly-Detection")
EXTRACTED = ROOT / "data" / "extracted" / "paderborn"
OUT = ROOT / "results" / "inspection"
OUT.mkdir(parents=True, exist_ok=True)


def load(path):
    d = sio.loadmat(path, struct_as_record=False, squeeze_me=True)
    key = [k for k in d if not k.startswith("__")][0]
    return d[key]


def as_list(v):
    """Normalise a scalar / ndarray / object-array into a Python list."""
    if isinstance(v, np.ndarray) and v.dtype == object:
        return list(v.ravel())
    if isinstance(v, np.ndarray) and v.ndim == 0:
        return [v.item()]
    return [v]


def channels(top):
    """Return [(name, data_array, description)] for either known layout:
    (a) X is an array of structs, one per channel
    (b) X is one struct whose Name/Data are arrays over channels."""
    out = []
    for ch in as_list(top.X):
        names = getattr(ch, "Name", None)
        datas = getattr(ch, "Data", None)
        descs = getattr(ch, "Description", "")
        if isinstance(names, str):          # layout (a)
            out.append((names, np.asarray(datas), descs))
        else:                               # layout (b)
            n, d = as_list(names), as_list(datas)
            ds = as_list(descs)
            if len(ds) != len(n):
                ds = [""] * len(n)
            out.extend((str(a), np.asarray(b), str(c)) for a, b, c in zip(n, d, ds))
    return out


def part1_inventory():
    folders = sorted(p for p in EXTRACTED.iterdir() if p.is_dir())
    mats = list(EXTRACTED.rglob("*.mat"))
    pdfs = list(EXTRACTED.rglob("*.pdf"))
    print(f"folders: {len(folders)} | .mat: {len(mats)} | pdf: {len(pdfs)}")
    bad = {f.name: len(list(f.rglob('*.mat'))) for f in folders
           if len(list(f.rglob('*.mat'))) != 80}
    print("folders with != 80 .mat:", bad or "none")
    print("zero-byte .mat:", sum(p.stat().st_size == 0 for p in mats))
    return mats


def describe(path):
    top = load(path)
    print(f"\n=== {path.name}")
    print("fields:", top._fieldnames)
    X = top.X
    print("RAW LAYOUT -> type(X):", type(X).__name__,
          "| shape:", getattr(X, "shape", None),
          "| type(X.Name):", type(getattr(X, "Name", None)).__name__)
    for f in ("Info", "Description"):
        v = getattr(top, f, None)
        print(f"{f}:", (v if isinstance(v, str) else type(v).__name__))
    for i, (name, data, desc) in enumerate(channels(top)):
        data = data.ravel()
        rng = (f"min={data.min():.4g} max={data.max():.4g}"
               if data.size and data.dtype.kind in "fiu" else "")
        print(f"  [{i}] {name:28s} len={data.size:>8} dtype={data.dtype} {rng} {desc}")
    Y = getattr(top, "Y", None)
    if Y is not None:
        try:
            yn = [c[0] for c in channels_y(Y)]
            print("Y entries:", yn)
        except Exception as e:  # noqa: BLE001
            print("Y: could not parse:", repr(e), "| type:", type(Y).__name__)


def channels_y(Y):
    out = []
    for ch in as_list(Y):
        names = getattr(ch, "Name", None)
        if isinstance(names, str):
            out.append((names,))
        else:
            out.extend((str(n),) for n in as_list(names))
    return out


def part3_scan(mats):
    rows, errors = [], []
    names, lengths = Counter(), Counter()
    for p in mats:
        try:
            ch = channels(load(p))
            cn = tuple(c[0] for c in ch)
            ln = tuple(int(c[1].size) for c in ch)
            names[cn] += 1
            lengths[ln] += 1
            rows.append([p.parent.name, p.name, len(ch), "|".join(cn),
                         "|".join(map(str, ln))])
        except Exception as e:  # noqa: BLE001
            errors.append((p.name, repr(e)))
    with open(OUT / "mat_scan.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["folder", "file", "n_channels", "channel_names", "lengths"])
        w.writerows(rows)
    print(f"\nscanned {len(rows)} files, {len(errors)} errors")
    print("distinct channel-name layouts:", len(names))
    for k, v in names.most_common(5):
        print(f"  {v:5d} files: {k}")
    print("distinct length layouts:", len(lengths))
    for k, v in lengths.most_common(5):
        print(f"  {v:5d} files: {k}")
    for e in errors[:10]:
        print("ERR", e)


if __name__ == "__main__":
    mats = part1_inventory()
    for folder in ("K001", "KA01"):
        first = sorted((EXTRACTED / folder).rglob("*.mat"))[:1]
        for p in first:
            describe(p)
    if "--scan" in sys.argv:
        part3_scan(mats)