"""Stage 1b: dump the real structure of one file's Y/X/Info/Description,
then (with --scan) summarise every file.
Run:  python src/inspect_y.py [--scan]
"""
import csv
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import scipy.io as sio

ROOT = Path(r"D:\New folder\NEW PRJ_109\Motor-Anomaly-Detection")
EXTRACTED = ROOT / "data" / "extracted" / "paderborn"
OUT = ROOT / "results" / "inspection"
OUT.mkdir(parents=True, exist_ok=True)


def load(path):
    d = sio.loadmat(path, struct_as_record=False, squeeze_me=True)
    return d[[k for k in d if not k.startswith("__")][0]]


def as_list(v):
    if isinstance(v, np.ndarray) and v.dtype == object:
        return list(v.ravel())
    if isinstance(v, np.ndarray) and v.ndim == 0:
        return [v.item()]
    if isinstance(v, np.ndarray):
        return list(v) if v.dtype.names else [v]
    return [v]


def summ(v):
    if isinstance(v, str):
        return repr(v)
    if isinstance(v, np.ndarray) and v.dtype.kind in "fiu":
        if v.size <= 6:
            return f"array {v.tolist()}"
        return f"array n={v.size} min={v.min():.5g} max={v.max():.5g}"
    if hasattr(v, "_fieldnames"):
        return f"struct fields={v._fieldnames}"
    if isinstance(v, (int, float, np.number)):
        return repr(v)
    return f"{type(v).__name__} {getattr(v, 'shape', '')}"


def dump(label, obj):
    for i, o in enumerate(as_list(obj)):
        print(f"  {label}[{i}]")
        for f in getattr(o, "_fieldnames", []):
            print(f"      .{f}: {summ(getattr(o, f))}")


def big_array(y):
    best = None
    for f in getattr(y, "_fieldnames", []):
        v = getattr(y, f)
        if isinstance(v, np.ndarray) and v.dtype.kind in "fiu":
            if best is None or v.size > best.size:
                best = v
    return best


def name_of(y):
    for f in ("Name", "name"):
        if isinstance(getattr(y, f, None), str):
            return getattr(y, f)
    return "?"


def describe(path):
    top = load(path)
    print(f"\n=== {path.name}")
    dump("X", top.X)
    dump("Y", top.Y)
    for f in ("Info", "Description"):
        o = getattr(top, f)
        print(f"  {f}")
        for k in getattr(o, "_fieldnames", []):
            print(f"      .{k}: {summ(getattr(o, k))}")


def scan(mats):
    rows, errs = [], []
    layouts = Counter()
    per_ch = defaultdict(set)
    for p in mats:
        try:
            ys = as_list(load(p).Y)
            sig = tuple((name_of(y), int(big_array(y).size)) for y in ys)
            layouts[tuple(n for n, _ in sig)] += 1
            for n, s in sig:
                per_ch[n].add(s)
            rows.append([p.parent.name, p.name] + [f"{n}:{s}" for n, s in sig])
        except Exception as e:  # noqa: BLE001
            errs.append((p.name, repr(e)))
    with open(OUT / "mat_scan_y.csv", "w", newline="") as f:
        csv.writer(f).writerows(rows)
    print(f"\nscanned {len(rows)} ok, {len(errs)} errors")
    print("distinct channel-name layouts:", len(layouts))
    for k, v in layouts.most_common(5):
        print(f"  {v:5d} files: {k}")
    print("length range per channel (min..max, n distinct):")
    for n, s in per_ch.items():
        print(f"  {n:24s} {min(s)}..{max(s)}  ({len(s)} distinct)")
    for e in errs[:10]:
        print("ERR", e)


if __name__ == "__main__":
    mats = list(EXTRACTED.rglob("*.mat"))
    for folder in ("K001", "KA01"):
        describe(sorted((EXTRACTED / folder).rglob("*.mat"))[0])
    if "--scan" in sys.argv:
        scan(mats)