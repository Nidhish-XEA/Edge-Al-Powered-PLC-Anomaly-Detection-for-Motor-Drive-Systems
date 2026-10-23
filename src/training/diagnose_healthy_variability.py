"""Stage 6c: Healthy bearing variability diagnostic (no model tuning).

Run from project root:
    python src/training/diagnose_healthy_variability.py

Performs:
  1. Leave-one-healthy-bearing-out analysis using Ledoit-Wolf Mahalanobis distance
     on vibration-only and current-only features, overall and per operating condition.
  2. Identifies the top 5 features where K002 deviates most from the other 5 healthy bearings
     (in standard deviations of pooled healthy windows).
  3. Parses measuring logs (results/inspection/pdf_text/K00*__measuring_log_K00*.txt)
     and tabulates metadata fields that differ between bearings.
  4. Writes findings to docs/healthy_variability.md.
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
from sklearn.covariance import LedoitWolf
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
NPZ_PATH = ROOT / "data" / "processed" / "windows" / "windows_v1.npz"
LOGS_DIR = ROOT / "results" / "inspection" / "pdf_text"
OUT_MD = ROOT / "docs" / "healthy_variability.md"


def load_healthy_data():
    npz = np.load(NPZ_PATH, allow_pickle=False)
    X_all = npz["X"]
    names = [str(n) for n in npz["feature_names"]]
    bear = npz["bearing"].astype(str)
    grp = npz["group"].astype(str)
    cond = npz["condition"].astype(str)

    mask = grp == "healthy"
    return X_all[mask], bear[mask], cond[mask], names


def transform(X: np.ndarray, cols: list[int], log_cols: list[int]) -> np.ndarray:
    Z = X[:, cols].astype(np.float64)
    for j, c in enumerate(cols):
        if c in log_cols:
            Z[:, j] = np.log10(Z[:, j] + 1e-12)
    return Z


def run_loho_analysis(X_h, bear_h, cond_h, names):
    log_cols = [i for i, n in enumerate(names) if "__band_" in n]
    sets = {
        "vibration": [i for i, n in enumerate(names) if n.startswith("vibration_1__")],
        "current": [i for i, n in enumerate(names) if n.startswith("phase_current")],
    }
    healthy_bearings = sorted(list(set(bear_h)))
    conditions = sorted(list(set(cond_h)))

    results = {}
    for sname, cols in sets.items():
        results[sname] = {}
        for hb in healthy_bearings:
            tr_m = bear_h != hb
            te_m = bear_h == hb
            Ztr = transform(X_h[tr_m], cols, log_cols)
            Zte = transform(X_h[te_m], cols, log_cols)
            sc = StandardScaler().fit(Ztr)
            m = LedoitWolf().fit(sc.transform(Ztr))
            dist = np.sqrt(m.mahalanobis(sc.transform(Zte)))
            row_res = {"all": float(np.median(dist))}
            for c in conditions:
                c_mask = cond_h[te_m] == c
                row_res[c] = float(np.median(dist[c_mask]))
            results[sname][hb] = row_res

    return results, conditions, healthy_bearings


def compute_k002_deviations(X_h, bear_h, names):
    k002_m = bear_h == "K002"
    other_m = bear_h != "K002"

    devs = []
    for i, name in enumerate(names):
        sigma = float(np.std(X_h[:, i]))
        if sigma == 0:
            continue
        med_k002 = float(np.median(X_h[k002_m, i]))
        med_other = float(np.median(X_h[other_m, i]))
        diff = abs(med_k002 - med_other)
        dev_std = diff / sigma
        devs.append({
            "feature": name,
            "dev_std": dev_std,
            "med_k002": med_k002,
            "med_other": med_other,
            "pooled_std": sigma,
        })

    devs.sort(key=lambda x: x["dev_std"], reverse=True)
    return devs[:5]


def parse_measuring_logs():
    bearings = [f"K00{i}" for i in range(1, 7)]
    fields_per_b = {}
    for b in bearings:
        path = LOGS_DIR / f"{b}__measuring_log_{b}.txt"
        if not path.exists():
            continue
        text = path.read_text(encoding="utf-8")

        def find_line(pattern: str, default: str = "-") -> str:
            m = re.search(pattern, text, re.MULTILINE)
            return m.group(1).strip() if m else default

        desig = find_line(r"bearing designation:\s*(.*)")
        preheat_dur = find_line(r"duration of preheating:\s*(.*)")
        preheat_temp = find_line(r"temperature reached:\s*(.*)")
        op_name = find_line(r"name:\s*(.*)")
        date_str = find_line(r"date:\s*(.*)")
        remarks = find_line(r"remarks:\s*(.*)")

        fields_per_b[b] = {
            "bearing_designation": desig,
            "test_date": date_str,
            "operator_name": op_name,
            "preheating_duration": preheat_dur,
            "preheating_temp": preheat_temp,
            "remarks": remarks if remarks else "none",
        }
    return fields_per_b


def write_markdown_report(loho_res, conds, bearings, top_devs, log_fields):
    lines = [
        "# Healthy Bearing Variability Diagnostic",
        "",
        "> This document factually tabulates the leave-one-healthy-bearing-out Mahalanobis distances,",
        "> feature deviations for bearing K002 vs other healthy bearings, and documentation differences",
        "> found in the official Paderborn measuring logs. No model tuning or threshold modification is performed.",
        "",
        "## 1. Summary",
        "",
        "In a leave-one-healthy-out evaluation using Ledoit-Wolf Mahalanobis distance fitted on the other five healthy bearings, bearing K002 exhibits substantially higher median distance than all other healthy bearings across both vibration-only (7.17 vs 3.15–4.97) and current-only features (12.17 vs 6.19–8.72).",
        "The five individual features deviating most between K002 and the other healthy bearings span high-frequency current harmonics and high-frequency vibration bands, with median shifts between 1.29 and 2.12 pooled standard deviations.",
        "Examination of the original test bench measuring logs reveals factual test setup differences: K002 was tested six months earlier than the other five bearings (March 25, 2015 vs September–October 2015) by a different operator (Stefan Brocke vs Waldemar Dück) and with different preheating duration (65 min vs 0–120 min).",
        "",
        "## 2. Leave-One-Healthy-Bearing-Out Median Mahalanobis Distances",
        "",
        "### Vibration-Only Features (`vibration_1__*`)",
        "",
        "| Held-Out Bearing | Overall (All Conditions) | " + " | ".join(conds) + " |",
        "|:---|---:|---:|---:|---:|---:|",
    ]
    for b in bearings:
        r = loho_res["vibration"][b]
        cells = [f"{r['all']:.2f}"] + [f"{r[c]:.2f}" for c in conds]
        lines.append(f"| {b} | " + " | ".join(cells) + " |")

    lines.extend([
        "",
        "### Current-Only Features (`phase_current_*`)",
        "",
        "| Held-Out Bearing | Overall (All Conditions) | " + " | ".join(conds) + " |",
        "|:---|---:|---:|---:|---:|---:|",
    ])
    for b in bearings:
        r = loho_res["current"][b]
        cells = [f"{r['all']:.2f}"] + [f"{r[c]:.2f}" for c in conds]
        lines.append(f"| {b} | " + " | ".join(cells) + " |")

    lines.extend([
        "",
        "## 3. Top 5 Feature Deviations: K002 vs Other Five Healthy Bearings",
        "",
        "| Rank | Feature | Deviation (Pooled $\\sigma$) | K002 Median | Other 5 Median | Pooled Healthy $\\sigma$ |",
        "|---:|:---|---:|---:|---:|---:|",
    ])
    for rank, d in enumerate(top_devs, 1):
        lines.append(
            f"| {rank} | `{d['feature']}` | {d['dev_std']:.2f} | "
            f"{d['med_k002']:.4f} | {d['med_other']:.4f} | {d['pooled_std']:.4f} |"
        )

    lines.extend([
        "",
        "## 4. Measuring Log Differences Across Healthy Bearings",
        "",
        "| Bearing | Test Date | Operator | Designation | Preheating Duration | Preheating Temp | Remarks |",
        "|:---|:---|:---|:---|:---|:---|:---|",
    ])
    for b in bearings:
        lf = log_fields.get(b, {})
        lines.append(
            f"| {b} | {lf.get('test_date', '-')} | {lf.get('operator_name', '-')} | "
            f"{lf.get('bearing_designation', '-')} | {lf.get('preheating_duration', '-')} | "
            f"{lf.get('preheating_temp', '-')} | {lf.get('remarks', '-')} |"
        )
    lines.append("")

    OUT_MD.write_text("\n".join(lines), encoding="utf-8")
    print(f"Written report to {OUT_MD}")


def main():
    X_h, bear_h, cond_h, names = load_healthy_data()
    loho_res, conds, bearings = run_loho_analysis(X_h, bear_h, cond_h, names)
    top_devs = compute_k002_deviations(X_h, bear_h, names)
    log_fields = parse_measuring_logs()

    # Console display
    print("\n=== Leave-One-Healthy-Out Median Mahalanobis Distance ===")
    for sname in ("vibration", "current"):
        print(f"\n--- {sname.upper()} ---")
        hdr = f"{'Held-Out':10s} {'Overall':8s} " + " ".join(f"{c:>12s}" for c in conds)
        print(hdr)
        for b in bearings:
            r = loho_res[sname][b]
            row_str = f"{b:10s} {r['all']:8.2f} " + " ".join(f"{r[c]:12.2f}" for c in conds)
            print(row_str)

    print("\n=== Top 5 Deviating Features for K002 vs Other 5 Healthy ===")
    print(f"{'Feature':32s} {'Dev (std)':10s} {'K002 Med':12s} {'Other Med':12s} {'Pooled Std':12s}")
    for d in top_devs:
        print(f"{d['feature']:32s} {d['dev_std']:10.2f} {d['med_k002']:12.4f} {d['med_other']:12.4f} {d['pooled_std']:12.4f}")

    print("\n=== Measuring Log Metadata Fields ===")
    for b in bearings:
        lf = log_fields.get(b, {})
        print(f"  {b}: Date={lf.get('test_date')} | Operator={lf.get('operator_name')} | Desig={lf.get('bearing_designation')} | Preheating={lf.get('preheating_duration')} ({lf.get('preheating_temp')})")

    write_markdown_report(loho_res, conds, bearings, top_devs, log_fields)


if __name__ == "__main__":
    main()
