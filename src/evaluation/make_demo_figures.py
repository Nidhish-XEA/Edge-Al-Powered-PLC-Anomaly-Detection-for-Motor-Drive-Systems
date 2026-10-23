"""Task C – Generate Static Demo Figures.

Generates high-resolution publication-quality PNG figures in `results/figures/`:
  1. `anomaly_timelines_demo.png`: Score timelines for 1 healthy (K005) and 2 real-damage
     (KA04, KB23) bearings, showing the decision threshold line and debounced alarm states.
  2. `p2_bearing_anomaly_detection_rates.png`: Bar chart of anomaly detection rates
     across all 16 P2 test bearings from `engine_p2_eval.csv`.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.data.loader import load_recording
from src.inference.edge_engine import EdgeEngine
from src.stream.replay import replay_signal

MODEL_PATH = ROOT / "results" / "models" / "anomaly_vib_v1.npz"
EVAL_CSV = ROOT / "results" / "metrics" / "engine_p2_eval.csv"
FIG_DIR = ROOT / "results" / "figures"


def generate_timelines_figure(fig_path: Path) -> None:
    """Generate 3-panel anomaly score timeline comparing healthy and damaged bearings."""
    print(f"Generating anomaly timelines figure...")
    engine = EdgeEngine(MODEL_PATH)

    # 1 Healthy (K005), 2 Real-Damage (KA04, KB23)
    targets = [
        ("K005", "Healthy Baseline", ROOT / "data/extracted/paderborn/K005/K005/N09_M07_F10_K005_1.mat", "#2ecc71"),
        ("KA04", "Real Damage (KA04)", ROOT / "data/extracted/paderborn/KA04/KA04/N09_M07_F10_KA04_1.mat", "#e74c3c"),
        ("KB23", "Real Damage (KB23)", ROOT / "data/extracted/paderborn/KB23/KB23/N09_M07_F10_KB23_1.mat", "#e67e22"),
    ]

    fig, axes = plt.subplots(3, 1, figsize=(11, 8), sharex=True, sharey=True)
    threshold = engine.threshold

    for ax, (bearing, label, file_path, color) in zip(axes, targets):
        if not file_path.exists():
            print(f"Warning: File {file_path} not found.")
            continue

        rec = load_recording(file_path)
        engine.reset()

        times_s = []
        scores = []
        states = []

        for _, chunk, _ in replay_signal(rec.vibration, chunk_size=1600, speed=0.0):
            windows = engine.process_chunk(chunk)
            for w in windows:
                times_s.append(w["window_index"] * 0.25)
                scores.append(w["anomaly_score"])
                states.append(w["alarm_state"])

        ax.plot(times_s, scores, marker="o", markersize=4, color=color, linewidth=1.5, label=f"Score: {label}")
        ax.axhline(threshold, color="#34495e", linestyle="--", linewidth=1.5, label=f"Threshold (Q95 = {threshold:.2f})")

        # Color alarm points
        alarm_x = [t for t, s in zip(times_s, states) if s == 2]
        alarm_y = [sc for sc, s in zip(scores, states) if s == 2]
        if alarm_x:
            ax.scatter(alarm_x, alarm_y, color="#c0392b", s=60, zorder=5, label="ALARM State (Latched)")

        ax.set_ylabel("Mahalanobis Distance", fontsize=10)
        ax.set_title(f"Bearing: {bearing} ({label}) – File: {file_path.name}", fontsize=11, fontweight="bold", loc="left")
        ax.grid(True, linestyle=":", alpha=0.6)
        ax.legend(loc="upper right", fontsize=8.5)

    axes[-1].set_xlabel("Stream Time (seconds)", fontsize=11)
    fig.suptitle(
        "Edge AI Bearing Anomaly Detection – Streaming Timelines\n"
        "[Notice: Anomaly detection only. Fault type not classified. Windows desktop emulation, not edge hardware]",
        fontsize=12,
        fontweight="bold",
        y=0.98,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(fig_path, dpi=200)
    plt.close()
    print(f"Saved: {fig_path}")


def generate_p2_barchart(fig_path: Path) -> None:
    """Generate per-bearing detection rate bar chart from engine_p2_eval.csv."""
    print("Generating P2 evaluation bar chart...")
    if not EVAL_CSV.exists():
        print(f"Error: {EVAL_CSV} does not exist. Run evaluate_engine_p2.py first.")
        return

    df = pd.read_csv(EVAL_CSV)
    fig, ax = plt.subplots(figsize=(12, 6))

    colors = ["#2ecc71" if g == "healthy" else "#e74c3c" for g in df["group"]]

    x = np.arange(len(df))
    bars = ax.bar(x, df["flagged_fraction_full"] * 100, color=colors, width=0.6, edgecolor="#2c3e50", alpha=0.85)

    # Add text labels on bars
    for bar in bars:
        h = bar.get_height()
        if h > 0:
            ax.text(bar.get_x() + bar.get_width() / 2.0, h + 1.2, f"{h:.1f}%", ha="center", va="bottom", fontsize=8)

    ax.set_xticks(x)
    ax.set_xticklabels(df["bearing"], rotation=45, ha="right", fontsize=9.5, fontweight="bold")
    ax.set_ylabel("Windows Flagged Above Threshold (%)", fontsize=11)
    ax.set_title(
        "P2 Test Split: Edge Engine Anomaly Detection Rate per Bearing\n"
        "(Healthy = Green, Real Damage = Red; Dashed Line = 5% Target False-Alarm Rate)",
        fontsize=12,
        fontweight="bold",
    )
    ax.axhline(
        5.0,
        color="#7f8c8d",
        linestyle="--",
        linewidth=1.2,
        label="Target False-Alarm Rate (5%) Used to Set Threshold (Not a Measured Result)",
    )
    ax.set_ylim(0, 110)
    ax.grid(axis="y", linestyle=":", alpha=0.7)
    ax.legend(loc="upper left", fontsize=9)

    plt.figtext(
        0.5,
        0.01,
        "Windows desktop emulation, not edge hardware. Anomaly detection only, fault type not classified.",
        ha="center",
        fontsize=9,
        style="italic",
        color="#555555",
    )

    plt.tight_layout(rect=[0, 0.03, 1, 1])
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(fig_path, dpi=200)
    plt.close()
    print(f"Saved: {fig_path}")


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    generate_timelines_figure(FIG_DIR / "anomaly_timelines_demo.png")
    generate_p2_barchart(FIG_DIR / "p2_bearing_anomaly_detection_rates.png")
    print("Static demo figures generated successfully.")


if __name__ == "__main__":
    main()
