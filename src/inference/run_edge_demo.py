"""Task B – Run Edge Anomaly Detection Demo.

Replays recording(s) through EdgeEngine, sends inference tags to the local PLC
simulator via Modbus TCP, and appends live window results to results/demo/live.csv.

Supported modes:
  - Specific file: --file <path_or_filename>
  - Specific bearing: --bearing <bearing_id>
  - Playlist cycle: --playlist (K005 -> KA04 -> KB23 -> K006 -> KA16)
  - Options: --speed <float>, --loop, --plc-host, --plc-port, --no-plc
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime
import logging
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd

from src.data.loader import load_recording
from src.inference.edge_engine import EdgeEngine
from src.plc.plc_simulator import PlcClient
from src.stream.replay import replay_signal

ROOT = Path(__file__).resolve().parents[2]
INDEX_PATH = ROOT / "data" / "processed" / "metadata" / "file_index.csv"
MODEL_PATH = ROOT / "results" / "models" / "anomaly_vib_v1.npz"
LIVE_CSV = ROOT / "results" / "demo" / "live.csv"

PLAYLIST_BEARINGS = ["K005", "KA04", "KB23", "K006", "KA16"]
TEST16_BEARINGS   = ["K005", "KA04", "KB23", "KB24", "KA16", "KI04", "K006"]
TEST16_NOTE       = "test bearing, never used in training"

STATE_NAMES = {0: "NORMAL", 1: "WARNING", 2: "ALARM"}


def _init_live_csv(csv_path: Path) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    if not csv_path.exists():
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow([
                "timestamp",
                "bearing",
                "recording",
                "window_index",
                "anomaly_score",
                "threshold",
                "health_pct",
                "alarm_state",
                "latency_us",
                "note",
            ])


def _append_live_csv(
    csv_path: Path,
    bearing: str,
    recording: str,
    window_idx: int,
    anomaly_score: float,
    threshold: float,
    health_pct: float,
    alarm_state: int,
    latency_us: float,
    note: str = "",
) -> None:
    ts = datetime.now().isoformat(timespec="milliseconds")
    with csv_path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            ts,
            bearing,
            recording,
            window_idx,
            f"{anomaly_score:.4f}",
            f"{threshold:.4f}",
            f"{health_pct:.2f}",
            alarm_state,
            f"{latency_us:.1f}",
            note,
        ])


def get_playlist_files(index_df: pd.DataFrame) -> list[tuple[str, Path]]:
    """Select one representative file for each bearing in the playlist."""
    playlist = []
    for b in PLAYLIST_BEARINGS:
        subset = index_df[index_df["bearing"] == b]
        if not subset.empty:
            row = subset.iloc[0]
            rel_path = Path(row["path"])
            full_path = ROOT / rel_path
            playlist.append((b, full_path))
        else:
            print(f"Warning: bearing {b} not found in file index.")
    return playlist


def get_test16_files(index_df: pd.DataFrame) -> list[tuple[str, Path]]:
    """Select one representative file per bearing for the test16 playlist."""
    playlist = []
    for b in TEST16_BEARINGS:
        subset = index_df[index_df["bearing"] == b]
        if not subset.empty:
            row = subset.iloc[0]
            full_path = ROOT / Path(row["path"])
            playlist.append((b, full_path))
        else:
            print(f"Warning: bearing {b} not found in file index (skipping from test16).")
    return playlist


def run_recording(
    engine: EdgeEngine,
    rec_path: Path,
    plc: PlcClient | None,
    speed: float,
    live_csv_path: Path,
    chunk_size: int = 1600,
    note: str = "",
) -> None:
    """Process a single recording file through the engine."""
    _init_live_csv(live_csv_path)
    rec = load_recording(rec_path)
    bearing = rec.bearing
    rec_name = rec_path.name
    print(f"\n=======================================================")
    print(f"STREAMING: {rec_name} (Bearing: {bearing}, Condition: {rec.condition})")
    print(f"Speed: {speed:.1f}x | Chunk: {chunk_size} samples (25ms)")
    print(f"=======================================================")

    engine.reset()

    for chunk_idx, chunk, sim_t in replay_signal(rec.vibration, chunk_size=chunk_size, speed=speed):
        windows = engine.process_chunk(chunk)
        for w in windows:
            w_idx = w["window_index"]
            score = w["anomaly_score"]
            thresh = w["threshold"]
            hpct = w["health_pct"]
            state = w["alarm_state"]
            lat = w["latency_us"]

            # 1. Send to PLC if connected
            if plc is not None:
                plc.write_inference(
                    window_index=w_idx,
                    anomaly_score=score,
                    health_pct=hpct,
                    alarm_state=state,
                    latency_us=lat,
                )

            # 2. Append to live CSV
            _append_live_csv(
                live_csv_path,
                bearing=bearing,
                recording=rec_name,
                window_idx=w_idx,
                anomaly_score=score,
                threshold=thresh,
                health_pct=hpct,
                alarm_state=state,
                latency_us=lat,
                note=note,
            )

            state_str = STATE_NAMES.get(state, str(state))
            # Terminal output
            print(
                f"[{rec_name}] Win {w_idx:04d} (sim: {w_idx*0.25:.2f}s) | "
                f"Score: {score:6.2f} (Thresh: {thresh:5.2f}) | "
                f"Health: {hpct:5.1f}% | State: {state_str:7s} | Latency: {lat:5.1f}us"
            )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Edge Anomaly Detection Live Demo Runner.")
    parser.add_argument("--bearing", help="Bearing code to stream (e.g. K005, KA04)")
    parser.add_argument("--file", "--recording", dest="file", help="Path or filename to MAT recording")
    parser.add_argument("--playlist", action="store_true", help="Run preset playlist of healthy & damaged bearings")
    parser.add_argument("--test16", action="store_true", help="Run test16 playlist (test bearings only, never used in training): K005,KA04,KB23,KB24,KA16,KI04,K006")
    parser.add_argument("--speed", type=float, default=1.0, help="Replay speed multiplier (default: 1.0, 0 = unthrottled)")
    parser.add_argument("--loop", action="store_true", help="Loop playlist or file continuously")
    parser.add_argument("--plc-host", default="127.0.0.1", help="Modbus PLC host")
    parser.add_argument("--plc-port", type=int, default=5020, help="Modbus PLC port")
    parser.add_argument("--no-plc", action="store_true", help="Disable PLC connection")
    parser.add_argument("--model", type=Path, default=MODEL_PATH, help="Path to exported model .npz")
    parser.add_argument("--chunk-size", type=int, default=1600, help="Chunk size in samples")
    args = parser.parse_args(argv)

    if not INDEX_PATH.exists():
        print(f"Error: file index not found at {INDEX_PATH}")
        sys.exit(1)

    index_df = pd.read_csv(INDEX_PATH)

    # Determine files to run
    file_list: list[tuple[str, Path]] = []
    use_test16 = False
    if args.test16:
        file_list = get_test16_files(index_df)
        use_test16 = True
    elif args.playlist:
        file_list = get_playlist_files(index_df)
    elif args.file:
        fpath = Path(args.file)
        if not fpath.exists():
            # Check by filename inside index
            matches = index_df[index_df["file"] == fpath.name]
            if not matches.empty:
                fpath = ROOT / matches.iloc[0]["path"]
            else:
                print(f"Error: File {args.file} not found.")
                sys.exit(1)
        # Find bearing
        m = index_df[index_df["file"] == fpath.name]
        b = m.iloc[0]["bearing"] if not m.empty else "UNKNOWN"
        file_list = [(b, fpath)]
    elif args.bearing:
        subset = index_df[index_df["bearing"] == args.bearing]
        if subset.empty:
            print(f"Error: No recordings found for bearing {args.bearing}")
            sys.exit(1)
        for _, row in subset.iterrows():
            file_list.append((args.bearing, ROOT / row["path"]))
    else:
        # Default to playlist if no args given
        print("No specific target specified; defaulting to --playlist.")
        file_list = get_playlist_files(index_df)

    if not file_list:
        print("No files to process.")
        sys.exit(1)

    print(f"Loading EdgeEngine model: {args.model}")
    engine = EdgeEngine(args.model)

    plc: PlcClient | None = None
    if not args.no_plc:
        plc = PlcClient(host=args.plc_host, port=args.plc_port)
        if plc.connect():
            print(f"Connected to PLC Simulator on {args.plc_host}:{args.plc_port}")
        else:
            print(f"Warning: Could not connect to PLC Simulator at {args.plc_host}:{args.plc_port}. Continuing without PLC.")
            plc = None

    _init_live_csv(LIVE_CSV)
    print(f"Streaming results will be appended to: {LIVE_CSV}")

    iteration = 0
    while True:
        iteration += 1
        print(f"\n--- Sequence Iteration {iteration} ---")
        for bearing, fpath in file_list:
            note = TEST16_NOTE if use_test16 else ""
            run_recording(
                engine=engine,
                rec_path=fpath,
                plc=plc,
                speed=args.speed,
                live_csv_path=LIVE_CSV,
                chunk_size=args.chunk_size,
                note=note,
            )
        if not args.loop:
            break

    if plc is not None:
        plc.close()
    print("\nDemo runner completed.")


if __name__ == "__main__":
    main()
