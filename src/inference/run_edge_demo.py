"""Task B – Run Edge Anomaly Detection Demo.

Replays recording(s) through EdgeEngine, sends inference tags to the local PLC
simulator via Modbus TCP, and appends live window results to results/demo/live.csv.

Supported modes:
  - Specific file: --file <path_or_filename>
  - Specific bearing: --bearing <bearing_id>
  - Playlist: --playlist [test|val|train|all|test16|playlist] (default: test)
  - Options: --speed <float>, --loop, --plc-host, --plc-port, --no-plc

Context signals:
  Phase current (channels current_1, current_2) and bearing temperature are
  read from the same .mat file and streamed in lock-step with vibration.
  They are appended to live.csv as additional columns and sent to HR6/HR7,
  but do NOT influence the anomaly score, health_pct, alarm_state or threshold.

live.csv columns:
  timestamp, bearing, recording, window_index, anomaly_score, threshold,
  health_pct, alarm_state, latency_us, note,
  rms_i1, rms_i2, p2p_i1, p2p_i2, temp,
  group, p2_role, role_note
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime
import json
import logging

import math
import os
from pathlib import Path
import shutil
import sys
import time
from typing import Any

import psutil

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd

from src.data.loader import load_recording
from src.inference.bearing_roles import (
    BEARING_ROLES,
    PLAYLIST_ALL,
    PLAYLIST_LEGACY_FIVE,
    PLAYLIST_LEGACY_TEST16,
    PLAYLIST_TEST,
    PLAYLIST_TRAIN,
    PLAYLIST_VAL,
    ROLE_CODES,
    get_bearing_info,
)
from src.inference.context_signals import temp_for_window, window_current_stats
from src.inference.edge_engine import EdgeEngine
from src.plc.plc_simulator import PlcClient
from src.stream.replay import replay_signal

INDEX_PATH = ROOT / "data" / "processed" / "metadata" / "file_index.csv"
MODEL_PATH = ROOT / "results" / "models" / "anomaly_vib_v1.npz"
MANIFEST_PATH = ROOT / "docker" / "data" / "manifest.json"
LIVE_CSV = ROOT / "results" / "demo" / "live.csv"
SUMMARY_CSV = ROOT / "results" / "demo" / "playlist_summary.csv"
ALLREC_SUMMARY_JSON = ROOT / "results" / "demo" / "allrec_run_summary.json"
RUN_INFO_JSON = ROOT / "results" / "demo" / "run_info.json"


def check_running_guard(run_info_path: Path, force: bool = False) -> None:
    """Guard against multiple concurrent runner instances."""
    if force or not run_info_path.exists():
        return
    try:
        with run_info_path.open("r", encoding="utf-8") as f:
            info = json.load(f)
        status = info.get("status", "running")
        pid = info.get("pid")
        if status == "running" and pid is not None:
            if psutil.pid_exists(int(pid)):
                print(
                    f"[ERROR] Another runner is already running (PID {pid}, mode '{info.get('mode')}', "
                    f"started at {info.get('started_at')}).\n"
                    f"Use --force to override or stop the existing runner.",
                    file=sys.stderr,
                )
                sys.exit(1)
    except Exception as exc:
        print(f"[WARN] Failed checking run guard: {exc}", file=sys.stderr)


def write_run_info(out_path: Path, playlist: str, mode: str = "native", cpus: Any = None, memory_limit: Any = None) -> None:
    """Write run_info.json at runner startup."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    info = {
        "mode": mode,
        "status": "running",
        "cpus": cpus,
        "memory_limit": memory_limit,
        "playlist": playlist,
        "started_at": datetime.now().astimezone().isoformat(timespec="milliseconds"),
        "pid": os.getpid(),
    }
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(info, f, indent=2)
    print(f"[INFO] Wrote run info to {out_path}")


def mark_run_stopped(out_path: Path) -> None:
    """Set status='stopped' in run_info.json on normal exit."""
    if not out_path.exists():
        return
    try:
        with out_path.open("r", encoding="utf-8") as f:
            info = json.load(f)
        info["status"] = "stopped"
        with out_path.open("w", encoding="utf-8") as f:
            json.dump(info, f, indent=2)
    except Exception:
        pass


STATE_NAMES = {0: "NORMAL", 1: "WARNING", 2: "ALARM"}
_WINDOW_SAMPLES = 16_000

ROLE_ORDER = {"test": 0, "val": 1, "train": 2}
GROUP_ORDER = {"healthy": 0, "artificial": 1, "real": 2}
COND_ORDER = {"N09_M07_F10": 0, "N15_M07_F10": 1, "N15_M01_F10": 2, "N15_M07_F04": 3}

# Full column list for live.csv (keep earlier 18 columns unchanged, append condition as column 19)
_CSV_COLUMNS = [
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
    "rms_i1",
    "rms_i2",
    "p2p_i1",
    "p2p_i2",
    "temp",
    "group",
    "p2_role",
    "role_note",
    "condition",
]


def _rotate_old_csv(csv_path: Path) -> None:
    """If csv_path exists with an older header, rotate it to live_old_<timestamp>.csv."""
    if not csv_path.exists():
        return
    try:
        with csv_path.open("r", encoding="utf-8") as f:
            reader = csv.reader(f)
            header = next(reader, None)
        if header is not None and header != _CSV_COLUMNS:
            ts = datetime.now().strftime("%Y%m%d_%H%M%S")
            dest = csv_path.parent / f"live_old_{ts}.csv"
            shutil.move(str(csv_path), str(dest))
            print(f"[INFO] Rotated older live.csv to {dest.name}")
    except Exception as exc:
        print(f"[WARN] Failed checking live.csv header: {exc}")


def _init_live_csv(csv_path: Path) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    _rotate_old_csv(csv_path)
    if not csv_path.exists():
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(_CSV_COLUMNS)


def _fmt(v: float) -> str:
    return "" if math.isnan(v) else f"{v:.4f}"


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
    rms_i1: float = float("nan"),
    rms_i2: float = float("nan"),
    p2p_i1: float = float("nan"),
    p2p_i2: float = float("nan"),
    temp: float = float("nan"),
    group: str = "",
    p2_role: str = "",
    role_note: str = "",
    condition: str = "",
) -> None:
    ts = datetime.now().astimezone().isoformat(timespec="milliseconds")
    with csv_path.open("a", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow([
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
            _fmt(rms_i1),
            _fmt(rms_i2),
            _fmt(p2p_i1),
            _fmt(p2p_i2),
            _fmt(temp),
            group,
            p2_role,
            role_note,
            condition,
        ])


def get_files_for_bearings(
    bearings: list[str],
    index_df: pd.DataFrame,
    preferred_condition: str = "N09_M07_F10",
) -> list[tuple[str, Path]]:
    """Select one representative recording per bearing in requested playlist order."""
    playlist: list[tuple[str, Path]] = []
    for b in bearings:
        subset = index_df[index_df["bearing"] == b]
        if subset.empty:
            print(f"[WARN] Bearing {b} not found in file index.")
            continue
        cond_match = subset[subset["condition"] == preferred_condition]
        chosen = cond_match if not cond_match.empty else subset
        row = chosen.iloc[0]
        full_path = ROOT / Path(row["path"])
        playlist.append((b, full_path))
    return playlist


def resolve_playlist(playlist_name: str, index_df: pd.DataFrame) -> list[tuple[str, Path, str]]:
    """Map playlist name to bearing list and find files in index."""
    name = (playlist_name or "test").strip().lower()
    if name == "test":
        bearings = PLAYLIST_TEST
    elif name == "val":
        bearings = PLAYLIST_VAL
    elif name == "train":
        bearings = PLAYLIST_TRAIN
    elif name == "all":
        bearings = PLAYLIST_ALL
    elif name == "test16":
        bearings = PLAYLIST_LEGACY_TEST16
    elif name == "playlist":
        bearings = PLAYLIST_LEGACY_FIVE
    else:
        # Custom comma-separated list
        bearings = [b.strip() for b in playlist_name.split(",") if b.strip()]

    raw_files = get_files_for_bearings(bearings, index_df)
    # Return (bearing, path, condition)
    out = []
    for b, fpath in raw_files:
        matches = index_df[index_df["file"] == fpath.name]
        cond = matches.iloc[0]["condition"] if not matches.empty else "UNKNOWN"
        out.append((b, fpath, cond))
    return out


def resolve_allrec_playlist(
    index_df: pd.DataFrame,
    conditions: list[str] | None = None,
    role: str = "all",
) -> tuple[list[tuple[str, Path, str]], dict[str, int], int]:
    """Build allrec playlist sorted by role -> group -> bearing -> condition -> repeat.

    Returns (file_list_with_cond, per_condition_counts, total_found).
    Each element in file_list_with_cond is (bearing, full_path, condition).
    """
    total_found = len(index_df)
    items = []
    for _, r in index_df.iterrows():
        b = r["bearing"]
        info = get_bearing_info(b)
        items.append({
            "bearing": b,
            "group": info["group"],
            "p2_role": info["p2_role"],
            "condition": r["condition"],
            "repeat": int(r.get("repeat", 1)),
            "path": ROOT / Path(r["path"]),
            "file": r["file"],
        })

    role_norm = (role or "all").strip().lower()
    if role_norm != "all":
        items = [it for it in items if it["p2_role"].lower() == role_norm]

    if conditions:
        cond_set = {c.strip() for c in conditions if c.strip()}
        items = [it for it in items if it["condition"] in cond_set]

    items.sort(key=lambda it: (
        ROLE_ORDER.get(it["p2_role"], 99),
        GROUP_ORDER.get(it["group"], 99),
        it["bearing"],
        COND_ORDER.get(it["condition"], 99),
        it["repeat"],
    ))

    per_condition: dict[str, int] = {}
    for it in items:
        c = it["condition"]
        per_condition[c] = per_condition.get(c, 0) + 1

    file_list = [(it["bearing"], it["path"], it["condition"]) for it in items]
    return file_list, per_condition, total_found


def run_recording(
    engine: EdgeEngine,
    rec_path: Path,
    plc: PlcClient | None,
    speed: float,
    live_csv_path: Path,
    chunk_size: int = 1600,
    note: str = "",
) -> dict[str, Any]:
    """Process a single recording file through the engine.

    Uses per-recording 0-based window numbering for both current slices
    [w*16000 : (w+1)*16000] and temp_for_window.
    Returns per-recording evaluation metrics.
    """
    _init_live_csv(live_csv_path)
    rec = load_recording(rec_path)
    bearing = rec.bearing
    rec_name = rec_path.name
    cond_str = rec.condition
    role_info = get_bearing_info(bearing)
    group = str(role_info["group"])
    p2_role = str(role_info["p2_role"])
    role_note = str(role_info["role_note"])
    role_code = int(role_info["role_code"])

    print(f"\n=======================================================")
    print(f"STREAMING: {rec_name} (Bearing: {bearing}, Condition: {cond_str}, Group: {group}, Role: {p2_role})")
    print(f"Role note: {role_note}")
    print(f"Speed: {speed:.1f}x | Chunk: {chunk_size} samples (25ms)")
    print(f"=======================================================")

    engine.reset()
    rec_win_idx = 0  # per-recording 0-based completed window counter

    scores: list[float] = []
    alarm_states: list[int] = []
    threshold = 18.95

    for chunk_idx, chunk, sim_t in replay_signal(rec.vibration, chunk_size=chunk_size, speed=speed):
        windows = engine.process_chunk(chunk)
        for w in windows:
            w_idx = w["window_index"]
            score = w["anomaly_score"]
            thresh = w["threshold"]
            threshold = thresh
            hpct = w["health_pct"]
            state = w["alarm_state"]
            lat = w["latency_us"]

            scores.append(score)
            alarm_states.append(state)

            # Compute context signals using 0-based rec_win_idx
            W = _WINDOW_SAMPLES
            start_samp = rec_win_idx * W
            end_samp = (rec_win_idx + 1) * W

            if end_samp <= len(rec.current_1) and end_samp <= len(rec.current_2):
                cur1_win = rec.current_1[start_samp:end_samp]
                cur2_win = rec.current_2[start_samp:end_samp]
                ctx = window_current_stats(cur1_win, cur2_win)
            else:
                print(f"[WARN] Window {rec_win_idx} [{start_samp}:{end_samp}] exceeds array length ({len(rec.current_1)}); setting NaN")
                ctx = {"rms_i1": float("nan"), "rms_i2": float("nan"), "p2p_i1": float("nan"), "p2p_i2": float("nan")}

            t_val = temp_for_window(rec.temp, rec_win_idx)

            # 1. Send to PLC if connected (HR1..HR8)
            if plc is not None:
                plc.write_inference(
                    window_index=w_idx,
                    anomaly_score=score,
                    health_pct=hpct,
                    alarm_state=state,
                    latency_us=lat,
                    rms_i1=ctx["rms_i1"],
                    temp=t_val,
                    role_code=role_code,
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
                rms_i1=ctx["rms_i1"],
                rms_i2=ctx["rms_i2"],
                p2p_i1=ctx["p2p_i1"],
                p2p_i2=ctx["p2p_i2"],
                temp=t_val,
                group=group,
                p2_role=p2_role,
                role_note=role_note,
                condition=cond_str,
            )

            state_str = STATE_NAMES.get(state, str(state))
            print(
                f"[{rec_name}] Win {w_idx:04d} (0-idx:{rec_win_idx:02d}) | "
                f"Score: {score:6.2f} (T:{thresh:.2f}) | "
                f"Health: {hpct:5.1f}% | State: {state_str:7s} | Lat: {lat:5.1f}us | "
                f"RMS_i1: {_fmt(ctx['rms_i1'])} | Temp: {_fmt(t_val)}"
            )

            rec_win_idx += 1

    flagged = sum(1 for s in scores if s > threshold)
    flagged_fraction = flagged / len(scores) if scores else 0.0
    mean_score = sum(scores) / len(scores) if scores else 0.0
    max_state = max(alarm_states) if alarm_states else 0

    return {
        "bearing": bearing,
        "group": group,
        "p2_role": p2_role,
        "condition": cond_str,
        "windows": len(scores),
        "flagged_fraction": round(flagged_fraction, 4),
        "max_alarm_state": max_state,
        "mean_score": round(mean_score, 4),
    }


def write_playlist_summary(summaries: list[dict[str, Any]], out_path: Path) -> None:
    """Save summary table of a full playlist pass to results/demo/playlist_summary.csv."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["bearing", "group", "p2_role", "condition", "windows", "flagged_fraction", "max_alarm_state", "mean_score"]
    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(summaries)
    print(f"\n[INFO] Wrote playlist summary ({len(summaries)} recordings) to {out_path}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Edge Anomaly Detection Live Demo Runner.")
    parser.add_argument("--bearing", help="Bearing code to stream (e.g. K005, KA04)")
    parser.add_argument("--file", "--recording", dest="file", help="Path or filename to MAT recording")
    parser.add_argument(
        "--playlist",
        nargs="?",
        const="test",
        default="test",
        help="Playlist to run: test (default, 16 P2 test bearings), val, train, all (all 32), allrec (alias --all-recordings), test16, playlist",
    )
    parser.add_argument(
        "--all-recordings",
        action="store_true",
        help="Alias for --playlist allrec",
    )
    parser.add_argument(
        "--conditions",
        default=None,
        help="Comma-separated operating conditions to filter (e.g. N09_M07_F10,N15_M07_F10)",
    )
    parser.add_argument(
        "--role",
        default="all",
        choices=["test", "val", "train", "all"],
        help="Filter by P2 role (default: all)",
    )
    parser.add_argument(
        "--allow-failures",
        action="store_true",
        help="Do not exit with nonzero status if any recordings fail",
    )
    parser.add_argument("--test16", action="store_true", help="Run legacy test16 playlist")
    parser.add_argument("--speed", type=float, default=1.0, help="Replay speed multiplier (default: 1.0, 0 = unthrottled)")
    parser.add_argument("--loop", action="store_true", help="Loop playlist or file continuously")
    parser.add_argument("--plc-host", default="127.0.0.1", help="Modbus PLC host")
    parser.add_argument("--plc-port", type=int, default=5020, help="Modbus PLC port")
    parser.add_argument("--no-plc", action="store_true", help="Disable PLC connection")
    parser.add_argument("--model", type=Path, default=MODEL_PATH, help="Path to exported model .npz")
    parser.add_argument("--chunk-size", type=int, default=1600, help="Chunk size in samples")
    parser.add_argument("--live-csv", type=Path, default=LIVE_CSV, help="Path to live output CSV")
    parser.add_argument("--summary-csv", type=Path, default=SUMMARY_CSV, help="Path to playlist summary CSV")
    parser.add_argument("--summary-json", type=Path, default=ALLREC_SUMMARY_JSON, help="Path to run summary JSON")
    parser.add_argument("--run-info", type=Path, default=RUN_INFO_JSON, help="Path to run info JSON output")
    parser.add_argument("--force", action="store_true", help="Force run even if another runner is reported running in run_info.json")
    args = parser.parse_args(argv)

    if not INDEX_PATH.exists():
        print(f"Error: file index not found at {INDEX_PATH}")
        sys.exit(1)

    index_df = pd.read_csv(INDEX_PATH)

    # Determine files to run
    file_list: list[tuple[str, Path, str]] = []
    is_allrec = args.all_recordings or (args.playlist and args.playlist.strip().lower() in ("allrec", "all-recordings"))
    cond_list = [c.strip() for c in args.conditions.split(",") if c.strip()] if args.conditions else None

    if args.file:
        fpath = Path(args.file)
        if not fpath.exists():
            matches = index_df[index_df["file"] == fpath.name]
            if not matches.empty:
                fpath = ROOT / matches.iloc[0]["path"]
            else:
                print(f"Error: File {args.file} not found.")
                sys.exit(1)
        m = index_df[index_df["file"] == fpath.name]
        b = m.iloc[0]["bearing"] if not m.empty else "UNKNOWN"
        c = m.iloc[0]["condition"] if not m.empty else "UNKNOWN"
        file_list = [(b, fpath, c)]
    elif args.bearing:
        subset = index_df[index_df["bearing"] == args.bearing]
        if subset.empty:
            print(f"Error: No recordings found for bearing {args.bearing}")
            sys.exit(1)
        for _, row in subset.iterrows():
            file_list.append((args.bearing, ROOT / row["path"], row["condition"]))
    elif args.test16:
        file_list = resolve_playlist("test16", index_df)
    elif is_allrec:
        file_list, per_cond_counts, total_found = resolve_allrec_playlist(
            index_df=index_df,
            conditions=cond_list,
            role=args.role,
        )
        print(f"[STARTUP] Manifest/Index total recordings found: {total_found}")
        print(f"[STARTUP] Recordings selected: {len(file_list)}")
        print(f"[STARTUP] Per-condition counts: {per_cond_counts}")
    else:
        # Default is now 'test' playlist
        pl_name = args.playlist if args.playlist else "test"
        print(f"[INFO] Running playlist: {pl_name}")
        file_list = resolve_playlist(pl_name, index_df)
        if cond_list:
            file_list = [it for it in file_list if it[2] in set(cond_list)]
        if args.role and args.role != "all":
            file_list = [it for it in file_list if get_bearing_info(it[0])["p2_role"].lower() == args.role.lower()]

    if not file_list:
        print("No files to process.")
        sys.exit(1)

    check_running_guard(Path(args.run_info), force=args.force)

    effective_playlist = "allrec" if is_allrec else (args.playlist if args.playlist else "test")
    write_run_info(Path(args.run_info), playlist=effective_playlist, mode="native", cpus=None, memory_limit=None)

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

    _init_live_csv(args.live_csv)
    print(f"Streaming results will be appended to: {args.live_csv}")

    iteration = 0
    total_played = 0
    total_failed = 0
    failures: list[dict[str, Any]] = []

    while True:
        iteration += 1
        print(f"\n--- Sequence Iteration {iteration} ({len(file_list)} recordings) ---")
        summaries: list[dict[str, Any]] = []
        for i_idx, item in enumerate(file_list, 1):
            bearing, fpath, condition = item[0], item[1], item[2]
            role = get_bearing_info(bearing)["p2_role"]
            fn = fpath.name
            print(f"[{i_idx}/{len(file_list)}] {bearing}, {condition}, {fn}, {role}")

            if not fpath.exists():
                err_msg = f"Recording file missing: {fn}"
                print(f"[ERROR] {err_msg}")
                total_failed += 1
                failures.append({"file": fn, "bearing": bearing, "condition": condition, "error": err_msg})
                continue

            try:
                res = run_recording(
                    engine=engine,
                    rec_path=fpath,
                    plc=plc,
                    speed=args.speed,
                    live_csv_path=args.live_csv,
                    chunk_size=args.chunk_size,
                )
                summaries.append(res)
                total_played += 1
            except Exception as exc:
                err_msg = f"Failed to load or process: {exc}"
                print(f"[ERROR] [{fn}] {err_msg}")
                total_failed += 1
                failures.append({"file": fn, "bearing": bearing, "condition": condition, "error": err_msg})
                continue

        write_playlist_summary(summaries, Path(args.summary_csv))

        if not args.loop:
            break

    if plc is not None:
        plc.close()

    total_candidates = len(file_list)
    print("\n================ RUN SUMMARY ================")
    print(f"Recordings selected: {total_candidates}")
    print(f"Recordings played  : {total_played}")
    print(f"Recordings failed  : {total_failed}")
    if failures:
        print("Failure details:")
        for f in failures:
            print(f"  - {f['file']} ({f['bearing']}, {f['condition']}): {f['error']}")
    print("=============================================")

    # Write summary JSON
    out_json = Path(args.summary_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    summary_data = {
        "timestamp": datetime.now().isoformat(),
        "playlist": "allrec" if is_allrec else args.playlist,
        "selected": total_candidates,
        "played": total_played,
        "failed": total_failed,
        "failures": failures,
    }
    with out_json.open("w", encoding="utf-8") as f:
        json.dump(summary_data, f, indent=2)
    print(f"[INFO] Wrote run summary to {out_json}")

    print("\nDemo runner completed.")
    mark_run_stopped(Path(args.run_info))
    if total_failed > 0 and not args.allow_failures:
        sys.exit(1)


if __name__ == "__main__":
    main()
