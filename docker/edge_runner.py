"""Edge runner for the Docker container.

Loads .npy recordings from docker/data/ in playlist order
(test playlist by default: 16 P2 test bearings, healthy first, then real damage),
streams 1,600-sample chunks through EdgeEngine paced by --speed,
writes inference tags to the host PLC simulator over Modbus TCP (HR1..HR8),
and appends every window to /results/demo/live.csv (host-mounted).

After each pass, writes /results/demo/playlist_summary.csv.

Context signals (phase current + temperature) are streamed in lock-step with
vibration (same sample boundaries). They are appended to live.csv and written
to HR6/HR7/HR8 but do NOT enter EdgeEngine or affect the anomaly decision.

Usage (inside container, see docker/run_edge_container.ps1):
    python docker/edge_runner.py [--playlist test|val|train|all|test16|playlist]
                                 [--speed N] [--loop] [--host HOST] [--port PORT]
                                 [--no-plc] [--chunk-size N]
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
from pathlib import Path
import shutil
import sys
import time
from datetime import datetime, timezone, timedelta
import re
from typing import Any

import psutil

import numpy as np

# ── path bootstrap ────────────────────────────────────────────────────────────
APP = Path("/app")  # container WORKDIR
ROOT = Path(__file__).resolve().parents[1]
for p in (APP, ROOT):
    if p.exists() and str(p) not in sys.path:
        sys.path.insert(0, str(p))

from src.inference.bearing_roles import (               # noqa: E402
    BEARING_ROLES,
    PLAYLIST_ALL,
    PLAYLIST_LEGACY_FIVE,
    PLAYLIST_LEGACY_TEST16,
    PLAYLIST_TEST,
    PLAYLIST_TRAIN,
    PLAYLIST_VAL,
    get_bearing_info,
)
from src.inference.context_signals import (              # noqa: E402
    temp_for_window,
    window_current_stats,
)
from src.inference.edge_engine import EdgeEngine          # noqa: E402

# Optional Modbus client (pymodbus installed in container)
try:
    from pymodbus.client import ModbusTcpClient  # noqa: E402
    _MODBUS_AVAILABLE = True
except ImportError:
    _MODBUS_AVAILABLE = False

# ── paths ─────────────────────────────────────────────────────────────────────
BASE_DIR    = APP if APP.exists() and (APP / "results").exists() else ROOT
DATA_DIR    = BASE_DIR / "docker" / "data"
MANIFEST    = DATA_DIR / "manifest.json"
MODEL_PATH  = BASE_DIR / "results" / "models" / "anomaly_vib_v1.npz"
DEMO_DIR    = Path("/results/demo") if Path("/results/demo").exists() else BASE_DIR / "results" / "demo"
LIVE_CSV    = DEMO_DIR / "live.csv"
SUMMARY_CSV = DEMO_DIR / "playlist_summary.csv"
ALLREC_SUMMARY_JSON = DEMO_DIR / "allrec_run_summary.json"
RUN_INFO_JSON = DEMO_DIR / "run_info.json"


def get_container_tz() -> timezone | None:
    """Resolve timezone from EDGE_TZ_OFFSET env var (e.g. '+05:30').
    
    If not provided or invalid, falls back to the system's local timezone.
    """
    offset_str = os.environ.get("EDGE_TZ_OFFSET")
    if offset_str:
        m = re.match(r"^([+-])(\d{1,2}):?(\d{2})$", offset_str.strip())
        if m:
            sign = 1 if m.group(1) == "+" else -1
            hours = int(m.group(2))
            minutes = int(m.group(3))
            return timezone(sign * timedelta(hours=hours, minutes=minutes))
    return datetime.now().astimezone().tzinfo


def now_iso() -> str:
    """Return ISO 8601 string with UTC offset matching host / configured timezone."""
    tz = get_container_tz()
    return datetime.now(tz).isoformat(timespec="milliseconds")


def check_running_guard(run_info_path: Path, force: bool = False) -> None:
    """Guard against multiple concurrent runner instances."""
    if force or not run_info_path.exists():
        return
    try:
        with run_info_path.open("r", encoding="utf-8") as f:
            info = json.load(f)
        status = info.get("status", "running")
        pid = info.get("pid")
        mode = info.get("mode", "docker")
        if status == "running":
            # If native, check PID existence. If docker, host PID cannot be verified directly from container
            # unless running in same namespace; still reject if status is running.
            if mode == "native" and pid is not None:
                if psutil.pid_exists(int(pid)):
                    print(
                        f"[ERROR] Another runner is already running (PID {pid}, mode '{mode}', "
                        f"started at {info.get('started_at')}).\n"
                        f"Use --force to override.",
                        file=sys.stderr,
                        flush=True,
                    )
                    sys.exit(1)
            elif mode == "docker":
                # In docker, if heartbeat_at is less than 10s old, another container is active
                hb_str = info.get("heartbeat_at") or info.get("started_at")
                if hb_str:
                    try:
                        hb_dt = datetime.fromisoformat(hb_str.replace("Z", "+00:00"))
                        if hb_dt.tzinfo is None:
                            hb_dt = hb_dt.astimezone()
                        now_dt = datetime.now().astimezone()
                        if (now_dt - hb_dt).total_seconds() < 10.0:
                            print(
                                f"[ERROR] Another Docker runner appears active (started {info.get('started_at')}, "
                                f"heartbeat {hb_str}). Use --force to override.",
                                file=sys.stderr,
                                flush=True,
                            )
                            sys.exit(1)
                    except Exception:
                        pass
    except Exception as exc:
        print(f"[WARN] Failed checking run guard: {exc}", file=sys.stderr, flush=True)


def write_run_info(out_path: Path, playlist: str, mode: str = "docker", cpus: Any = None, memory_limit: Any = None) -> None:
    """Write run_info.json at runner startup."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ts = now_iso()
    info = {
        "mode": mode,
        "status": "running",
        "cpus": cpus,
        "memory_limit": memory_limit,
        "playlist": playlist,
        "started_at": ts,
        "heartbeat_at": ts,
        "pid": os.getpid(),
    }
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(info, f, indent=2)
    print(f"[INFO] Wrote run info to {out_path}", flush=True)


def update_run_heartbeat(out_path: Path) -> None:
    """Update heartbeat_at in run_info.json periodically."""
    if not out_path.exists():
        return
    try:
        with out_path.open("r", encoding="utf-8") as f:
            info = json.load(f)
        info["heartbeat_at"] = now_iso()
        with out_path.open("w", encoding="utf-8") as f:
            json.dump(info, f, indent=2)
    except Exception:
        pass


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


ROLE_ORDER = {"test": 0, "val": 1, "train": 2}
GROUP_ORDER = {"healthy": 0, "artificial": 1, "real": 2}
COND_ORDER = {"N09_M07_F10": 0, "N15_M07_F10": 1, "N15_M01_F10": 2, "N15_M07_F04": 3}

CHUNK_SIZE       = 1_600
WINDOW_SAMPLES   = 16_000
STATE_NAMES      = {0: "NORMAL", 1: "WARNING", 2: "ALARM"}

# CSV column order (keep existing 18 columns, append condition as column 19)
_CSV_COLUMNS = [
    "timestamp", "bearing", "recording",
    "window_index", "anomaly_score", "threshold",
    "health_pct", "alarm_state", "latency_us", "note",
    "rms_i1", "rms_i2", "p2p_i1", "p2p_i2", "temp",
    "group", "p2_role", "role_note", "condition",
]


# ── CSV helpers ───────────────────────────────────────────────────────────────
def _rotate_old_csv(csv_path: Path) -> None:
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
            print(f"[INFO] Rotated older live.csv to {dest.name}", flush=True)
    except Exception as exc:
        print(f"[WARN] Failed checking live.csv header: {exc}", flush=True)


def _init_csv(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    _rotate_old_csv(path)
    if not path.exists():
        with path.open("w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(_CSV_COLUMNS)


def _fmt(v: float) -> str:
    return "" if math.isnan(v) else f"{v:.4f}"


def _append_csv(
    path: Path,
    bearing: str,
    recording: str,
    window_idx: int,
    score: float,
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
    ts = now_iso()
    with path.open("a", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow([
            ts, bearing, recording, window_idx,
            f"{score:.4f}", f"{threshold:.4f}",
            f"{health_pct:.2f}", alarm_state, f"{latency_us:.1f}",
            note,
            _fmt(rms_i1), _fmt(rms_i2), _fmt(p2p_i1), _fmt(p2p_i2), _fmt(temp),
            group, p2_role, role_note, condition,
        ])


# ── Modbus helper ─────────────────────────────────────────────────────────────
class _PlcWriter:
    """Thin Modbus TCP writer (no pymodbus dependency at import time)."""

    def __init__(self, host: str, port: int) -> None:
        self._client = None
        if not _MODBUS_AVAILABLE:
            print("[PLC] pymodbus not available - PLC writes disabled.", flush=True)
            return
        self._client = ModbusTcpClient(host, port=port)
        for attempt in range(10):
            if self._client.connect():
                print(f"[PLC] Connected to {host}:{port}", flush=True)
                return
            print(f"[PLC] Connection attempt {attempt + 1}/10 failed, retrying...", flush=True)
            time.sleep(0.5)
        print(f"[PLC] Could not connect to {host}:{port} - continuing without PLC.", flush=True)
        self._client = None

    def write(
        self,
        window_index: int,
        anomaly_score: float,
        health_pct: float,
        alarm_state: int,
        latency_us: float,
        rms_i1: float = float("nan"),
        temp: float = float("nan"),
        role_code: int = 0,
    ) -> bool:
        """Write HR1..HR8. HR6=rms_i1*1000, HR7=temp*10, HR8=role_code."""
        if self._client is None:
            return False
        hr1 = int(window_index) % 65536
        hr2 = int(round(health_pct * 10))
        hr3 = min(65535, max(0, int(round(anomaly_score * 100))))
        hr4 = int(alarm_state)
        hr5 = min(65535, max(0, int(round(latency_us))))
        hr6 = 0 if math.isnan(rms_i1) else min(65535, max(0, int(round(rms_i1 * 1000))))
        hr7 = 0 if math.isnan(temp) else min(65535, max(0, int(round(temp * 10))))
        hr8 = int(role_code) % 65536
        try:
            res = self._client.write_registers(1, [hr1, hr2, hr3, hr4, hr5, hr6, hr7, hr8])
            return not res.isError()
        except Exception as exc:
            print(f"[PLC] Write error: {exc}", flush=True)
            return False

    def close(self) -> None:
        if self._client is not None:
            self._client.close()


# ── recording loader ──────────────────────────────────────────────────────────
def _load_manifest(path: Path | None = None) -> list[dict]:
    p = path or MANIFEST
    with p.open(encoding="utf-8") as f:
        data = json.load(f)
        return data.get("recordings", data) if isinstance(data, dict) else data


def _resolve_playlist_bearings(playlist_arg: str) -> list[str]:
    arg = (playlist_arg or "test").strip().lower()
    if arg == "test":
        return PLAYLIST_TEST
    elif arg == "val":
        return PLAYLIST_VAL
    elif arg == "train":
        return PLAYLIST_TRAIN
    elif arg == "all":
        return PLAYLIST_ALL
    elif arg == "test16":
        return PLAYLIST_LEGACY_TEST16
    elif arg == "playlist":
        return PLAYLIST_LEGACY_FIVE
    else:
        return [b.strip() for b in playlist_arg.split(",") if b.strip()]


def _build_playlist(playlist_bearings: list[str], manifest_path: Path | None = None) -> list[dict]:
    """Return list of recording entry dicts, one per bearing."""
    recordings = _load_manifest(manifest_path)
    index: dict[str, dict] = {}
    for rec in recordings:
        b = rec["bearing"]
        if b not in index:
            index[b] = rec
    result = []
    for b in playlist_bearings:
        if b in index:
            result.append(index[b])
        else:
            print(f"[WARN] Bearing {b} not found in manifest - skipping.", flush=True)
    return result


def _build_allrec_playlist(
    conditions: list[str] | None = None,
    role: str = "all",
    manifest_path: Path | None = None,
) -> tuple[list[dict], dict[str, int], int]:
    """Build allrec playlist sorted by role -> group -> bearing -> condition -> repeat.

    Returns (selected_recordings, per_condition_counts, total_manifest_count).
    """
    recordings = _load_manifest(manifest_path)
    total_found = len(recordings)

    # Filter by role
    role_norm = (role or "all").strip().lower()
    if role_norm != "all":
        recordings = [r for r in recordings if r.get("p2_role", "").lower() == role_norm]

    # Filter by conditions
    if conditions:
        cond_set = {c.strip() for c in conditions if c.strip()}
        recordings = [r for r in recordings if r.get("condition") in cond_set]

    # Sort: role -> group -> bearing -> condition -> repeat
    recordings.sort(key=lambda r: (
        ROLE_ORDER.get(r.get("p2_role", ""), 99),
        GROUP_ORDER.get(r.get("group", ""), 99),
        r.get("bearing", ""),
        COND_ORDER.get(r.get("condition", ""), 99),
        int(r.get("repeat", 1)),
    ))

    per_condition: dict[str, int] = {}
    for r in recordings:
        c = r.get("condition", "UNKNOWN")
        per_condition[c] = per_condition.get(c, 0) + 1

    return recordings, per_condition, total_found


# ── core streaming ────────────────────────────────────────────────────────────
def _stream_recording(
    engine: EdgeEngine,
    bearing: str,
    vib_path: Path,
    i1_path: Path | None,
    i2_path: Path | None,
    temp_list: list,
    plc: _PlcWriter | None,
    speed: float,
    chunk_size: int,
    note: str = "",
    live_csv: Path = LIVE_CSV,
    condition: str = "",
) -> dict[str, Any]:
    vib: np.ndarray = np.load(vib_path)
    i1: np.ndarray  = np.load(i1_path) if (i1_path and i1_path.exists()) else np.zeros_like(vib)
    i2: np.ndarray  = np.load(i2_path) if (i2_path and i2_path.exists()) else np.zeros_like(vib)
    temp_arr = np.array(temp_list, dtype=np.float64) if temp_list else np.array([], dtype=np.float64)

    role_info = get_bearing_info(bearing)
    group = str(role_info["group"])
    p2_role = str(role_info["p2_role"])
    role_note = str(role_info["role_note"])
    role_code = int(role_info["role_code"])

    rec_name = vib_path.name
    cond_str = condition or rec_name.split("_K")[0]
    n_samples = len(vib)
    fs = 64_000.0
    chunk_dur_s = chunk_size / fs
    pace_interval = chunk_dur_s / speed if speed > 0 else 0.0
    has_ctx = i1_path is not None

    print(
        f"\n=== STREAMING {rec_name}  bearing={bearing}  condition={cond_str}  group={group}  role={p2_role}  "
        f"samples={n_samples}  speed={speed:.1f}x ===",
        flush=True,
    )
    print(f"Role note: {role_note}", flush=True)

    engine.reset()
    _init_csv(live_csv)
    rec_win_idx = 0  # 0-based completed window counter

    scores: list[float] = []
    alarm_states: list[int] = []
    threshold = 18.95

    start_wall = time.perf_counter()
    for chunk_idx, offset in enumerate(range(0, n_samples, chunk_size)):
        chunk = vib[offset: offset + chunk_size]
        if len(chunk) < chunk_size:
            break  # discard incomplete trailing chunk

        if pace_interval > 0:
            expected_wall = start_wall + chunk_idx * pace_interval
            now = time.perf_counter()
            sleep_s = expected_wall - now
            if sleep_s > 0:
                time.sleep(sleep_s)

        windows = engine.process_chunk(chunk)
        for w in windows:
            w_idx   = w["window_index"]
            score   = w["anomaly_score"]
            thresh  = w["threshold"]
            threshold = thresh
            hpct    = w["health_pct"]
            state   = w["alarm_state"]
            lat     = w["latency_us"]

            scores.append(score)
            alarm_states.append(state)

            # Context signals: 0-based rec_win_idx slice
            W = WINDOW_SAMPLES
            start_samp = rec_win_idx * W
            end_samp = (rec_win_idx + 1) * W
            if has_ctx and end_samp <= len(i1) and end_samp <= len(i2):
                ctx = window_current_stats(i1[start_samp:end_samp], i2[start_samp:end_samp])
            else:
                ctx = {"rms_i1": float("nan"), "rms_i2": float("nan"),
                       "p2p_i1": float("nan"), "p2p_i2": float("nan")}

            t_val = temp_for_window(temp_arr, rec_win_idx)

            if plc is not None:
                plc.write(w_idx, score, hpct, state, lat,
                          rms_i1=ctx["rms_i1"], temp=t_val, role_code=role_code)

            _append_csv(
                live_csv, bearing, rec_name,
                w_idx, score, thresh, hpct, state, lat,
                note,
                ctx["rms_i1"], ctx["rms_i2"], ctx["p2p_i1"], ctx["p2p_i2"],
                t_val,
                group=group, p2_role=p2_role, role_note=role_note,
                condition=cond_str,
            )

            state_str = STATE_NAMES.get(state, str(state))
            print(
                f"[{rec_name}] Win {w_idx:04d} (0-idx:{rec_win_idx:02d}) | "
                f"Score: {score:6.2f} (T:{thresh:.2f}) | "
                f"Health: {hpct:5.1f}% | {state_str:7s} | "
                f"Lat: {lat:.1f}us | RMS_i1: {_fmt(ctx['rms_i1'])} | Temp: {_fmt(t_val)}",
                flush=True,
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
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["bearing", "group", "p2_role", "condition", "windows", "flagged_fraction", "max_alarm_state", "mean_score"]
    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(summaries)
    print(f"\n[INFO] Wrote playlist summary ({len(summaries)} recordings) to {out_path}", flush=True)


# ── main ──────────────────────────────────────────────────────────────────────
def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Containerised edge runner for motor anomaly detection."
    )
    parser.add_argument(
        "--manifest",
        default=None,
        help="Path to manifest JSON (default: docker/data/manifest.json)",
    )
    parser.add_argument(
        "--data-dir",
        default=None,
        help="Path to data directory containing .npy files (default: docker/data)",
    )
    parser.add_argument(
        "--playlist",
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
    parser.add_argument(
        "--max-recordings",
        type=int,
        default=None,
        help="Maximum number of recordings to play before exiting",
    )
    parser.add_argument(
        "--speed", type=float, default=4.0,
        help="Replay speed multiplier (default: 4.0; 0 = unthrottled)",
    )
    parser.add_argument(
        "--loop", action="store_true",
        help="Loop the playlist indefinitely",
    )
    parser.add_argument(
        "--host", default="host.docker.internal",
        help="Modbus PLC host (default: host.docker.internal)",
    )
    parser.add_argument(
        "--port", type=int, default=5020,
        help="Modbus PLC port (default: 5020)",
    )
    parser.add_argument(
        "--no-plc", action="store_true",
        help="Disable Modbus PLC writes",
    )
    parser.add_argument(
        "--chunk-size", type=int, default=CHUNK_SIZE,
        help=f"Chunk size in samples (default: {CHUNK_SIZE})",
    )
    parser.add_argument(
        "--live-csv", type=Path, default=LIVE_CSV,
        help=f"Path to live CSV output (default: {LIVE_CSV})",
    )
    parser.add_argument(
        "--summary-csv", type=Path, default=SUMMARY_CSV,
        help=f"Path to playlist summary CSV output (default: {SUMMARY_CSV})",
    )
    parser.add_argument(
        "--summary-json", type=Path, default=ALLREC_SUMMARY_JSON,
        help=f"Path to run summary JSON output (default: {ALLREC_SUMMARY_JSON})",
    )
    parser.add_argument(
        "--run-info", type=Path, default=RUN_INFO_JSON,
        help=f"Path to run info JSON output (default: {RUN_INFO_JSON})",
    )
    parser.add_argument(
        "--force", action="store_true",
        help="Force run even if another runner is reported running in run_info.json",
    )
    args = parser.parse_args(argv)

    manifest_path = Path(args.manifest).resolve() if args.manifest else MANIFEST
    data_dir = Path(args.data_dir).resolve() if args.data_dir else DATA_DIR

    is_allrec = args.all_recordings or (args.playlist and args.playlist.strip().lower() in ("allrec", "all-recordings"))

    cond_list = [c.strip() for c in args.conditions.split(",") if c.strip()] if args.conditions else None

    if is_allrec:
        playlist, per_cond_counts, total_found = _build_allrec_playlist(
            conditions=cond_list,
            role=args.role,
            manifest_path=manifest_path,
        )
        print(f"[STARTUP] Manifest total recordings found: {total_found}", flush=True)
        print(f"[STARTUP] Recordings selected: {len(playlist)}", flush=True)
        print(f"[STARTUP] Per-condition counts: {per_cond_counts}", flush=True)
    else:
        playlist_bearings = _resolve_playlist_bearings(args.playlist)
        playlist = _build_playlist(playlist_bearings, manifest_path=manifest_path)
        # Apply conditions filter if provided
        if cond_list:
            playlist = [r for r in playlist if r.get("condition") in set(cond_list)]
        # Apply role filter if provided
        if args.role and args.role != "all":
            playlist = [r for r in playlist if r.get("p2_role", "").lower() == args.role.lower()]

    if args.max_recordings is not None and args.max_recordings > 0:
        playlist = playlist[:args.max_recordings]

    if not playlist:
        print("ERROR: No valid recordings found in manifest for requested playlist/filters.", flush=True)
        sys.exit(1)

    check_running_guard(Path(args.run_info), force=args.force)

    env_cpus = os.environ.get("EDGE_CPUS")
    cpus_val: Any = None
    if env_cpus:
        try:
            cpus_val = int(env_cpus) if "." not in env_cpus else float(env_cpus)
        except ValueError:
            cpus_val = env_cpus
    mem_val = os.environ.get("EDGE_MEM")

    effective_pl = "allrec" if is_allrec else (args.playlist if args.playlist else "test")
    write_run_info(
        Path(args.run_info),
        playlist=effective_pl,
        mode="docker",
        cpus=cpus_val,
        memory_limit=mem_val,
    )

    print(f"Loading EdgeEngine from {MODEL_PATH}", flush=True)
    engine = EdgeEngine(MODEL_PATH)

    plc: _PlcWriter | None = None
    if not args.no_plc:
        plc = _PlcWriter(host=args.host, port=args.port)

    iteration = 0
    total_played = 0
    total_failed = 0
    failures: list[dict[str, Any]] = []

    while True:
        iteration += 1
        print(f"\n--- Playlist iteration {iteration} ({len(playlist)} recordings) ---", flush=True)
        summaries: list[dict[str, Any]] = []
        for i_idx, entry in enumerate(playlist, 1):
            b = entry["bearing"]
            cond = entry.get("condition", "UNKNOWN")
            fn = entry.get("file", entry.get("npy_file", "UNKNOWN"))
            role = entry.get("p2_role", "UNKNOWN")
            print(f"[{i_idx}/{len(playlist)}] {b}, {cond}, {fn}, {role}", flush=True)

            vib_path = data_dir / entry["npy_file"]
            i1_path = data_dir / entry["npy_i1_file"] if entry.get("npy_i1_file") else None
            i2_path = data_dir / entry["npy_i2_file"] if entry.get("npy_i2_file") else None
            temp_list = entry.get("temp", [])

            # Check existence and attempt load
            if not vib_path.exists():
                err_msg = f"Vibration file missing: {vib_path.name}"
                print(f"[ERROR] {err_msg}", flush=True)
                total_failed += 1
                failures.append({"file": fn, "bearing": b, "condition": cond, "error": err_msg})
                continue

            try:
                res = _stream_recording(
                    engine=engine,
                    bearing=b,
                    vib_path=vib_path,
                    i1_path=i1_path,
                    i2_path=i2_path,
                    temp_list=temp_list,
                    plc=plc,
                    speed=args.speed,
                    chunk_size=args.chunk_size,
                    live_csv=args.live_csv,
                    condition=cond,
                )
                summaries.append(res)
                total_played += 1
            except Exception as exc:
                err_msg = f"Failed to load or process: {exc}"
                print(f"[ERROR] [{fn}] {err_msg}", flush=True)
                total_failed += 1
                failures.append({"file": fn, "bearing": b, "condition": cond, "error": err_msg})
                continue

        write_playlist_summary(summaries, Path(args.summary_csv))

        if not args.loop:
            break

    if plc is not None:
        plc.close()

    total_candidates = len(playlist)
    print("\n================ RUN SUMMARY ================", flush=True)
    print(f"Recordings selected: {total_candidates}", flush=True)
    print(f"Recordings played  : {total_played}", flush=True)
    print(f"Recordings failed  : {total_failed}", flush=True)
    if failures:
        print("Failure details:", flush=True)
        for f in failures:
            print(f"  - {f['file']} ({f['bearing']}, {f['condition']}): {f['error']}", flush=True)
    print("=============================================", flush=True)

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
    print(f"[INFO] Wrote run summary to {out_json}", flush=True)

    print("\nEdge runner completed.", flush=True)
    mark_run_stopped(Path(args.run_info))
    if total_failed > 0 and not args.allow_failures:
        sys.exit(1)


if __name__ == "__main__":
    main()
