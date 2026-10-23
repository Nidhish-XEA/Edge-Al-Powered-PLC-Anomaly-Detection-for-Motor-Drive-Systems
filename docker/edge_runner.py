"""Edge runner for the Docker container.

Loads .npy recordings from docker/data/ in playlist order
(K005 -> KA04 -> KB23 -> K006 -> KA16 by default),
streams 1,600-sample chunks through EdgeEngine paced by --speed,
writes inference tags to the host PLC simulator over Modbus TCP,
and appends every window to /results/demo/live.csv (host-mounted).

Usage (inside container, see docker/run_edge_container.ps1):
    python docker/edge_runner.py [--playlist K005,KA04,...] [--speed N]
                                 [--loop] [--host HOST] [--port PORT]
                                 [--no-plc] [--chunk-size N]
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np

# ── path bootstrap ────────────────────────────────────────────────────────────
APP = Path("/app")  # container WORKDIR
sys.path.insert(0, str(APP))

from src.inference.edge_engine import EdgeEngine  # noqa: E402

# Optional Modbus client (pymodbus installed in container)
try:
    from pymodbus.client import ModbusTcpClient  # noqa: E402
    _MODBUS_AVAILABLE = True
except ImportError:
    _MODBUS_AVAILABLE = False

# ── paths ─────────────────────────────────────────────────────────────────────
DATA_DIR    = APP / "docker" / "data"
MANIFEST    = DATA_DIR / "manifest.json"
MODEL_PATH  = APP / "results" / "models" / "anomaly_vib_v1.npz"
LIVE_CSV    = Path("/results/demo/live.csv")   # host-mounted volume

DEFAULT_PLAYLIST = ["K005", "KA04", "KB23", "K006", "KA16"]
TEST16_PLAYLIST  = ["K005", "KA04", "KB23", "KB24", "KA16", "KI04", "K006"]  # test bearings only
CHUNK_SIZE       = 1_600
STATE_NAMES      = {0: "NORMAL", 1: "WARNING", 2: "ALARM"}


# ── CSV helpers ───────────────────────────────────────────────────────────────
def _init_csv(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        with path.open("w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow([
                "timestamp", "bearing", "recording",
                "window_index", "anomaly_score", "threshold",
                "health_pct", "alarm_state", "latency_us", "note",
            ])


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
) -> None:
    ts = datetime.now().isoformat(timespec="milliseconds")
    with path.open("a", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow([
            ts, bearing, recording, window_idx,
            f"{score:.4f}", f"{threshold:.4f}",
            f"{health_pct:.2f}", alarm_state, f"{latency_us:.1f}",
            note,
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
    ) -> bool:
        if self._client is None:
            return False
        hr1 = int(window_index) % 65536
        hr2 = int(round(health_pct * 10))
        hr3 = min(65535, max(0, int(round(anomaly_score * 100))))
        hr4 = int(alarm_state)
        hr5 = min(65535, max(0, int(round(latency_us))))
        try:
            res = self._client.write_registers(1, [hr1, hr2, hr3, hr4, hr5])
            return not res.isError()
        except Exception as exc:
            print(f"[PLC] Write error: {exc}", flush=True)
            return False

    def close(self) -> None:
        if self._client is not None:
            self._client.close()


# ── recording loader ──────────────────────────────────────────────────────────
def _load_manifest() -> list[dict]:
    with MANIFEST.open(encoding="utf-8") as f:
        return json.load(f)["recordings"]


def _build_playlist(playlist_bearings: list[str]) -> list[tuple[str, Path]]:
    """Return (bearing, npy_path) pairs in playlist order (first file per bearing)."""
    recordings = _load_manifest()
    index: dict[str, Path] = {}
    for rec in recordings:
        b = rec["bearing"]
        if b not in index:
            index[b] = DATA_DIR / rec["npy_file"]
    result: list[tuple[str, Path]] = []
    for b in playlist_bearings:
        if b in index:
            result.append((b, index[b]))
        else:
            print(f"[WARN] Bearing {b} not found in manifest - skipping.", flush=True)
    return result


# ── core streaming ────────────────────────────────────────────────────────────
def _stream_recording(
    engine: EdgeEngine,
    bearing: str,
    npy_path: Path,
    plc: "_PlcWriter | None",
    speed: float,
    chunk_size: int,
    note: str = "",
) -> None:
    signal: np.ndarray = np.load(npy_path)
    rec_name = npy_path.name
    n_samples = len(signal)
    fs = 64_000.0
    chunk_dur_s = chunk_size / fs          # real-time duration per chunk
    pace_interval = chunk_dur_s / speed if speed > 0 else 0.0

    print(
        f"\n=== STREAMING {rec_name}  bearing={bearing}  "
        f"samples={n_samples}  speed={speed:.1f}x ===",
        flush=True,
    )

    engine.reset()
    _init_csv(LIVE_CSV)

    start_wall = time.perf_counter()
    for chunk_idx, offset in enumerate(range(0, n_samples, chunk_size)):
        chunk = signal[offset: offset + chunk_size]
        if len(chunk) < chunk_size:
            break  # discard incomplete trailing chunk

        # pace to simulated real-time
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
            hpct    = w["health_pct"]
            state   = w["alarm_state"]
            lat     = w["latency_us"]

            if plc is not None:
                plc.write(w_idx, score, hpct, state, lat)

            _append_csv(
                LIVE_CSV, bearing, rec_name,
                w_idx, score, thresh, hpct, state, lat,
                note,
            )

            state_str = STATE_NAMES.get(state, str(state))
            print(
                f"[{rec_name}] Win {w_idx:04d} | "
                f"Score: {score:6.2f} (T:{thresh:.2f}) | "
                f"Health: {hpct:5.1f}% | {state_str:7s} | "
                f"Lat: {lat:.1f}us",
                flush=True,
            )


# ── main ──────────────────────────────────────────────────────────────────────
def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Containerised edge runner for motor anomaly detection."
    )
    parser.add_argument(
        "--playlist",
        default=",".join(DEFAULT_PLAYLIST),
        help=(
            "Comma-separated bearing IDs in play order "
            f"(default: {','.join(DEFAULT_PLAYLIST)})"
        ),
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
    args = parser.parse_args(argv)

    # Expand well-known playlist aliases
    playlist_arg = args.playlist.strip()
    if playlist_arg.lower() == "test16":
        playlist_bearings = TEST16_PLAYLIST
        use_test16 = True
    else:
        playlist_bearings = [b.strip() for b in playlist_arg.split(",") if b.strip()]
        use_test16 = False
    playlist = _build_playlist(playlist_bearings)
    if not playlist:
        print("ERROR: No valid bearings found in manifest for requested playlist.", flush=True)
        sys.exit(1)

    print(f"Loading EdgeEngine from {MODEL_PATH}", flush=True)
    engine = EdgeEngine(MODEL_PATH)

    plc: "_PlcWriter | None" = None
    if not args.no_plc:
        plc = _PlcWriter(host=args.host, port=args.port)

    iteration = 0
    while True:
        iteration += 1
        print(f"\n--- Playlist iteration {iteration} ---", flush=True)
        for bearing, npy_path in playlist:
            note = "test bearing, never used in training" if use_test16 else ""
            _stream_recording(
                engine=engine,
                bearing=bearing,
                npy_path=npy_path,
                plc=plc,
                speed=args.speed,
                chunk_size=args.chunk_size,
                note=note,
            )
        if not args.loop:
            break

    if plc is not None:
        plc.close()
    print("\nEdge runner completed.", flush=True)


if __name__ == "__main__":
    main()
