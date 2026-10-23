"""Stream replay module.

Simulates an incoming vibration stream by slicing a recorded signal into chunks
(default 1,600 samples = 25 ms at nominal 64 kHz) and pacing them according to
a speed multiplier.

Speed values:
  - 1.0: real time (25 ms chunk emitted every 25 ms)
  - N > 0: N times faster than real time
  - 0: as fast as possible (no sleep / throttling)
"""
from __future__ import annotations

import argparse
import logging
import time
from pathlib import Path
from typing import Generator, Sequence

import numpy as np

from src.data.loader import Recording, load_recording

log = logging.getLogger(__name__)
DEFAULT_FS = 64000.0
DEFAULT_CHUNK_SIZE = 1600  # 25 ms at 64 kHz


def replay_signal(
    signal: np.ndarray,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    speed: float = 1.0,
    fs: float = DEFAULT_FS,
) -> Generator[tuple[int, np.ndarray, float], None, None]:
    """Yield chunks of a 1D vibration signal with optional real-time pacing.

    Args:
        signal: 1D numpy array of vibration samples.
        chunk_size: Number of samples per chunk.
        speed: Speed multiplier (1.0 = real-time, N = N-x, 0 = unthrottled).
        fs: Nominal sampling frequency in Hz.

    Yields:
        Tuple of (chunk_index, chunk_samples, sim_time_seconds).
    """
    total_samples = len(signal)
    n_chunks = (total_samples + chunk_size - 1) // chunk_size

    t_start = time.perf_counter()
    accum_sim_time = 0.0

    for i in range(n_chunks):
        start = i * chunk_size
        end = min(start + chunk_size, total_samples)
        chunk = signal[start:end]
        sim_time = start / fs
        chunk_duration = len(chunk) / fs
        accum_sim_time += chunk_duration

        if speed > 0:
            target_elapsed = accum_sim_time / speed
            actual_elapsed = time.perf_counter() - t_start
            sleep_needed = target_elapsed - actual_elapsed
            if sleep_needed > 0.0005:
                time.sleep(sleep_needed)

        yield i, chunk, sim_time


def replay_recording(
    recording: str | Path | Recording,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    speed: float = 1.0,
    fs: float = DEFAULT_FS,
) -> Generator[tuple[int, np.ndarray, float], None, None]:
    """Replay vibration channel from a Recording object or file path."""
    if isinstance(recording, (str, Path)):
        rec = load_recording(recording)
    else:
        rec = recording

    yield from replay_signal(rec.vibration, chunk_size=chunk_size, speed=speed, fs=fs)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Replay vibration signal stream.")
    parser.add_argument("--file", type=Path, required=True, help="Path to MAT recording file")
    parser.add_argument("--chunk-size", type=int, default=DEFAULT_CHUNK_SIZE, help="Samples per chunk")
    parser.add_argument("--speed", type=float, default=1.0, help="Replay speed (1=realtime, 0=max)")
    parser.add_argument("--fs", type=float, default=DEFAULT_FS, help="Nominal sampling rate (Hz)")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    log.info("Replaying %s at speed=%.2fx (chunk_size=%d)", args.file, args.speed, args.chunk_size)

    count = 0
    t0 = time.perf_counter()
    for chunk_idx, chunk, sim_t in replay_recording(args.file, chunk_size=args.chunk_size, speed=args.speed, fs=args.fs):
        count += 1
        if chunk_idx % 20 == 0:
            log.info("Chunk %d | sim_t: %.3fs | samples: %d", chunk_idx, sim_t, len(chunk))

    elapsed = time.perf_counter() - t0
    log.info("Finished replaying %d chunks in %.3fs.", count, elapsed)


if __name__ == "__main__":
    main()
