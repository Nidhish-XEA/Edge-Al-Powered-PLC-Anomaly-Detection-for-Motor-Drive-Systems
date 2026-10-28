# Docker Edge Emulation Benchmark

> [!IMPORTANT]
> **Operational Boundary Notice:**
> - **Environment:** Docker on Windows/WSL2, x86, NOT edge hardware; `--cpus` limits execution time quota, not CPU clock speed.
> - **Scope:** Desktop emulation of streaming edge inference using a lightweight containerized environment.
> - **Channels:** Single vibration channel (`vibration_1`) processed via pure-NumPy [`EdgeEngine`](file:///D:/New%20folder/NEW%20PRJ_109/Motor-Anomaly-Detection/src/inference/edge_engine.py).

---

## 1. Overview & Setup

The Docker emulation environment evaluates the standalone, streaming runtime performance and memory consumption of the vibration anomaly detector under constrained resources.

- **Operating Condition:** The benchmark used 25 recordings from one operating condition (`N09_M07_F10`).
- **Memory Footprint Scope:** Peak memory includes the Python interpreter runtime, imported packages, and the loaded recording data arrays in memory.
- **Timing Scope:** The load check measures computational window feature extraction and Mahalanobis scoring; it does not cover real-time hardware interrupt jitter, OS scheduling jitter, or sensor bus/DMA I/O latency.
- **Base Image:** `python:3.12-slim`
- **Dependencies:** `numpy==2.5.4`, `psutil==7.2.2` (no sklearn, scipy, pandas, or torch)
- **Model Artifact:** `results/models/anomaly_vib_v1.npz` (13 features, Ledoit-Wolf Mahalanobis distance)
- **Streaming Pipeline:** 1,600-sample chunks fed into `StreamingWindower` (16,000 samples / 250 ms hop, 64 kHz nominal)
- **Dataset Replayed:** 25 recordings (6,413,049 samples = 100.20 s stream time; 399 windows) across bearings `K005`, `K006`, `KA04`, `KB23`, and `KI04`.

---

## 2. Container Reproduction Verification

Host scores and container scores were compared window-by-window for the first 3 recordings:
- `N09_M07_F10_K005_1.mat` (16 windows)
- `N09_M07_F10_K005_10.mat` (16 windows)
- `N09_M07_F10_K005_11.mat` (16 windows)

```
=========================================================================
  VERIFICATION: HOST VS CONTAINER SCORES (FIRST 3 RECORDINGS)
=========================================================================

File: N09_M07_F10_K005_1.mat
  Windows evaluated: 16
  Container scores (first 5): [16.3854, 17.5093, 17.2949, 16.5608, 17.0058]
  Host scores      (first 5): [16.3854, 17.5093, 17.2949, 16.5608, 17.0058]
  Absolute diffs   (first 5): [0.0, 0.0, 0.0, 0.0, 0.0]
  Max absolute diff: 0.00e+00

File: N09_M07_F10_K005_10.mat
  Windows evaluated: 16
  Container scores (first 5): [18.0818, 17.3048, 17.2647, 17.1458, 17.2213]
  Host scores      (first 5): [18.0818, 17.3048, 17.2647, 17.1458, 17.2213]
  Absolute diffs   (first 5): [0.0, 0.0, 0.0, 0.0, 0.0]
  Max absolute diff: 0.00e+00

File: N09_M07_F10_K005_11.mat
  Windows evaluated: 16
  Container scores (first 5): [17.3444, 16.6539, 16.4614, 17.1245, 16.8564]
  Host scores      (first 5): [17.3444, 16.6539, 16.4614, 17.1245, 16.8564]
  Absolute diffs   (first 5): [0.0, 0.0, 0.0, 0.0, 0.0]
  Max absolute diff: 0.00e+00

Overall Max Absolute Difference: 0.00e+00
VERIFICATION RESULT: SUCCESS (max absolute difference < 1e-6).
```

---

## 3. Benchmark Execution & Measured Metrics

### Exact Commands

```powershell
# Run 1: 512 MB memory limit, 1 vCPU
docker run --name bench_512m --cpus=1 --memory=512m --network none edge-anomaly-bench:v1
docker inspect --format 'ExitCode={{.State.ExitCode}} OOMKilled={{.State.OOMKilled}}' bench_512m
docker rm bench_512m

# Run 2: 1 GB memory limit, 1 vCPU
docker run --name bench_1g --cpus=1 --memory=1g --network none edge-anomaly-bench:v1
docker inspect --format 'ExitCode={{.State.ExitCode}} OOMKilled={{.State.OOMKilled}}' bench_1g
docker rm bench_1g
```

### Measured Performance Comparison

| Metric | `--cpus=1 --memory=512m` | `--cpus=1 --memory=1g` |
|---|---|---|
| **Exit Code** | 0 | 0 |
| **OOM Status** | `OOMKilled=false` | `OOMKilled=false` |
| **Peak Memory (cgroup v2)** | 23,277,568 bytes (22.20 MB) | 24,203,264 bytes (23.08 MB) |
| **Total Stream Audio** | 100.2039 s (399 windows) | 100.2039 s (399 windows) |
| **Total Processing Time** | 0.3960 s | 0.3992 s |
| **Real-Time Factor (RTF)** | **0.003952** (~253× real-time) | **0.003984** (~251× real-time) |
| **Mean Window Latency** | 0.9161 ms (916.10 µs) | 0.9209 ms (920.93 µs) |
| **p50 Window Latency** | 0.8675 ms (867.50 µs) | 0.8663 ms (866.30 µs) |
| **p95 Window Latency** | 1.2476 ms (1,247.56 µs) | 1.3136 ms (1,313.62 µs) |
| **p99 Window Latency** | 1.5508 ms (1,550.80 µs) | 1.5695 ms (1,569.54 µs) |
| **Min / Max Latency** | 0.8114 ms / 2.4755 ms | 0.8039 ms / 2.8496 ms |

---

## 4. Slowdown Table (Real-Time Deadline Analysis)

With a 250 ms hop size (16,000 samples at 64,000 Hz), processing must complete within **250.0 ms** to maintain real-time throughput without dropped windows.

### Projected Latency Under Hypothetical Slower Cores

#### 512m Run (Baseline: Mean = 0.9161 ms, p99 = 1.5508 ms, Max = 2.4755 ms)

| Slowdown Scenario | Mean Latency × N | Mean Load (% of 250 ms) | p99 Latency × N | p99 Load (% of 250 ms) | Max Latency × N | Max Load (% of 250 ms) | Deadline Holds? |
|---|---|---|---|---|---|---|---|
| **Hypothetical 1× slower core** | 0.92 ms | 0.37% | 1.55 ms | 0.62% | 2.48 ms | 0.99% | **YES** |
| **Hypothetical 5× slower core** | 4.58 ms | 1.83% | 7.75 ms | 3.10% | 12.38 ms | 4.95% | **YES** |
| **Hypothetical 10× slower core** | 9.16 ms | 3.66% | 15.51 ms | 6.20% | 24.76 ms | 9.90% | **YES** |
| **Hypothetical 20× slower core** | 18.32 ms | 7.33% | 31.02 ms | 12.41% | 49.51 ms | 19.80% | **YES** |

#### 1g Run (Baseline: Mean = 0.9209 ms, p99 = 1.5695 ms, Max = 2.8496 ms)

| Slowdown Scenario | Mean Latency × N | Mean Load (% of 250 ms) | p99 Latency × N | p99 Load (% of 250 ms) | Max Latency × N | Max Load (% of 250 ms) | Deadline Holds? |
|---|---|---|---|---|---|---|---|
| **Hypothetical 1× slower core** | 0.92 ms | 0.37% | 1.57 ms | 0.63% | 2.85 ms | 1.14% | **YES** |
| **Hypothetical 5× slower core** | 4.60 ms | 1.84% | 7.85 ms | 3.14% | 14.25 ms | 5.70% | **YES** |
| **Hypothetical 10× slower core** | 9.21 ms | 3.68% | 15.70 ms | 6.28% | 28.50 ms | 11.40% | **YES** |
| **Hypothetical 20× slower core** | 18.42 ms | 7.37% | 31.39 ms | 12.56% | 56.99 ms | 22.80% | **YES** |

---

## 6. Context Signals Streaming Extension (Demo Runner)

In addition to standalone vibration benchmark replay, `docker/edge_runner.py` in the container now streams lock-step context signals alongside the vibration signal for the live demo:
- **Phase Current Channels:** `phase_current_1` and `phase_current_2` (exported as float32 `.npy` files) are sliced at the exact same 1,600-sample chunk boundaries and 16,000-sample window boundaries.
- **RMS and Peak-to-Peak Statistics:** For each completed window, root-mean-square and peak-to-peak amplitude (`rms_i1`, `rms_i2`, `p2p_i1`, `p2p_i2`) are calculated via `src/inference/context_signals.py`.
- **Temperature:** The 1 Hz bearing temperature channel is mapped to each window using floor indexing of the window start time.
- **Decoupled Architecture:** Context signals are written to `live.csv` and broadcast via Modbus to `HR6` (current RMS $\times 1000$), `HR7` (temperature $\times 10$), and `HR8` (role code: 0 = test, 1 = validation, 2 = training). They **never** enter the `EdgeEngine`, modify Mahalanobis distance, or influence health percentage or alarm state.
- **External Volume Mount & Role-Aware Playlists:** To support streaming all 32 bearings without bloating Docker image layers, all 32 recordings (`N09_M07_F10` condition 1) are exported into `docker/data/` alongside `manifest.json`. The runner script mounts this directory read-only (`-v "$ProjectRoot/docker/data:/app/docker/data:ro"`), allowing dynamic selection of `--playlist test` (default, 16 unseen test bearings), `val` (3 validation bearings), `train` (13 training bearings), or `all` (32 bearings). Per-playlist detection summaries are recorded in `results/demo/playlist_summary.csv`.


1. **Operating Condition Scope:**
   The benchmark evaluated 25 recordings from a single operating condition (`N09_M07_F10`). Signal properties under other speed/torque settings may affect specific branch or computational timings slightly.
2. **Memory Measurement Composition:**
   Peak memory reported by cgroups includes the full Python 3.12 interpreter runtime, dynamically loaded C-extension shared libraries, and the in-memory `.npy` data buffers.
3. **Absence of Jitter and I/O Modeling:**
   The load check evaluates numerical compute throughput only; it does not account for operating system scheduling latency, hardware interrupt preemption jitter, or sensor ADC/bus/DMA transfer bottlenecks.
4. **Host Architecture (x86_64, WSL2):**
   The Docker container executes on an x86 host via WSL2 with AVX/FPU hardware acceleration. Real microcontroller deployments (e.g. ARM Cortex-M4/M7, RISC-V) lack these high-frequency superscalar pipelines.
5. **`--cpus` vs CPU Clock Speed:**
   The Docker `--cpus=1` flag limits CFS (Completely Fair Scheduler) quota time (i.e. percentage of CPU time allotted over a period), **not** the underlying CPU clock speed. Single-window execution still runs at host clock speed.
6. **Single Channel Vibration:**
   This benchmark exclusively measures the vibration pipeline (`vibration_1`). Phase current and mechanical channels are not included in this deployed artifact.
7. **Desktop Timing, Not Edge Validation:**
   All measured numbers reflect desktop emulation on Windows 11 / WSL2. Physical embedded deployment validation requires on-device hardware measurement.
