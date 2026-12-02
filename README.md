<div align="center">

# ⚡ Edge AI Motor Bearing Anomaly Detection & PLC Monitor

**Real-time, pure-NumPy vibration anomaly detection on industrial motor drives with Modbus TCP PLC integration, Docker resource emulation, and a live Streamlit operator dashboard.**

[![Python 3.12+](https://img.shields.io/badge/Python-3.12%20%7C%203.13-3776AB?style=for-the-badge&logo=python&logoColor=white)](requirements.txt)
[![Inference Engine](https://img.shields.io/badge/Edge%20Runtime-Pure%20NumPy%20(4.31%20KB)-013243?style=for-the-badge&logo=numpy&logoColor=white)](src/inference/edge_engine.py)
[![P2 AUROC](https://img.shields.io/badge/P2%20AUROC-0.891%20(v1)%20%7C%200.901%20(v2--C4)-10B981?style=for-the-badge)](#benchmark-results)
[![Modbus TCP](https://img.shields.io/badge/PLC%20Fieldbus-Modbus%20TCP%20(HR0--HR8)-F59E0B?style=for-the-badge)](#modbus-tcp-register-map)
[![Docker Ready](https://img.shields.io/badge/Docker-1%20CPU%20%7C%20512%20MB-2496ED?style=for-the-badge&logo=docker&logoColor=white)](docker/Dockerfile)
[![Pytest Suite](https://img.shields.io/badge/Tests-124%20Collected-6366F1?style=for-the-badge&logo=pytest&logoColor=white)](#verification--test-suite)

[Architecture](#system-architecture) •
[Quick Start](#quick-start-live-3-terminal-demo) •
[Docker Emulation](#docker-resource-limited-emulation) •
[Benchmark Results](#benchmark-results) •
[Modbus Map](#modbus-tcp-register-map) •
[Scientific Findings](#scientific-findings--data-audits) •
[Docs](#documentation--repository-map)

</div>

---

> [!IMPORTANT]
> **Operational & Validation Boundaries**
> - **Scope:** Unsupervised **anomaly detection only** (`NORMAL` / `WARNING` / `ALARM`). Specific fault modes (inner race, outer race, ball, or cage) are **not** classified.
> - **Modality Isolation:** Anomaly scoring (`EdgeEngine` / `EdgeEngineV2`) uses **only 64 kHz vibration** (`vibration_1`). Stator phase currents (`phase_current_1`, `phase_current_2`) and bearing temperature are streamed in lock-step strictly as PLC/dashboard context signals and never affect scores or alarms.
> - **Environment:** Latency and resource numbers are measured under **Windows desktop emulation (1-core affinity) and Docker on Windows/WSL2 (x86)** — `--cpus=1` limits CFS quota time, not clock speed. Physical embedded MCU/PLC hardware has not been tested.

---

## 🎯 Why This Project?

Rolling-element bearing failures account for over **40% of induction motor breakdowns**. Traditional cloud-based Condition-Based Maintenance (CBM) struggles to stream 64 kHz raw vibration (`~250 KB/s` per sensor) across air-gapped factory networks, while many published ML studies suffer from **window-level data leakage** and break on unseen real-world bearings.

This project solves both problems end-to-end:

| Capability | Design Choice in This Repo | Measured Result |
|---|---|---|
| **Zero-Leakage Splitting** | Bearing-level **P1 (3-fold grouped CV)** & **P2 (healthy + artificial → real fatigue holdout)** | Evaluated on **16 untouched P2 test bearings** (`K005`, `K006`, 14 real damage) |
| **Edge-Minimal Runtime** | Pure **NumPy + stdlib** (`StreamingWindower` + 13 features + pre-inverted Ledoit-Wolf matrix) | **4.31 KB** model artifact · **438.73 KB** peak window RAM (`tracemalloc`) |
| **Sub-2ms Window Latency** | 16,000-sample (`0.25 s`) windows scored via single vector-matrix product (~464k FLOPs) | **1.13 ms** mean native (1-core) · **0.92 ms** mean in Docker (`~253×` real-time) |
| **Industrial PLC Loop** | `pymodbus` TCP server (`50 ms` scan loop), debounced alarm FSM, maintenance coil latch | `HR0`–`HR8` + `Coil 0` (Alarm) + `Coil 1` (Maintenance ≥ 2.0 s stream time) |
| **Live Operator UI** | Decoupled [Streamlit dashboard](src/dashboard/app.py) reading `live.csv` + live Modbus registers | Interactive score timeline, debounced state strip, context currents & PLC tags |

---

## 🏗️ System Architecture

```mermaid
flowchart LR
    subgraph Stream["1. High-Rate & Context Stream (Lock-Step)"]
        VIB["vibration_1 (64 kHz)<br/>1,600-sample chunks"]
        CUR["phase_current_1 & _2 (64 kHz)<br/>+ temp (1 Hz stepped)"]
    end

    subgraph Edge["2. Pure-NumPy EdgeEngine (16,000 samples / 0.25 s)"]
        SW["StreamingWindower<br/>Exact FIFO Match"] --> FE["13 Features<br/>5 Time + 8 FFT Bands"]
        FE --> MD["Ledoit-Wolf Mahalanobis<br/>Distance Score D_M"]
        MD --> FSM["Debounced FSM<br/>3-win Alarm / 3-win Recovery"]
    end

    subgraph Context["Context Path (No Scoring Impact)"]
        CTX["window_current_stats()<br/>temp_for_window()"]
    end

    subgraph Outputs["3. Industrial Automation & Visualization"]
        PLC["Modbus TCP PLC Server<br/>127.0.0.1:5020<br/>HR0-HR8 · Coil 0 & 1"]
        CSV["results/demo/live.csv<br/>+ playlist_summary.csv"]
        UI["Streamlit Dashboard<br/>http://localhost:8501"]
    end

    VIB --> SW
    CUR --> CTX
    FSM -->|"Scores, Health %, Alarm"| PLC
    FSM --> CSV
    CTX -->|"HR6, HR7, HR8 (Display Only)"| PLC
    CTX --> CSV
    CSV --> UI
    PLC <-->|"Live Register Poll"| UI
```

### Debounced Alarm & PLC Latch State Machine

```mermaid
stateDiagram-v2
    [*] --> NORMAL: Init (HR4 = 0, Coil 0 = 0, Coil 1 = 0)

    NORMAL --> WARNING: "score > threshold (1-2 windows) -> HR4 = 1"
    WARNING --> NORMAL: "score <= threshold (3 consecutive windows) -> HR4 = 0"
    WARNING --> ALARM: "score > threshold (3 consecutive windows) -> HR4 = 2, Coil 0 = 1"

    ALARM --> ALARM: "stream ALARM duration >= 2.0 s (8 windows) -> Coil 1 = 1 (Maint Req)"
    ALARM --> NORMAL: "score <= threshold (3 consecutive windows) -> HR4 = 0, Coil 0 = 0, Coil 1 = 0"
```

<details>
<summary><b>🔬 Click to expand: 13-Feature Vector, Math Pipeline & Memory Budget</b></summary>

Every non-overlapping `16,000`-sample window (`0.25 s` at nominal `64,000 Hz`) passes through [`src/data/preprocess.py`](src/data/preprocess.py) and [`src/inference/edge_engine.py`](src/inference/edge_engine.py) with **zero `scipy`, `sklearn`, `pandas`, or `torch` dependencies** at inference time:

1. **5 Time-Domain Statistics:**
   - `vibration_1__rms` — Root Mean Square energy
   - `vibration_1__peak_to_peak` — Dynamic range $\max(x) - \min(x)$
   - `vibration_1__crest_factor` — Peak amplitude ratio $\max(|x|) / (\text{RMS} + 10^{-12})$
   - `vibration_1__skewness` — 3rd standardized moment
   - `vibration_1__kurtosis` — Excess kurtosis ($\mu_4/\sigma^4 - 3$)
2. **8 Frequency-Domain Log Sub-Bands (`band_0` … `band_7`):**
   - One-sided real FFT magnitudes (`np.fft.rfft`) summed across 8 log-spaced frequency bins spanning $0 \dots 32,000\text{ Hz}$, normalized by window length, transformed via $\log_{10}(E_b + 10^{-12})$.
3. **Standardization & Pre-Inverted Ledoit-Wolf Mahalanobis Distance:**
   $$z = \frac{x - \bar{x}}{\sigma}, \qquad D_M(z) = \sqrt{(z - \mu)^T P (z - \mu)}$$
   where precision matrix $P = (\Sigma^*)^{-1}$ (`13 × 13 float64`) is exported offline so runtime inference requires **zero matrix inversion**.
4. **Health Percentage Mapping:**
   $$\text{Health \%} = \text{clip}\!\left(100 \times \left(1 - \frac{D_M}{2 \cdot \tau}\right),\; 0,\; 100\right)$$
   (`100%` at score 0, `50%` at threshold $\tau$, `0%` at $2\tau$).

| Resource Metric | Measured Value | Notes ([`docs/edge_budget.md`](docs/edge_budget.md)) |
|---|---|---|
| Artifact Size on Disk | **4,418 bytes (4.31 KB)** | `anomaly_vib_v1.npz` (`3,406 B`) + `.json` (`1,012 B`) |
| Raw Numerical Weights | **1,685 bytes (~1.65 KB)** | `center`, `precision` (13×13), `scaler_mean`, `scaler_scale`, mask, threshold |
| Peak Working Memory | **449,260 bytes (438.73 KB)** | Measured via `tracemalloc` during `_score_raw_window` |
| Operations per Window | **~464,368 FLOPs** | `~1.86 MFLOPs/s` sustained across 4 windows/sec |

</details>

---

## 🚀 Quick Start: Live 3-Terminal Demo

### Prerequisites

```powershell
# Clone repository and install dependencies
git clone <your-repo-url>
cd Motor-Anomaly-Detection
pip install -r requirements.txt
```

> [!NOTE]
> **Dataset Requirement for `.mat` Replay:** The raw Paderborn University `.mat` recordings are excluded from git (`data/` in [`.gitignore`](.gitignore)). Use `python download_padernborn.py` / `src/data/` scripts to populate `data/`, **or** use the pre-exported `.npy` recordings in `docker/data/` (if generated via `docker/export_recordings.py`). Unit tests, model inspection, and figure scripts run directly without modifying any frozen models.

Open **three PowerShell terminals** in the project root and launch in order:

#### 1️⃣ Terminal 1 — Industrial PLC Simulator (Modbus TCP Server)
```powershell
python src/plc/plc_simulator.py --host 127.0.0.1 --port 5020
```
*Runs a 50 ms (~20 Hz) Modbus scan loop, increments cyclic heartbeat `HR0`, monitors `HR4 == 2`, latches Maintenance Coil `Coil 1` after ≥ 2.0 s stream alarm, and logs events to `results/demo/plc_events.log`.*

#### 2️⃣ Terminal 2 — Edge Streaming Engine (`EdgeEngine` Demo Runner)
```powershell
# Streams all 16 unseen P2 test bearings (healthy K005, K006 first, then 14 real-damage bearings) at 4x speed
python src/inference/run_edge_demo.py --playlist test --speed 4 --loop
```

#### 3️⃣ Terminal 3 — Real-Time Streamlit Dashboard
```powershell
streamlit run src/dashboard/app.py
```
*Open **http://localhost:8501** to view the live health gauge, debounced alarm state strip, Altair anomaly score timeline, live PLC holding registers (`HR0`–`HR8`), and lock-step context signals.*

<details>
<summary><b>🎛️ Click to expand: All CLI Modes, Playlists & Operating Condition Filters</b></summary>

`src/inference/run_edge_demo.py` and `docker/edge_runner.py` support role-aware P2 playback and filtering ([`docs/demo.md`](docs/demo.md)):

| Flag / Option | Behavior |
|---|---|
| `--playlist test` *(default)* | Streams all **16 unseen P2 test bearings** (`K005`, `K006`, then 14 real-damage bearings) |
| `--playlist allrec` / `--all-recordings` | Multi-condition playback across every exported recording sorted strictly by `role` → `group` → `bearing` → `condition` → `repeat` |
| `--conditions N09_M07_F10,N15_M07_F10` | Filter playback to specific operating condition codes |
| `--role {test,val,train,all}` | Filter recordings by P2 split role |
| `--playlist val` / `train` / `all` | Stream 3 validation (`K004`, `KA03`, `KI08`), 13 training, or all 32 bearings |
| `--playlist playlist` / `test16` | Legacy 5-bearing (`K005→KA04→KB23→K006→KA16`) or 7-bearing test sequence |
| `--bearing KA04` / `--file <path>` | Replay all recordings of a single bearing or a single `.mat` file |
| `--speed 4` / `--speed 1` / `--speed 0` | `4×` accelerated, `1×` real-time pacing, or `0` unthrottled execution |
| `--no-plc` / `--allow-failures` | Run headless CSV telemetry without Modbus socket or without aborting on bad files |

Output telemetry written to `results/demo/`:
- `live.csv` — 19 columns: `timestamp, bearing, recording, window_index, anomaly_score, threshold, health_pct, alarm_state, latency_us, note, rms_i1, rms_i2, p2p_i1, p2p_i2, temp, group, p2_role, role_note, condition`
- `playlist_summary.csv` & `allrec_run_summary.json` & `run_info.json`

</details>

---

## 🐳 Docker Resource-Limited Emulation

Run the edge inference runner inside a constrained container (**1 CPU core, 512 MB RAM**) based on `python:3.12-slim` with only `numpy`, `psutil`, and `pymodbus==3.7.4` ([`docker/Dockerfile`](docker/Dockerfile)) while keeping the PLC simulator and dashboard on the host:

```powershell
# Terminal 1 (Host PLC listening on all interfaces for container bridge access)
python src/plc/plc_simulator.py --host 0.0.0.0 --port 5020

# Terminal 2 (Builds `motor-edge-runner` and mounts results/demo/ + docker/data/)
.\docker\run_edge_container.ps1 -Speed 4 -Playlist "test" -Loop

# Multi-condition container playback example:
.\docker\run_edge_container.ps1 -Speed 4 -Playlist "allrec"

# Terminal 3 (Host Dashboard)
streamlit run src/dashboard/app.py
```

<details>
<summary><b>📦 Click to expand: Container Benchmark & Hypothetical Slowdown Headroom (253× Real-Time)</b></summary>

Measured in [`results/metrics/docker_benchmark.json`](results/metrics/docker_benchmark.json) over 25 `N09_M07_F10` recordings (`399` windows, `100.2039 s` stream duration):
- **Host vs. Container Bit-Parity Verification:** Max absolute window score difference across verified `.mat`/`.npy` recordings = **`0.00e+00`** (PASS).
- **Container Footprint (`--cpus=1 --memory=512m --network none`):** Exit code `0`, `OOMKilled=false`, Peak cgroup memory = **`22.20 MB`**, Total compute = **`0.3960 s`** (RTF = **`0.003952`**, ~**`253×`** real-time).

| Scenario (`--cpus=1 --memory=512m`) | Mean Latency | Mean CPU Budget (`250 ms`) | p99 Latency | Max Latency | `250 ms` Deadline Holds? |
|---|---:|---:|---:|---:|:---:|
| **Measured Desktop/WSL2 Container (1×)** | 0.92 ms | 0.37% | 1.55 ms | 2.48 ms | ✅ **YES** |
| **Hypothetical 5× slower core** | 4.58 ms | 1.83% | 7.75 ms | 12.38 ms | ✅ **YES** |
| **Hypothetical 10× slower core** | 9.16 ms | 3.66% | 15.51 ms | 24.76 ms | ✅ **YES** |
| **Hypothetical 20× slower core** | 18.32 ms | 7.33% | 31.02 ms | 49.51 ms | ✅ **YES** |

*(Native single-core pinned Windows desktop benchmark via `python src/inference/benchmark_engine.py --recordings 24`: **1,132.1 µs** mean latency, **1,616.3 µs** p95, **1,909.1 µs** p99, RTF = **0.007509**; [`results/metrics/engine_benchmark.json`](results/metrics/engine_benchmark.json)).*

</details>

---

## 📊 Benchmark Results

All evaluations use strictly **bearing-grouped, zero-leakage splits** ([`docs/experiment_protocol.md`](docs/experiment_protocol.md)) on the **Paderborn University Bearing Dataset** (32 bearings, 4 operating conditions, 2,559 usable recordings).

### 1. Protocol P1 & P2 Baseline Comparison (`v1`, First-15 Windows per Recording)

Models are fitted **strictly on healthy training windows**; decision thresholds are locked to the **95th percentile (`Q95`)** of unseen healthy validation windows (`K004` in P2, `τ = 18.9500`).

| Protocol | Modality | Detector | AUROC (All) | AUROC (Real Fatigue) | Healthy Test FAR | Real Recall (Window) |
|:---|:---|:---|---:|---:|---:|---:|
| **P1 (3-Fold CV)** | `vibration` | **Mahalanobis (LW)** | `0.855 ± 0.031` | **`0.918 ± 0.064`** | `0.217 ± 0.292` | `0.781 ± 0.233` |
| **P1 (3-Fold CV)** | `vibration` | Isolation Forest | `0.671 ± 0.036` | `0.720 ± 0.074` | `0.341 ± 0.409` | `0.529 ± 0.392` |
| **P1 (3-Fold CV)** | `current` | Mahalanobis (LW) | `0.338 ± 0.089` | `0.412 ± 0.093` | `0.393 ± 0.258` | `0.349 ± 0.276` |
| **P1 (3-Fold CV)** | `fusion` | Mahalanobis (LW) | `0.732 ± 0.051` | `0.834 ± 0.077` | `0.353 ± 0.303` | `0.713 ± 0.392` |
| **P2 Holdout (`v1`)** | **`vibration`** | **Mahalanobis (LW)** | **`0.891`** | **`0.891`** | **`0.0004`** | `0.488` (**7/14** bearings) |
| **P2 Holdout (`v1`)** | `current` | Mahalanobis (LW) | `0.303` | `0.303` | `0.0071` | `0.002` |
| **P2 Holdout (`v1`)** | `fusion` | Mahalanobis (LW) | `0.773` | `0.773` | `0.0004` | `0.243` |

### 2. Model `v2` (Candidate `C4`: Speed-Stratified Centering + Condition Thresholds)

Pre-registered in [`docs/prereg_improvement_v2.md`](docs/prereg_improvement_v2.md) and deployed in [`src/inference/edge_engine_v2.py`](src/inference/edge_engine_v2.py) / [`results/models/anomaly_vib_v2.json`](results/models/anomaly_vib_v2.json), `v2-C4` separates `900 rpm` (`N09`) and `1500 rpm` (`N15`) healthy centering and applies `K004`-calibrated per-condition thresholds:

| Model Version | P2 AUROC (95% Bootstrap CI) | Healthy Test FAR (`K005` / `K006`) | Real Bearings Detected (≥50% full windows) | Real Window Recall |
|:---|---:|---:|---:|---:|
| **Baseline `v1`** (`anomaly_vib_v1`) | `0.8912` `[0.6605, 1.0000]` | `0.0008` / `0.0000` (`1 / 2,400`) | **7 / 14** | `48.79%` (`8,196 / 16,800`) |
| **Improved `v2-C4`** (`anomaly_vib_v2`) | **`0.9009`** `[0.6979, 1.0000]` | **`0.0000` / `0.0000`** (`0 / 2,400`) | **9 / 14** *(Wilson CI `[0.388, 0.837]`)* | **`61.55%`** (`10,340 / 16,800`) |

*(Note: Pre-registered candidate `C3` — envelope BPFO/BPFI harmonics — was **not** implemented or evaluated, and is documented as such in [`docs/prereg_improvement_v2.md`](docs/prereg_improvement_v2.md).)*

<details>
<summary><b>📋 Click to expand: Full 16-Bearing P2 Full-Length Breakdown (`v1` vs `v2-C4`, ~80 Recordings Each)</b></summary>

Source: [`results/metrics/improvement_v2_full_length.csv`](results/metrics/improvement_v2_full_length.csv) (every bearing runs all ~1,277–1,287 full-length windows across 4 operating conditions):

| Bearing | Group | Windows | `v1` Flagged | `v1` Detected | `v2-C4` Flagged | `v2-C4` Detected | `C4` @ `N09_M07_F10` | `C4` @ `N15_M07_F10` | `C4` @ `N15_M01_F10` | `C4` @ `N15_M07_F04` |
|:---|:---|---:|---:|:---:|---:|:---:|---:|---:|---:|---:|
| `K005` | healthy | 1280 | `0.0008` | ❌ False | `0.0000` | ❌ False | `0.0000` | `0.0000` | `0.0000` | `0.0000` |
| `K006` | healthy | 1280 | `0.0000` | ❌ False | `0.0000` | ❌ False | `0.0000` | `0.0000` | `0.0000` | `0.0000` |
| `KA04` | real | 1279 | `1.0000` | ✅ True | `1.0000` | ✅ True | `1.0000` | `1.0000` | `1.0000` | `1.0000` |
| `KA15` | real | 1278 | `0.1557` | ❌ False | `0.0462` | ❌ False | `0.0784` | `0.0157` | `0.0909` | `0.0000` |
| `KA16` | real | 1279 | `0.9992` | ✅ True | `1.0000` | ✅ True | `1.0000` | `1.0000` | `1.0000` | `1.0000` |
| `KA22` | real | 1278 | `0.2504` | ❌ False | **`0.5869`** | ✅ **True** | `1.0000` | `0.7134` | `0.6281` | `0.0000` |
| `KA30` | real | 1280 | `0.0000` | ❌ False | `0.0000` | ❌ False | `0.0000` | `0.0000` | `0.0000` | `0.0000` |
| `KB23` | real | 1277 | `1.0000` | ✅ True | `0.9773` | ✅ True | `0.9088` | `1.0000` | `1.0000` | `1.0000` |
| `KB24` | real | 1280 | `1.0000` | ✅ True | `1.0000` | ✅ True | `1.0000` | `1.0000` | `1.0000` | `1.0000` |
| `KB27` | real | 1281 | `0.0109` | ❌ False | `0.1030` | ❌ False | `0.0000` | `0.1567` | `0.2539` | `0.0000` |
| `KI04` | real | 1280 | `0.0000` | ❌ False | `0.0117` | ❌ False | `0.0000` | `0.0000` | `0.0469` | `0.0000` |
| `KI14` | real | 1282 | `0.2496` | ❌ False | **`0.9680`** | ✅ **True** | `0.8719` | `1.0000` | `1.0000` | `1.0000` |
| `KI16` | real | 1287 | `0.6845` | ✅ True | `0.7296` | ✅ True | `0.1094` | `1.0000` | `1.0000` | `0.8043` |
| `KI17` | real | 1283 | `0.8106` | ✅ True | `0.9525` | ✅ True | `0.8131` | `1.0000` | `1.0000` | `0.9969` |
| `KI18` | real | 1278 | `0.6753` | ✅ True | `0.7731` | ✅ True | `0.2094` | `0.8844` | `1.0000` | `1.0000` |
| `KI21` | real | 1279 | `0.0000` | ❌ False | `0.4707` | ❌ False | `0.0000` | `0.9310` | `0.9156` | `0.0375` |

</details>

---

## 🔌 Modbus TCP Register Map

Implemented in [`src/plc/plc_simulator.py`](src/plc/plc_simulator.py) on `127.0.0.1:5020` (or `0.0.0.0:5020` for container bridge access):

| Address | Tag / Name | Scaling & Range | Role in System |
|:---|:---|:---|:---|
| **`HR0`** | Heartbeat | `0 … 65535` cyclic counter (`50 ms` cycle) | Watchdog incremented by PLC internal scan loop (~20 Hz) |
| **`HR1`** | Window Counter | `window_index % 65536` | Synchronizes edge window index with PLC scans |
| **`HR2`** | Health Percentage | `health_pct × 10` (`0 … 1000`) | Asset health (`500` = `50.0%` at decision threshold) |
| **`HR3`** | Anomaly Score | `anomaly_score × 100` (`0 … 65535`) | Regularized Mahalanobis distance $D_M$ |
| **`HR4`** | Alarm State | `0` = NORMAL, `1` = WARNING, `2` = ALARM | Output of 3-window debounced finite state machine |
| **`HR5`** | Inference Latency | Microseconds (`µs`, `0 … 65535`) | Per-window `_score_raw_window()` compute time |
| **`HR6`** | Phase-Current RMS (I1) | `rms_i1 × 1000` (`0 … 65535`) | **Context only** — does not affect anomaly scoring |
| **`HR7`** | Bearing Temperature | `temp × 10` (`0` if `NaN`) | **Context only** — 1 Hz channel (units unstated in MAT file) |
| **`HR8`** | Role Code | `0` = test, `1` = val, `2` = train | P2 split metadata tag (does not affect anomaly scoring) |
| **`Coil 0`** | Alarm Bit | Boolean (`0` / `1`) | Asserted whenever `HR4 == 2` |
| **`Coil 1`** | Maintenance Request | Boolean (`0` / `1`) | Latched if `HR4 == 2` persists for ≥ `2.0 s` stream time (`8` windows); cleared when `HR4 == 0` |

---

## 🧪 Scientific Findings & Data Audits

<details>
<summary><b>🔎 Click to expand: Critical Physical & Methodological Discoveries in the Paderborn Dataset</b></summary>

1. **Irregular `.mat` Time Axes (~11% of Recordings) ([`src/diagnose_fs.py`](src/diagnose_fs.py)):**
   Computing $f_s = (N-1)/(t_{\text{end}}-t_{\text{start}})$ from `.mat` time vector `X[1]` produces apparent rates from `63,999 Hz` to `72,962 Hz`. Spectral verification of the 4-pole motor current electrical supply peak across 24 extreme files proved exact synchronous peaks at **`60.00 Hz`** (900 rpm) and **`100.00 Hz`** (1500 rpm) — **0.00 Hz spread** — only when using **nominal `64,000 Hz`**. All preprocessing strictly uses `64,000 Hz`.
2. **Why MCSA Fails on Localized Bearing Spalls (`AUROC 0.303`):**
   General stator current FFT energy is dominated by load torque and supply harmonics, drowning out subtle radial-impact sidebands from early raceway pitting (`fusion` also degrades holdout AUROC from `0.891` down to `0.773`).
3. **Healthy Bearing `K002` Test-Bench Drift ([`docs/healthy_variability.md`](docs/healthy_variability.md), [`docs/k002_sensitivity.md`](docs/k002_sensitivity.md)):**
   `K002` was recorded 6 months earlier (March 25, 2015, 65 min preheating at 50.5°C) than `K001`/`K003`–`K006` (Sept–Oct 2015), causing elevated healthy distance under `N09_M07_F10`. Including `K002` in `K001`–`K003` naturally accommodates bench drift, yielding `0.04%` healthy FAR in P2.
4. **Multi-Component Real Damage (`IR + OR`) ([`src/data/extract_damage_info.py`](src/data/extract_damage_info.py)):**
   Although filenames use `KI` (inner race) or `KA` (outer race), parsing raw German documentation showed real run-to-failure bearings `KI04` and `KI14` developed **compound damage on both rings (`IR+OR`)**.
5. **Exact Duplicate Check & Corrupted File Audit ([`docs/data_quality.md`](docs/data_quality.md)):**
   - `N15_M01_F10_KA08_2.mat` is un-loadable by SciPy at source and excluded via [`configs/excluded_files.txt`](configs/excluded_files.txt) (2,559 usable recordings).
   - Full-array `np.array_equal` verification found **5 bit-for-bit identical recording pairs** strictly within bearing `KA04` (reducing unique `KA04` recordings from `80` to `76`), with zero cross-bearing leakage.

</details>

---

## ✅ Verification & Test Suite

The repository includes **124 pytest tests** covering data indexing, nominal 64 kHz preprocessing parity, zero-leakage P1/P2 splits, `EdgeEngine` & `EdgeEngineV2` math equivalence, Modbus TCP registers (`HR0`–`HR8`, Coils `0`–`1`), and Streamlit dashboard rendering:

```powershell
# Run full automated test suite
pytest tests -q

# Run Streamlit dashboard smoke & layout safety tests without blocking refresh loops
$env:EDGE_DASH_NO_REFRESH = "1"
$env:EDGE_DASH_NO_PLC = "1"
pytest tests/test_dashboard_smoke.py -v
```

<details>
<summary><b>🧪 Click to expand: Test Module Breakdown (9 Test Files)</b></summary>

| Test File | Verification Scope |
|---|---|
| [`tests/test_index.py`](tests/test_index.py) | Paderborn file indexing, group/condition metadata, excluded file handling |
| [`tests/test_preprocessing.py`](tests/test_preprocessing.py) | `StreamingWindower` vs `window_signal` sample parity & 13-feature extraction |
| [`tests/test_data_splits.py`](tests/test_data_splits.py) | Strict bearing-level isolation across P1 CV folds and P2 holdout |
| [`tests/test_baseline_anomaly.py`](tests/test_baseline_anomaly.py) | Healthy-only scaling, Ledoit-Wolf Mahalanobis scoring & Q95 calibration |
| [`tests/test_edge_engine.py`](tests/test_edge_engine.py) | Pure-NumPy `EdgeEngine` v1 score equivalence & 3-window debounce FSM |
| [`tests/test_edge_engine_v2.py`](tests/test_edge_engine_v2.py) | `EdgeEngineV2` (`C4`) speed centering, condition thresholds & full-length parity |
| [`tests/test_context_signals.py`](tests/test_context_signals.py) | Lock-step phase current RMS/P2P, 1 Hz floor temp mapping & decision isolation |
| [`tests/test_plc_and_demo.py`](tests/test_plc_and_demo.py) | Live Modbus TCP `HR0`–`HR8`, Coil 0/1 latches, wildcard binding & demo CSV output |
| [`tests/test_dashboard_smoke.py`](tests/test_dashboard_smoke.py) | Streamlit UI KPI cards, HTML no-codeblock regression, `run_info.json` mode checks |

</details>

---

## 📁 Documentation & Repository Map

<details>
<summary><b>🗂️ Click to expand: Complete Project Tree & Technical Docs</b></summary>

```text
Motor-Anomaly-Detection/
├── configs/                        # Dataset paths, excluded files, training & evaluation YAML
├── docker/
│   ├── Dockerfile                  # python:3.12-slim edge container (numpy, psutil, pymodbus)
│   ├── edge_runner.py              # Containerized multi-playlist runner + lock-step context + Modbus
│   ├── container_replay.py         # Standalone 25-recording container CPU/RAM benchmark
│   ├── run_edge_container.ps1      # One-command Windows PowerShell container builder & launcher
│   └── verify_container_scores.py  # Window-by-window host vs. container numerical parity check
├── docs/
│   ├── demo.md                     # Detailed 3-terminal demo & Docker instructions
│   ├── edge_budget.md              # FLOPs breakdown & tracemalloc SRAM footprint analysis
│   ├── edge_emulation.md           # Docker CPU/memory measurements & slowdown headroom table
│   ├── experiment_protocol.md      # Leakage-resistant P1 & P2 split protocol specification
│   ├── data_quality.md             # Fs discovery, KA04 bit-identical pairs & dataset audit
│   ├── healthy_variability.md      # K002 test-bench drift root-cause analysis
│   ├── k002_sensitivity.md         # Leave-one-healthy-out sensitivity check
│   ├── improvement_diagnosis.md    # Speed-shift diagnosis driving v2 design
│   ├── prereg_improvement_v2.md    # Pre-registration of C1–C4 candidates & C3 status
│   ├── prereg_improvement_v3.md    # Two-regime speed-only v3 specification
│   └── project_overview_ieee.md    # Technical research summary
├── results/
│   ├── models/                     # Exported lightweight JSON + NPZ artifacts (v1: 4.31 KB, v2)
│   ├── metrics/                    # JSON & CSV evaluation logs, bootstrap CIs & benchmarks
│   └── demo/                       # Live CSV streams, playlist summaries & PLC event logs
├── src/
│   ├── data/                       # Dataset download, index builder, loader, splitters & preprocessing
│   ├── training/                   # Baseline Mahalanobis/iForest trainers & v2 speed-stratified trainer
│   ├── models/                     # Model serialization & export utilities (v1 & v2)
│   ├── evaluation/                 # Bootstrap CIs, P2 full-length eval, duplicate checks & figure scripts
│   ├── inference/                  # EdgeEngine, EdgeEngineV2, context signals, benchmark & demo runner
│   ├── plc/                        # Modbus TCP PLC simulator & client (HR0–HR8, Coil 0–1)
│   ├── stream/                     # Sample-accurate signal streaming replay utility
│   └── dashboard/                  # Dark-themed live Streamlit HMI & modular components
└── tests/                          # 124 automated pytest tests across all modules
```

</details>

---

<div align="center">

**Built for verifiable, leakage-free industrial edge condition monitoring.**  
*Paderborn University Bearing Benchmark • Pure-NumPy Edge Inference • Modbus TCP PLC • Streamlit UI*

</div>
