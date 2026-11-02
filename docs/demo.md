# Edge AI Motor Anomaly Detection Demo Guide

> [!IMPORTANT]
> **Operational Boundary Notice:**
> - **Scope:** Anomaly detection only; fault type is **not** classified.
> - **Environment:** Windows desktop emulation (1-core affinity); **not** real edge hardware. Never claim real edge performance is physically validated.

---

## 1. Quick Start: 3-Terminal Live Interactive Demo

Open three separate PowerShell windows and run the commands in the order shown below.

### Terminal 1: Industrial PLC Simulator (Modbus TCP Server)
Hosts the Modbus TCP server on `127.0.0.1:5020`, executes the internal scan loop (50 ms cycle), advances heartbeat `HR0`, and manages `Coil 0` (Alarm Bit) and `Coil 1` (Maintenance Request based on continuous stream time $\ge 2.0$ s).

```powershell
cd "D:\New folder\NEW PRJ_109\Motor-Anomaly-Detection"
python src/plc/plc_simulator.py --host 127.0.0.1 --port 5020
```
*Events will be logged in real-time to `results/demo/plc_events.log`.*

---

### Terminal 2: Edge Streaming Engine & Demo Runner
Replays 64 kHz vibration signals, extracts 13 features per 16,000-sample window using the pure-NumPy `EdgeEngine`, runs the 3-window debounced state machine, writes tags to the PLC simulator, and appends stream events to `results/demo/live.csv`.

```powershell
cd "D:\New folder\NEW PRJ_109\Motor-Anomaly-Detection"
python src/inference/run_edge_demo.py --playlist test --speed 4 --loop
```

*Playlist Options (Role-Aware):*
- `--playlist test` (**Default**): Streams all 16 P2 test bearings (unseen in model fitting; healthy first: `K005`, `K006`, then 14 real-damage bearings).
- `--playlist allrec` (or `--all-recordings`): Multi-condition dataset playback streaming every exported recording across operating conditions, sorted strictly by role (`test` -> `val` -> `train`), group (`healthy` -> `artificial` -> `real`), bearing (alphabetical), condition (`N09_M07_F10` -> `N15_M07_F10` -> `N15_M01_F10` -> `N15_M07_F04`), and repeat index.
- `--conditions <COND1,COND2>`: Filter recordings by comma-separated conditions (e.g. `--conditions N09_M07_F10,N15_M07_F10`).
- `--role {test,val,train,all}`: Filter recordings by P2 split role.
- `--allow-failures`: Continue execution without non-zero exit if any recordings encounter load or processing errors.
- `--playlist val`: Streams the 3 validation bearings (`K004` healthy, `KA03`, `KI08` artificial damage).
- `--playlist train`: Streams the 13 training-split bearings (`K001`..`K003` healthy, 10 artificial damage).
- `--playlist all`: Streams all 32 bearings across test, validation, and training splits.
- `--playlist playlist`: Legacy 5-bearing playlist (`K005` → `KA04` → `KB23` → `K006` → `KA16`).
- `--playlist test16`: Legacy 7-bearing test playlist.
- `--speed 4`: 4x accelerated replay (use `--speed 1` for 1x real-time pacing, or `--speed 0` for unthrottled execution).
- `--bearing <BEARING_ID>`: Stream all recordings for a single bearing (e.g. `--bearing KA04`).
- `--file <PATH>`: Stream a specific `.mat` recording file.
- `--plc-host 127.0.0.1` and `--plc-port 5020`: Target PLC address.
- `--no-plc`: Run inference and CSV logging without connecting to Modbus PLC.

> [!NOTE]
> **Reporting Rule:** healthy K001 to K003 fitted the model, healthy K004 set the threshold, artificial-damage bearings have train/validation roles but their damaged windows are not used by the deployed model, and performance is reported only for TEST bearings. Upon completion of any playlist pass, a summary table is exported to `results/demo/playlist_summary.csv` and an execution summary is saved to `results/demo/allrec_run_summary.json`.

---

### Terminal 3: Real-Time Streamlit Dashboard
Launches the browser dashboard with health percentage gauge, debounced alarm status badge, live anomaly score timeline with threshold line, real-time PLC Modbus register table (HR0..HR7), and context signals panel.

```powershell
cd "D:\New folder\NEW PRJ_109\Motor-Anomaly-Detection"
streamlit run src/dashboard/app.py
```
*Open [http://localhost:8501](http://localhost:8501) in your browser.*

#### Context Signals Panel & 1 Hz Temperature Assumption
The dashboard includes a dedicated section: **"Context signals for the same window (not used in the anomaly decision)"**:
- **Phase Current RMS Timeline:** Real-time dual-line plot of `rms_i1` and `rms_i2` aligned to the same 0.25 s window indices as the vibration score timeline.
- **Latest Current RMS:** Direct metric cards displaying root-mean-square amplitude for Phase 1 and Phase 2.
- **Bearing Temperature:** Metric card with caption *"units not stated in file; 1 Hz, 4 to 5 samples per recording"*.
- **Operational Boundary:** Phase current and temperature are read from the exact same recording file and exact same sample window as vibration, but are displayed strictly for situational awareness. They do **not** enter the `EdgeEngine`, do not modify the Mahalanobis distance, and have zero influence on health percentage or alarm state.
- **1 Hz Temperature Timing Assumption:** The Paderborn dataset records temperature at nominal 1 Hz (4–5 samples across a 4-second recording). Analysis of the `.mat` channel time axis (`X[XIndex-1].Data`) across 10 diverse bearings and conditions verifies that sample $k$ occurs at $t \approx k$ seconds (worst deviation $< 5$ ms from integer seconds). Therefore, window $w$ at $t = w \times 0.25$ s maps directly to slot $k = \min(\lfloor t \rfloor, N - 1)$.

---

## 2. Fallback Demo: Static Publication Figures

If a live demonstration or web browser is unavailable, render static high-resolution figures:

```powershell
cd "D:\New folder\NEW PRJ_109\Motor-Anomaly-Detection"
python src/evaluation/make_demo_figures.py
```

Generated artifacts:
- `results/figures/anomaly_timelines_demo.png`: Multi-panel streaming anomaly score timeline comparing healthy baseline (`K005`) against real outer/inner race damages (`KA04`, `KB23`) with threshold ($18.95$) and alarm latches.
- `results/figures/p2_bearing_anomaly_detection_rates.png`: Detection rate bar chart across all 16 P2 test split bearings with target 5% false-alarm threshold line.

---

## 3. Emulation Benchmarking (Single-Core Pinned)

To measure inference throughput, per-window latency, process RSS memory, and real-time factor on a single CPU core:

```powershell
cd "D:\New folder\NEW PRJ_109\Motor-Anomaly-Detection"
python src/inference/benchmark_engine.py --recordings 24
```
*Results are exported to `results/metrics/engine_benchmark.json`.*

---

## 4. Test Suite Execution

Run the complete test suite (81 unit and integration tests across data indexing, preprocessing, model export, pure-NumPy edge engine, PLC Modbus registers, multi-condition playback, ordering, and live demo pipeline):

```powershell
cd "D:\New folder\NEW PRJ_109\Motor-Anomaly-Detection"
pytest tests -v
```

---

## 5. Modbus Register Map Summary

| Modbus Address | Register / Coil | Name | Description / Scaling |
|---|---|---|---|
| `HR0` | Holding Register 0 | Heartbeat | Cyclic 16-bit scan counter incremented on every scan cycle (50 ms nominal interval, ~20 Hz) |
| `HR1` | Holding Register 1 | Window Counter | Low 16-bit window index (`window_index % 65536`) |
| `HR2` | Holding Register 2 | Health Condition | Health percentage $\times 10$ ($0 \dots 1000$; 500 = 50% at threshold) |
| `HR3` | Holding Register 3 | Anomaly Score | Mahalanobis score $\times 100$ (clipped to $0 \dots 65535$) |
| `HR4` | Holding Register 4 | Alarm State | `0` = NORMAL, `1` = WARNING, `2` = ALARM |
| `HR5` | Holding Register 5 | Latency | Window processing latency in microseconds |
| `HR6` | Holding Register 6 | Current RMS Phase 1 | Phase 1 RMS $\times 1000$ (clipped to $0 \dots 65535$; context signal only, not used in anomaly decision) |
| `HR7` | Holding Register 7 | Temperature | Bearing temperature $\times 10$ (clipped to $0 \dots 65535$, 0 if NaN; context signal only, not used in anomaly decision; 1 Hz nominal, units not stated in file) |
| `HR8` | Holding Register 8 | Role Code | P2 Split Role: `0` = TEST (unseen), `1` = VALIDATION (seen), `2` = TRAINING (seen) |
| `Coil 0` | Coil 0 | Alarm Bit | Asserted when `HR4 == 2` |
| `Coil 1` | Coil 1 | Maintenance Request | Latched if `HR4 == 2` persists for $\ge 2.0$ s of stream time (8 windows); reset on `HR4 == 0` |

---

## 6. Known Limitations

1. **Desktop Emulation Only:** The system has been tested only in a Windows desktop Python environment (with 1-core affinity). No real physical edge hardware (e.g., ARM Cortex-M or embedded Linux microcontrollers) is deployed or claimed.
2. **Small Healthy Test Cohort:** Due to dataset constraints, the P2 split reserves only 2 healthy bearings (`K005`, `K006`) in the test split, while 3 healthy bearings (`K001`, `K002`, `K003`) are used for training and 1 (`K004`) for validation thresholding.
3. **P2 Real-Damage Detection Rate (7 / 14 Bearings):** Under the realistic P2 evaluation setting (trained only on healthy baseline bearings), the vibration-only Mahalanobis detector reliably detects 7 out of the 14 real-damage bearings (`KA04`, `KA16`, `KB23`, `KB24`, `KI16`, `KI17`, `KI18` reach alarm on $\ge 50\%$ of recordings), while early/subtle fatigue damages (e.g., `KA30`, `KI04`, `KI21`) fall below the healthy-variance threshold in overall vibration power.
4. **Anomaly Detection Only:** The model computes unsupervised statistical distance relative to healthy motor operations; it does not perform fault-type diagnosis or severity classification (outer race, inner race, cage, ball).

---

## 7. Demo with the Engine in the Resource-Limited Container

This section shows how to run the full edge demo entirely inside a Docker container
(1 CPU core, 512 MB RAM) while keeping the native PLC simulator and Streamlit dashboard
on the host unchanged.

> **Note:** Label all timing figures from this setup as
> "Docker on Windows/WSL2, x86, NOT edge hardware; --cpus limits time, not clock speed."

### Prerequisites

- Docker Desktop running (daemon reachable via `docker ps`).
- The project is built and 52 tests pass (`pytest tests -q`).

### Exact 3 Commands

Open three separate PowerShell terminals in the project root.

**Terminal 1 – PLC Simulator (bind to all interfaces so the container can reach it)**

```powershell
cd "D:\New folder\NEW PRJ_109\Motor-Anomaly-Detection"
python src/plc/plc_simulator.py --host 0.0.0.0 --port 5020
```

**Terminal 2 – Containerised Edge Runner (builds image on first run, mounts `results/demo/` and `docker/data/`)**

```powershell
cd "D:\New folder\NEW PRJ_109\Motor-Anomaly-Detection"
.\docker\run_edge_container.ps1 -Speed 4
```

The script:
- Builds `motor-edge-runner` from `docker/Dockerfile` (python:3.12-slim, numpy, psutil, pymodbus==3.7.4).
- Runs the container with `--cpus=1 --memory=512m --network bridge --add-host host.docker.internal:host-gateway`.
- Mounts `results/demo/` into the container so `live.csv` and `playlist_summary.csv` are written directly to the host.
- Mounts `docker/data/` as a read-only volume (`-v "$ProjectRoot\docker\data:/app/docker/data:ro"`), allowing all 32 exported bearings to be streamed without bloating image size.
- Streams the default `test` playlist (all 16 P2 test bearings: healthy first, then real damage) at 4x speed.

To select other playlists:

```powershell
# Stream multi-condition all-recordings sequence (128 exported recordings)
.\docker\run_edge_container.ps1 -Speed 4 -Playlist "allrec"

# Filter by operating conditions and role
docker run --rm --cpus=1 --memory=512m `
  -v "${PWD}\docker\data:/app/docker/data:ro" `
  -v "${PWD}\results\demo:/results/demo" `
  motor-edge-runner `
  python /app/docker/edge_runner.py --playlist allrec --conditions N09_M07_F10,N15_M07_F10 --role test --speed 4

# Stream all 32 bearings
.\docker\run_edge_container.ps1 -Speed 4 -Playlist "all"

# Stream validation bearings
.\docker\run_edge_container.ps1 -Speed 4 -Playlist "val"

# Stream training bearings
.\docker\run_edge_container.ps1 -Speed 4 -Playlist "train"
```

### Exporting Dataset Recordings (`docker/export_recordings.py`)

The exporter writes raw channel arrays to `.npy` files for container or native playback:
```powershell
# Default export: 1 recording per bearing at condition N09_M07_F10 (32 recordings)
python docker/export_recordings.py

# Multi-condition export: 1 recording per condition per bearing (128 recordings)
python docker/export_recordings.py --all-conditions --per-condition 1

# Custom repetitions per condition with safety threshold (> 3 GB requires --force)
python docker/export_recordings.py --all-conditions --per-condition 2 --force
```

**Terminal 3 – Streamlit Dashboard (unchanged from native demo)**

```powershell
cd "D:\New folder\NEW PRJ_109\Motor-Anomaly-Detection"
streamlit run src/dashboard/app.py
```

Open [http://localhost:8501](http://localhost:8501). The dashboard reads `results/demo/live.csv`
and polls the PLC at `127.0.0.1:5020`, both of which are populated by the container run above.

