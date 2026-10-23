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
python src/inference/run_edge_demo.py --playlist --speed 4 --loop
```

*Options and Defaults:*
- `--playlist`: Cycles through representative bearings: Healthy `K005` → Real Damage `KA04` → Real Damage `KB23` → Healthy `K006` → Real Damage `KA16`.
- `--test16`: Cycles through all **test-split bearings only** (never used in training): `K005 → KA04 → KB23 → KB24 → KA16 → KI04 → K006`. Each window is tagged `"test bearing, never used in training"` in the `note` column of `live.csv` and visible in the dashboard table.
- `--speed 4`: 4x accelerated replay (use `--speed 1` for 1x real-time pacing, or `--speed 0` for unthrottled execution).
- `--bearing <BEARING_ID>`: Stream all recordings for a single bearing (e.g. `--bearing KA04`).
- `--file <PATH>`: Stream a specific `.mat` recording file.
- `--plc-host 127.0.0.1` and `--plc-port 5020`: Target PLC address.
- `--no-plc`: Run inference and CSV logging without connecting to Modbus PLC.

---

### Terminal 3: Real-Time Streamlit Dashboard
Launches the browser dashboard with health percentage gauge, debounced alarm status badge, live anomaly score timeline with threshold line, and real-time PLC Modbus register table.

```powershell
cd "D:\New folder\NEW PRJ_109\Motor-Anomaly-Detection"
streamlit run src/dashboard/app.py
```
*Open [http://localhost:8501](http://localhost:8501) in your browser.*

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

Run the complete test suite (51 unit and integration tests across data indexing, preprocessing, model export, pure-NumPy edge engine, PLC Modbus registers, and live demo pipeline):

```powershell
cd "D:\New folder\NEW PRJ_109\Motor-Anomaly-Detection"
pytest tests -v
```

---

## 5. Modbus Register Map Summary

| Modbus Address | Register / Coil | Name | Description / Scaling |
|---|---|---|---|
| `HR0` | Holding Register 0 | Heartbeat | Cyclic 16-bit scan counter incremented on every scan cycle |
| `HR1` | Holding Register 1 | Window Counter | Low 16-bit window index (`window_index % 65536`) |
| `HR2` | Holding Register 2 | Health Condition | Health percentage $\times 10$ ($0 \dots 1000$; 500 = 50% at threshold) |
| `HR3` | Holding Register 3 | Anomaly Score | Mahalanobis score $\times 100$ (clipped to $0 \dots 65535$) |
| `HR4` | Holding Register 4 | Alarm State | `0` = NORMAL, `1` = WARNING, `2` = ALARM |
| `HR5` | Holding Register 5 | Latency | Window processing latency in microseconds |
| `Coil 0` | Coil 0 | Alarm Bit | Asserted when `HR4 == 2` |
| `Coil 1` | Coil 1 | Maintenance Request | Latched if `HR4 == 2` persists for $\ge 2.0$ s of stream time (8 windows); reset on `HR4 == 0` |

---

## 6. Known Limitations

1. **Desktop Emulation Only:** The system has been validated exclusively in a Windows 11 desktop Python environment (with 1-core affinity). No real physical edge hardware (e.g., ARM Cortex-M or embedded Linux microcontrollers) is deployed or claimed.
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

**Terminal 2 – Containerised Edge Runner (builds image on first run, mounts `results/demo/`)**

```powershell
cd "D:\New folder\NEW PRJ_109\Motor-Anomaly-Detection"
.\docker\run_edge_container.ps1 -Speed 4
```

The script:
- Builds `motor-edge-runner` from `docker/Dockerfile` (python:3.12-slim, numpy, psutil, pymodbus==3.7.4).
- Runs the container with `--cpus=1 --memory=512m --network bridge --add-host host.docker.internal:host-gateway`.
- Mounts `results/demo/` into the container so `live.csv` is written directly to the host.
- Streams the playlist K005 → KA04 → KB23 → K006 → KA16 at 4x speed.

To use the **test16 playlist** (all 7 test-split bearings, tagged "test bearing, never used in training" in live.csv):

```powershell
.\docker\run_edge_container.ps1 -Speed 4 -Playlist "test16"
```

> **Note:** KB24 and KA16 must be present in `docker/data/` (run `python docker/export_test16.py` once, then rebuild the image).

**Terminal 3 – Streamlit Dashboard (unchanged from native demo)**

```powershell
cd "D:\New folder\NEW PRJ_109\Motor-Anomaly-Detection"
streamlit run src/dashboard/app.py
```

Open [http://localhost:8501](http://localhost:8501). The dashboard reads `results/demo/live.csv`
and polls the PLC at `127.0.0.1:5020`, both of which are populated by the container run above.

