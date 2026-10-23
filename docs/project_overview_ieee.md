# Edge AI-Powered PLC Anomaly Detection for Motor Drive Systems
## Comprehensive Technical Summary, Implementation Architecture & IEEE Paper Roadmap

---

## 1. Executive Summary & Research Motivation

Modern industrial automation relies on Programmable Logic Controllers (PLCs) and electric motor drives for manufacturing, robotics, and energy infrastructure. Electric motor bearing failures account for over **40% of industrial motor breakdowns**, causing severe machine downtime and high economic costs. Traditional Condition-Based Monitoring (CBM) relies on manual inspections or cloud-based AI that suffers from network latency, bandwidth costs, and privacy vulnerabilities.

This project develops an end-to-end **Edge AI anomaly detection system** tailored for motor drives. High-speed vibration and multi-phase motor stator current telemetry are processed locally on an edge device, extracting lightweight statistical and spectral features in real time without cloud dependency. Training occurs offline on a PC, while edge inference is executed via pure-NumPy streaming windowing (<2 ms latency per 250 ms window, <500 KB peak RAM).

---

## 2. Dataset Architecture: Paderborn University Bearing Benchmark

Experimental validation utilizes the benchmark Paderborn University Bearing Dataset:
* **32 Bearings total**:
  * **6 Healthy baseline bearings** (`K001`–`K006`)
  * **12 Artificial Damage bearings** (`KA01`, `KA03`, `KA05`, `KA06`, `KA07`, `KA08`, `KA09`, `KI01`, `KI03`, `KI05`, `KI07`, `KI08`)
  * **14 Real Fatigue Damage bearings** (`KA04`, `KA15`, `KA16`, `KA22`, `KA30`, `KB23`, `KB24`, `KB27`, `KI04`, `KI14`, `KI16`, `KI17`, `KI18`, `KI21`) produced by accelerated run-to-failure testing.
* **2,559 Usable Recordings**: 80 recordings per bearing across 4 operating conditions (~20 repeats each). One file (`N15_M01_F10_KA08_2.mat`) has an internal SciPy load error and is excluded via `configs/excluded_files.txt`.
* **4 Operating Conditions**:
  1. `N09_M07_F10`: 900 rpm, 0.7 Nm load torque, 1000 N radial force
  2. `N15_M01_F10`: 1500 rpm, 0.1 Nm load torque, 1000 N radial force
  3. `N15_M07_F04`: 1500 rpm, 0.7 Nm load torque, 400 N radial force
  4. `N15_M07_F10`: 1500 rpm, 0.7 Nm load torque, 1000 N radial force

---

## 3. Sensor Modalities & Physical Sampling Rates

Each raw MAT file contains 7 channels across three distinct tiers:
1. **High-Rate Dynamic Channels (Nominal 64,000 Hz)**:
   * `vibration_1`: Piezoelectric accelerometer mounted on the bearing adapter (100 mV/g).
   * `phase_current_1`, `phase_current_2`: Stator phase currents measured via LEM current transformers with 25 kHz 4th-order anti-aliasing Bessel filters.
   * Total samples per 4-second file: ~256,000 samples.
2. **Mechanical Channels (4,000 Hz)**:
   * `force` (radial load cell), `speed` (measuring shaft TM305), `torque` (torque transducer).
   * Total samples per file: ~16,000 samples.
3. **Thermal Channel (1 Hz)**:
   * `temp_2_bearing_module`: Housing temperature via thermocouple (4–5 samples per file; slow thermal drift).

### Physical Discovery: Time Axis Irregularities (~11% of Files)
* The MAT file time axis $X[1]$ indicates an apparent sampling rate $f_s = (N-1)/(t_{end}-t_{start})$ between 63,999 Hz and 72,962 Hz.
* Empirical spectral analysis of the motor current fundamental electrical supply line ($f_e = \frac{n \cdot p}{120}$) across 24 files at the extremes of the distribution showed:
  * At 900 rpm: exactly **60.00 Hz** (invariant across all files when assuming nominal 64 kHz).
  * At 1500 rpm: exactly **100.00 Hz** (invariant across all files when assuming nominal 64 kHz).
* Using the file's "measured" rate produced non-physical peak jitter (>8.5 Hz).
* **Conclusion**: The hardware ADC sampled at a steady nominal **64,000 Hz**; the MAT file timestamps contain irregular time steps. All preprocessing and feature extraction strictly use nominal 64 kHz.

---

## 4. Preprocessing & Edge Architecture

* **Window Specification**: 0.25 s window (16,000 samples at 64 kHz), non-overlapping hop = 16,000 samples. First 15 windows per file are extracted, yielding **38,385 windows** in `data/processed/windows/windows_v1.npz`.
* **StreamingWindower**: Stateful FIFO stream buffer implemented in pure NumPy that handles arbitrary streaming chunk sizes (1 sample to thousands) and matches offline windowing sample-for-sample.
* **13 Features per High-Rate Channel**:
  * Time-domain: RMS, Peak-to-Peak, Crest Factor, Skewness, Kurtosis.
  * Frequency-domain: 8 log-energy FFT sub-bands from `np.fft.rfft`.
  * Total signal features: 3 channels $\times$ 13 = **39 features**.
  * Mechanical context (mean force, speed, torque) is preserved in a decoupled 3-column array.
* **Edge Execution Benchmark**:
  * Latency: **1.60 ms** per 250 ms window (mean untraced latency on desktop PC).
  * Peak Memory: **438.34 KB** peak allocation via `tracemalloc`.

---

## 5. Leakage-Resistant Data Splitting Protocols

* **Why Random Splitting Fails**: Splitting consecutive windows from the same recording or bearing leaks the machine's individual structural vibration signature into the test set, creating artificially high accuracies (>99%) that fail in real industrial plants.
* **Protocol 1 (P1 - 3-Fold Grouped CV)**: 3 stratified folds where whole bearings are grouped. Each fold's test set contains 2 healthy bearings, 4 artificial damage bearings, and 4–5 real damage bearings. The remaining bearings form training and validation sets.
* **Protocol 2 (P2 - Artificial-to-Real Domain Generalization)**: Tests if models trained on artificial damage can detect real-world fatigue damage. Train = 3 healthy + 10 artificial bearings; Val = 1 healthy + 2 artificial bearings; Test = 2 healthy bearings + ALL 14 real run-to-failure bearings.

---

## 6. Baseline Anomaly Detection Performance

An unsupervised, healthy-only anomaly detection system was benchmarked (`src/training/baseline_anomaly.py`). Scaler and models are fitted strictly on **healthy training windows**. Threshold is set to the **95th percentile of healthy validation scores** (targeting 5% False Alarm Rate):

| Protocol | Sensory Modality | Model | AUROC (All) | AUROC (Real) | Healthy FAR | Real Recall |
|:---|:---|:---|---:|---:|---:|---:|
| **P1** | Vibration-Only | Mahalanobis | **0.855 ± 0.031** | **0.918 ± 0.064** | 0.217 ± 0.292 | 0.781 ± 0.233 |
| **P1** | Vibration-Only | Isolation Forest | 0.671 ± 0.036 | 0.720 ± 0.074 | 0.341 ± 0.409 | 0.529 ± 0.392 |
| **P1** | Current-Only | Mahalanobis | 0.338 ± 0.089 | 0.412 ± 0.093 | 0.393 ± 0.258 | 0.349 ± 0.276 |
| **P1** | Multimodal Fusion | Mahalanobis | 0.732 ± 0.051 | 0.834 ± 0.077 | 0.353 ± 0.303 | 0.713 ± 0.392 |
| **P2** | Vibration-Only | Mahalanobis | **0.891** | **0.891** | 0.000 | 0.488 |
| **P2** | Current-Only | Mahalanobis | 0.303 | 0.303 | 0.007 | 0.002 |

---

## 7. Critical Scientific Findings & Diagnostic Discoveries

1. **Vibration vs Current Diagnostic Capability**:
   * Vibration signals detect localized spalls effectively (AUROC up to 0.918).
   * Motor current signals alone fail on localized raceway pitting (AUROC 0.30–0.41). In induction motors, micro-spalls produce very small air-gap fluctuations that are drowned in line noise under generic FFT sub-band energy.
2. **The Healthy K002 Divergence & Bench Drift**:
   * In P1, healthy bearing K002 was flagged on 100% of windows.
   * Leave-one-healthy-out diagnostic revealed K002 had a median Mahalanobis distance of 7.17 (vs 3.15–4.97 for others) and 16.67 under condition N09.
   * Examining raw German measuring logs showed test bench drift: K002 was tested 6 months earlier (March 25, 2015 by Stefan Brocke with 65 min preheating at 50.5°C), while K001/K003–K006 were tested in Sept–Oct 2015 by Waldemar Dück.
3. **Multi-Component Damage vs Prefix Inaccuracies**:
   * Parsing raw damage documentation (`src/data/extract_damage_info.py`) proved that run-to-failure testing creates multi-component spalls:
   * Bearings `KI04` and `KI14` (named `KI` for inner ring) actually developed damage on **both the Inner Ring and Outer Ring (`IR+OR`)**.

---

## 8. Roadmap & Pending Work to Finish the Project

1. **Phase 1: Supervised Fault Diagnosis & Multi-Class Classification**:
   * Implement `src/training/train_diagnosis.py` and `src/models/fault_diagnosis.py`.
   * Classify fault severity (Extent 1 vs 2 vs 3) and damage mode (artificial vs real fatigue, pitting vs indentation).
2. **Phase 2: Advanced Feature Engineering & Invariant Normalization**:
   * Implement condition-invariant scaling in `src/data/preprocess.py`.
   * Add Motor Current Signature Analysis (MCSA) with slip-dependent sideband tracking and Envelope Demodulation to enhance sensitivity.
3. **Phase 3: Sensor Fusion Optimization**:
   * Implement `src/models/fusion_model.py` with adaptive decision weighting (vibration for local defects, current for operating regime shifts).
4. **Phase 4: Hardware Emulation & Industrial PLC Simulator**:
   * Implement `src/plc/plc_simulator.py` to stream test data over Modbus TCP / OPC-UA and measure real-time latency and memory.
5. **Phase 5: Interactive Web Dashboard & IEEE Manuscript Writing**:
   * Implement `src/dashboard/app.py` (Streamlit/FastAPI real-time dashboard).
   * Complete IEEE paper sections: Introduction, System Architecture, Experimental Results, Diagnostic Discussion, and Edge Feasibility.
