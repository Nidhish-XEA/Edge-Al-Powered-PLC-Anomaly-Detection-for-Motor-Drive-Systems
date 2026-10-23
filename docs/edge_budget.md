# Edge AI Bearing Anomaly Detection – Edge Memory and Computational Budget

> [!IMPORTANT]
> **Operational Boundary Notice:**
> - **Environment:** Windows desktop emulation; **not** physical edge hardware.
> - **Methodology:** All resource, memory, and operational values are computed directly from codebase implementations and Python `tracemalloc` measurements.

---

## 1. Executive Summary: Edge Resource Budget

| Metric | Measured / Computed Value | Notes / Source |
|---|---|---|
| **Model Disk Size (.npz)** | **3,406 bytes (3.33 KB)** | `results/models/anomaly_vib_v1.npz` |
| **Model Metadata (.json)** | **1,012 bytes (0.99 KB)** | `results/models/anomaly_vib_v1.json` |
| **Total Artifact on Disk** | **4,418 bytes (4.31 KB)** | Combined `.npz` + `.json` |
| **In-Memory Math Parameters** | **1,685 bytes (~1.65 KB)** | Raw uncompressed parameter arrays |
| **Window Buffer (float32)** | **64,000 bytes (62.50 KB)** | 16,000 samples $\times$ 4 bytes |
| **Window Buffer (int16)** | **32,000 bytes (31.25 KB)** | 16,000 ADC samples $\times$ 2 bytes |
| **FFT Scratch (complex64)** | **64,008 bytes (62.51 KB)** | 8,001 frequency bins $\times$ 8 bytes |
| **FFT Scratch (complex128)** | **128,016 bytes (125.02 KB)** | 8,001 frequency bins $\times$ 16 bytes |
| **Peak Window Working Memory** | **449,260 bytes (438.73 KB)** | Measured via `tracemalloc` during `_score_raw_window` |
| **Residual Window Memory** | **928 bytes (< 1 KB)** | Allocation retained after window scoring |
| **Computational Complexity** | **~464,368 FLOPs / window** | 13 features (time/spectral) + Mahalanobis distance |
| **Sustained Computational Rate**| **~1.86 MFLOPs / second** | 4 windows per second (0.25 s hop) |
| **Raw Stream Rate (float32)** | **250.0 KB / s (2.048 Mbps)** | 64,000 Hz $\times$ 4 bytes |
| **Raw Stream Rate (int16)** | **125.0 KB / s (1.024 Mbps)** | 64,000 Hz $\times$ 2 bytes |

---

## 2. In-Memory Numerical Weights Breakdown

The pure-NumPy [`EdgeEngine`](file:///D:/New%20folder/NEW%20PRJ_109/Motor-Anomaly-Detection/src/inference/edge_engine.py) requires only the raw mathematical parameters exported from the training split:

| Parameter Array | Dimensions | Data Type | Memory Footprint |
|---|---|---|---|
| **Center Vector ($\mu$)** | $13 \times 1$ | `float64` | 104 bytes |
| **Precision Matrix ($P = \Sigma^{-1}$)** | $13 \times 13$ | `float64` | 1,352 bytes |
| **Feature Scale ($\sigma$)** | $13 \times 1$ | `float64` | 104 bytes |
| **Feature Mean ($\bar{x}$)** | $13 \times 1$ | `float64` | 104 bytes |
| **Sub-band Log10 Mask** | $13 \times 1$ | `bool` | 13 bytes |
| **Decision Threshold (Q95)** | $1$ scalar | `float64` | 8 bytes |
| **Total Raw Weights** | — | — | **1,685 bytes (~1.65 KB)** |

Because the precision matrix $P$ is precomputed and exported offline, the edge engine requires **zero matrix inversion** during inference, evaluating Mahalanobis distance strictly via vector-matrix-vector multiplication.

---

## 3. Streaming Window Buffers & Sensor Stream Bandwidth

- **Window Size ($N$):** 16,000 samples ($0.25\text{ s}$ at nominal $64,000\text{ Hz}$).
- **Sensor Stream Ingestion:**
  - Standard floating-point ingestion (`float32`): $64,000 \times 4\text{ B/s} = 256,000\text{ B/s} = 250.0\text{ KB/s}$ ($2.048\text{ Mbps}$).
  - Integer ADC ingestion (`int16`): $64,000 \times 2\text{ B/s} = 128,000\text{ B/s} = 125.0\text{ KB/s}$ ($1.024\text{ Mbps}$).
- **Circular Buffer Memory:**
  - `float32`: 64,000 bytes.
  - `int16`: 32,000 bytes.

---

## 4. Peak Dynamic Memory Analysis (`tracemalloc`)

Peak dynamic RAM utilization was measured in Python 3.13 during a full raw window inference step (`_score_raw_window`), with memory tracing turned off during timing benchmarks to eliminate profiling overhead:

1. **Baseline Inactive Allocation:** $\approx 928\text{ bytes}$ (engine instance state).
2. **Peak Scratch Allocation:** **$449,260\text{ bytes}$ ($438.73\text{ KB}$)**.
   - Primary contributors:
     - Real FFT intermediate buffers (`np.fft.rfft(win)`): 128.0 KB (complex128 array of 8,001 bins).
     - Power spectral density array (`np.abs(...)**2`): 64.0 KB.
     - Moment calculation temporary buffers (mean subtraction, squared differences, cubic/quartic powers).
     - Standardized feature vector and matrix product scratchpad: $< 2\text{ KB}$.

---

## 5. Operations per Window (Computational Complexity)

The feature extraction and scoring pipeline executes the following operations per 16,000-sample window:

1. **Time-Domain Statistics (5 features):**
   - **RMS:** 16,000 multiplications, 15,999 additions, 1 division, 1 square root $\approx 32,001\text{ FLOPs}$.
   - **Peak-to-Peak:** 15,999 minimum comparisons, 15,999 maximum comparisons, 1 subtraction $\approx 32,000\text{ operations}$.
   - **Crest Factor:** 1 division $\approx 1\text{ FLOP}$.
   - **Skewness & Kurtosis:** Mean subtraction (16,000), sample variance (32,000), 3rd central moment (32,000), 4th central moment (32,000), normalization (4) $\approx 112,004\text{ FLOPs}$.
2. **Frequency-Domain Statistics (8 sub-band energy features):**
   - **Real FFT ($N=16,000$):** $O(N \log_2 N) \approx 16,000 \times \log_2(16,000) \approx 224,000\text{ FLOPs}$.
   - **Band Energy Summation:** 8,001 magnitude squares + 8,000 additions across 8 uniform frequency bands ($0 \dots 32,000\text{ Hz}$) $\approx 16,000\text{ FLOPs}$.
3. **Mahalanobis Distance Scoring:**
   - Log10 transform on 8 band features: 8 transcendental operations.
   - Standardization: 13 subtractions, 13 divisions = 26 operations.
   - Quadratic form $(z - \mu)^T P (z - \mu)$: $13 \times 13 = 169$ multiplications, 156 additions, 1 square root $\approx 326\text{ FLOPs}$.

- **Total Complexity per Window:** $\approx 464,368\text{ FLOPs}$.
- **Sustained Workload:** At 4 windows per second, the pipeline requires **$\approx 1.86\text{ MFLOPs/second}$**, well within the computational capacity of standard embedded digital signal processors.

---

## 6. Microcontroller (MCU) Feasibility & Architectural Constraints

1. **RAM Headroom:**
   - Typical industrial Cortex-M4 / Cortex-M7 microcontrollers (e.g., STM32F4 / STM32F7 / STM32H7 series) provide internal SRAM ranging from $256\text{ KB}$ to $1\text{ MB}$.
   - While the pure mathematical weights ($1.65\text{ KB}$) and raw window buffer ($32\text{ KB}$ in `int16` or $64\text{ KB}$ in `float32`) fit comfortably in embedded SRAM, Python's dynamic scratchpad allocation ($438.7\text{ KB}$) exceeds typical lower-tier MCU internal memories. In an embedded C/C++ deployment, in-place FFT operations and fused single-pass statistics reduce dynamic scratch space to $< 96\text{ KB}$.
   - **Disclaimer:** Typical MCU RAM figures are approximate and must be verified against manufacturer datasheets for specific target part numbers.
2. **Power-of-Two FFT Constraint (CMSIS-DSP):**
   - Standard embedded DSP libraries (such as ARM CMSIS-DSP `arm_rfft_fast_f32`) strictly require power-of-two window lengths ($N = 2^k$, e.g., $8,192$ or $16,384$ samples).
   - The current research pipeline utilizes a fixed $16,000$-sample window ($0.25\text{ s}$ at $64\text{ kHz}$).
   - **Important Architectural Note:** Migrating this pipeline to an MCU with CMSIS-DSP would require either adjusting the sampling window length to $16,384$ samples ($0.256\text{ s}$) or $8,192$ samples ($0.128\text{ s}$), or implementing fractional resampling. This represents a model design change that has **not** been performed in this repository.
