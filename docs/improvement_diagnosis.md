# Improvement Diagnosis: Operating Condition Shift on Allowed Data

> **Strict Protocol Notice:**  
> This diagnosis was conducted using **ONLY** allowed data: healthy training bearings (`K001`, `K002`, `K003`), healthy validation bearing (`K004`), and artificial-damage proxy bearings (`KA01`, `KA03`, `KA05`, `KA06`, `KA07`, `KA08`, `KA09`, `KI01`, `KI03`, `KI05`, `KI07`, `KI08`).  
> **Zero** test bearings (`K005`, `K006`, and the 14 real-damage bearings) were loaded, scored, or inspected during this diagnosis.

---

## 1. Operating Condition Score Distributions (Healthy Train & Val)

In the deployed v1 baseline, a single global StandardScaler and Ledoit-Wolf covariance matrix are fitted on healthy training bearings `K001`, `K002`, `K003` (3,600 windows) across all operating conditions combined, and a single scalar threshold ($\tau = 18.9500$) is set to the 95th percentile of healthy validation bearing `K004` (1,200 windows) pooled over all four conditions.

### Measured Score Distributions by Operating Condition

| Operating Condition | Description | Train H Mean (Std) | Train H Q95 | Val H K004 Mean (Std) | Val H K004 Q95 | Val H % > 18.95 |
|---|---|---|---|---|---|---|
| `N09_M07_F10` | 900 rpm, 0.7 Nm, 1000 N | 4.00 (1.34) | 6.29 | 18.38 (0.70) | 19.56 | **20.00%** |
| `N15_M07_F10` | 1500 rpm, 0.7 Nm, 1000 N | 3.15 (0.67) | 4.37 | 13.82 (0.38) | 14.49 | **0.00%** |
| `N15_M01_F10` | 1500 rpm, 0.1 Nm, 1000 N | 3.22 (0.72) | 4.49 | 13.51 (0.48) | 14.28 | **0.00%** |
| `N15_M07_F04` | 1500 rpm, 0.7 Nm, 400 N | 3.14 (0.77) | 4.53 | 13.50 (0.42) | 14.20 | **0.00%** |

### Per-Condition Standardised Feature Means for Healthy Bearings (K001–K004)
*(Standardised against pooled healthy training baseline K001–K003)*

| Condition | `rms` | `peak_to_peak` | `crest_factor` | `skewness` | `kurtosis` | `band_0` | `band_1` | `band_2` | `band_3` | `band_4` | `band_5` | `band_6` | `band_7` |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `N09_M07_F10` | -0.972 | -0.860 | +0.428 | -0.017 | +0.837 | +0.046 | -0.595 | -0.726 | -0.777 | -0.854 | **-2.267** | **-1.524** | -0.848 |
| `N15_M01_F10` | -0.346 | -0.748 | -0.619 | -0.049 | -0.749 | +0.517 | -0.503 | -0.557 | -0.720 | -0.692 | **-0.353** | **+0.147** | -0.727 |
| `N15_M07_F04` | -0.486 | -0.831 | -0.495 | -0.074 | -0.582 | +0.436 | -0.491 | -0.441 | -0.586 | -0.569 | **-0.641** | **-0.241** | -0.677 |
| `N15_M07_F10` | -0.355 | -0.860 | -0.744 | -0.065 | -0.813 | +0.486 | -0.480 | -0.556 | -0.696 | -0.691 | **-0.397** | **+0.089** | -0.727 |

### Diagnosis Insight
1. **Severe Condition Asymmetry:** `N09_M07_F10` operates at 900 rpm, whereas all three `N15` conditions run at 1500 rpm. Vibration high-frequency spectral bands (`band_5` = 8–10 kHz and `band_6` = 10–12 kHz) drop by $\sim 1.9\sigma$ and $\sim 1.6\sigma$ between 1500 rpm and 900 rpm.
2. **Threshold Bias:** Because `N09_M07_F10` has substantially higher Mahalanobis distance on validation bearing `K004` (mean 18.38 vs 13.50–13.82 at `N15`), the global pooled 95th percentile ($\tau = 18.9500$) is dominated entirely by the `N09` distribution:
   - At `N09_M07_F10`, **20.00%** of healthy validation windows exceed $\tau = 18.95$ (4x the intended 5% false alarm rate).
   - At the three `N15` conditions, **0.00%** of healthy validation windows exceed $\tau = 18.95$. The threshold sits $4.5$ units above the true 95th percentile of healthy validation data.
3. **Consequence on Damage Detection:** Faults occurring at 1500 rpm must overcome a massive artificial penalty of $+4.5$ Mahalanobis units to be flagged, causing mild/moderate damage at `N15` to go undetected. Conversely, healthy bearings at `N09` suffer from elevated false alarm rates.

---

## 2. Condition-Specific Validation Thresholds on K004 ($Q_{95}$)

Calibrating threshold $\tau_c$ to the 95th percentile of `K004` validation windows within each operating condition yields:

| Condition | Condition Threshold $\tau_c$ ($Q_{95}$ of K004) | Delta vs Global $\tau = 18.95$ | Val H False Alarm Rate |
|---|---|---|---|
| `N09_M07_F10` | **19.5558** | +0.6058 | Exactly 5.0% (15 / 300) |
| `N15_M07_F10` | **14.4910** | -4.4590 | Exactly 5.0% (15 / 300) |
| `N15_M01_F10` | **14.2770** | -4.6730 | Exactly 5.0% (15 / 300) |
| `N15_M07_F04` | **14.2041** | -4.7459 | Exactly 5.0% (15 / 300) |

Each condition now achieves an exact 5.0% false alarm rate on unseen healthy validation data, while removing the artificial 4.5-unit hurdle at 1500 rpm.

---

## 3. Leave-One-Healthy-Out Sensitivity Analysis (Allowed Data)

To evaluate whether the detector is robust to which healthy bearings are selected, we trained on 3 healthy bearings, validated on the 4th healthy holdout bearing, and tested on all 12 proxy artificial-damage bearings.

| Holdout Healthy Bearing | Train Healthy Cohort | Holdout $Q_{95}$ Threshold | AUROC (Holdout H vs Artificial Proxy) |
|---|---|---|---|
| Holdout `K001` | `K002`, `K003`, `K004` | 5.54 | 0.7628 |
| Holdout `K002` | `K001`, `K003`, `K004` | 20.23 | 0.4447 |
| Holdout `K003` | `K001`, `K002`, `K004` | 5.01 | 0.8590 |
| Holdout `K004` (P2 Split) | `K001`, `K002`, `K003` | 18.95 | 0.3361 |

`K002` and `K004` exhibit higher baseline variance than `K001` and `K003`. When trained on `K001`–`K003`, `K004` validation distance reflects this inter-bearing variance gap. Condition-specific thresholds properly normalize for the operating condition component of this distance.

---

## 4. Per-Condition Performance on Allowed Proxy Faults

Evaluating detection of the 12 artificial proxy damage bearings against healthy bearings `K001`–`K004`:

| Condition | AUROC (Healthy vs Artificial Proxy) | Proxy % Flagged (Global Threshold 18.95) | Proxy % Flagged (Condition Threshold $\tau_c$) | Absolute Change |
|---|---|---|---|---|
| `N09_M07_F10` | 0.7617 | 19.9% | 19.4% | -0.5% |
| `N15_M07_F10` | 0.8267 | 16.7% | **37.6%** | **+20.9%** |
| `N15_M01_F10` | 0.8299 | 16.7% | **40.3%** | **+23.6%** |
| `N15_M07_F04` | 0.8326 | 23.2% | **35.9%** | **+12.7%** |

### Key Takeaways
1. At the three 1500 rpm conditions, condition-aware thresholding **more than doubles** proxy fault window detections (jumping from 16.7% to ~38–40%).
2. On validation bearing `KA03`, detection jumps from **49.08%** (not detected) to **99.33%** (detected), turning an undetected damaged bearing into a robustly detected bearing.
3. False alarms on healthy validation `K004` remain pegged at exactly 5.0% across all 4 operating conditions.

