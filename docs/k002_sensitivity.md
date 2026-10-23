# Sensitivity Analysis: Training Bearings (K001–K003) & Test K002

> [!NOTE]
> **Methodology:** Vibration-only Mahalanobis detector (13 features, log10 on band energy),
> StandardScaler fit on healthy training windows, Ledoit-Wolf covariance shrinkage,
> threshold = 95th percentile of healthy validation scores.
> Exploratory evaluation only; no changes to the baseline split or threshold rules.

---

## 1. Protocol 2 (P2): Leave-One-Out Training Bearing Analysis

In P2, healthy bearings K001, K002, and K003 form the healthy training set, K004 is validation, and K005, K006 are test healthy bearings alongside 14 real-damage bearings.
To test whether the previously reported drop in P2 performance when removing K002 was specific to K002 or driven by training set size and composition, we evaluate leave-one-out variants dropping K001, K002, and K003 individually (validation and test sets unchanged):

| Variant | $N_{\text{train}}$ (healthy) | Threshold | AUROC (Real) | FAR (K005/K006) | FAR (K005) | FAR (K006) | Real Detected ($\ge 50\%$) |
|---|---|---|---|---|---|---|---|
| **Baseline (K001, K002, K003)** | 3600 | 18.9500 | 0.8912 | 0.0004 | 0.0008 | 0.0000 | 7/14 |
| **Without K001** | 2400 | 22.3954 | 0.9123 | 0.0000 | 0.0000 | 0.0000 | 9/14 |
| **Without K002** | 2400 | 82.9638 | 0.6700 | 0.0000 | 0.0000 | 0.0000 | 1/14 |
| **Without K003** | 2400 | 19.2539 | 0.8951 | 0.0008 | 0.0017 | 0.0000 | 7/14 |

### Per-Bearing Flagged Fractions (14 Real-Damage Bearings in P2)

| Bearing | Baseline | Without K001 | Without K002 | Without K003 |
|---|---|---|---|---|
| `KA04` | 1.0000 | 0.9792 | 0.0492 | 1.0000 |
| `KA15` | 0.1550 | 0.1467 | 0.1117 | 0.2233 |
| `KA16` | 0.9992 | 0.9700 | 0.1633 | 1.0000 |
| `KA22` | 0.2500 | 0.2467 | 0.2575 | 0.2500 |
| `KA30` | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| `KB23` | 1.0000 | 0.7733 | 0.0000 | 1.0000 |
| `KB24` | 1.0000 | 0.9183 | 0.7083 | 1.0000 |
| `KB27` | 0.0108 | 0.4725 | 0.0608 | 0.1450 |
| `KI04` | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| `KI14` | 0.2508 | 0.7192 | 0.1358 | 0.3625 |
| `KI16` | 0.6825 | 0.6133 | 0.0000 | 0.7467 |
| `KI17` | 0.8083 | 0.8592 | 0.2475 | 0.8850 |
| `KI18` | 0.6733 | 0.5933 | 0.0000 | 0.7100 |
| `KI21` | 0.0000 | 0.5200 | 0.0000 | 0.0467 |

### Observations from P2 Numbers

- **Baseline (all 3 bearings, 3,600 windows):** AUROC = 0.8912, Threshold = 18.9500, Real detected = 7/14.
- **Without K001 (2,400 windows):** AUROC = 0.9123, Threshold = 22.3954, Real detected = 9/14.
- **Without K002 (2,400 windows):** AUROC = 0.6700, Threshold = 82.9638, Real detected = 1/14.
- **Without K003 (2,400 windows):** AUROC = 0.8951, Threshold = 19.2539, Real detected = 7/14.

The numbers show:
- Dropping K001: AUROC is 0.9123 (real detected: 9/14, threshold: 22.3954), comparable to baseline (0.8912, 7/14).
- Dropping K003: AUROC is 0.8951 (real detected: 7/14, threshold: 19.2539), comparable to baseline (0.8912, 7/14).
- Dropping K002: AUROC drops to 0.6700 (real detected: 1/14) and threshold jumps to 82.9638.

Dropping K001 or K003 does not hurt performance as dropping K002 does. The large shift in validation threshold and drop in real-damage recall is specific to the removal of K002 from the healthy training set.

---

## 2. Protocol 1 (P1): K002 Excluded from Test Set

In P1, K002 is assigned to the test set of fold 0 (with K004) and to the training set of folds 1 and 2.
Excluding K002 from the test evaluation only modifies fold 0 (where test healthy becomes K004 only; folds 1 and 2 test sets do not contain K002):

| Metric | Baseline Fold 0 | Excl K002 Fold 0 | Baseline Mean $\pm$ Sample Std | Excl K002 Mean $\pm$ Sample Std |
|---|---|---|---|---|
| **AUROC All** | 0.8311 | 0.9777 | 0.8550 $\pm$ 0.0379 | 0.9039 $\pm$ 0.0714 |
| **AUROC Artificial** | 0.8271 | 0.9790 | 0.7837 $\pm$ 0.0580 | 0.8344 $\pm$ 0.1328 |
| **AUROC Real** | 0.8343 | 0.9767 | 0.9181 $\pm$ 0.0790 | 0.9656 $\pm$ 0.0325 |
| **FAR Test Healthy** | 0.6300 | 0.2600 | 0.2169 $\pm$ 0.3578 | 0.0936 $\pm$ 0.1444 |
| **Threshold** | 4.9320 | 4.9320 | 10.7969 $\pm$ 9.2251 | 10.7969 $\pm$ 9.2251 |
| **Recall Artificial** | 0.9726 | 0.9726 | 0.5623 $\pm$ 0.3717 | 0.5623 $\pm$ 0.3717 |
| **Recall Real** | 0.9800 | 0.9800 | 0.7811 $\pm$ 0.2848 | 0.7811 $\pm$ 0.2848 |

> [!WARNING]
> **Small sample note:** $n = 3$ folds is tiny. Sample standard deviations with $ddof = 1$ are reported to reflect small-sample dispersion honestly.

