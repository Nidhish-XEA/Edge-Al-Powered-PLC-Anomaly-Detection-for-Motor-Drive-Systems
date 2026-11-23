# Pre-Registration: Model v3 Speed-Only Regime Variant

> **Strict Protocol Notice:**  
> Written after per-condition test results of v1 and C4 were seen; exploratory.  
> This pre-registration document records the candidate specification, mathematical formulation, and calibrated thresholds for a simplified two-regime speed-only variant.  
> All thresholds were derived using **ONLY** healthy validation data (`K004`).  
> **No test bearings were evaluated in this task.**


---

## 1. Motivation for Speed-Only Regimes

The Paderborn dataset features four operating conditions spanning two distinct motor shaft speeds:
1. **Low Speed (900 rpm):** `N09_M07_F10` (900 rpm, 0.7 Nm torque, 1000 N radial load)
2. **Nominal Speed (1500 rpm):**
   - `N15_M07_F10` (1500 rpm, 0.7 Nm torque, 1000 N radial load)
   - `N15_M01_F10` (1500 rpm, 0.1 Nm torque, 1000 N radial load)
   - `N15_M07_F04` (1500 rpm, 0.7 Nm torque, 400 N radial load)

As demonstrated in `docs/improvement_diagnosis.md`, feature distributions and Mahalanobis distances among the three 1500 rpm conditions are virtually indistinguishable:
- K004 validation score mean at `N15`: $13.50 \dots 13.82$ (vs $18.38$ at `N09`).
- K004 condition $Q_{95}$ thresholds across the three `N15` conditions are tightly clustered ($14.20 \dots 14.49$, spread $< 0.3$).

Consequently, conditioning thresholds on fine-grained load torque ($0.1$ vs $0.7$ Nm) or radial force ($400$ vs $1000$ N) adds configuration complexity with negligible separation benefit. A two-regime speed-only architecture simplifies deployment: the variable-frequency drive (VFD) only needs to broadcast whether it is operating in the sub-synchronous low-speed regime ($\le 1200$ rpm) or nominal speed regime ($> 1200$ rpm).

---

## 2. Speed Regime Thresholds Calibrated on K004 Validation Data

Using **only** the 1,200 healthy validation windows of bearing `K004`:

### A. Variant v3-A: Speed-Aware Thresholds with Baseline Features (C1 Architecture)
- Feature set: 13 baseline vibration features, standard log-transform, pooled healthy train StandardScaler and Ledoit-Wolf covariance.
- Calibrated 95th percentile thresholds:
  - **900 rpm Regime** (`N09_M07_F10`, $N = 300$ windows):
    $$\tau_{900} = 19.5558$$
  - **1500 rpm Regime** (Pooled across `N15_M07_F10`, `N15_M01_F10`, `N15_M07_F04`, $N = 900$ windows):
    $$\tau_{1500} = 14.3408$$

### B. Variant v3-B: Speed-Stratified Centering + Speed-Aware Thresholds (C4 Architecture)
- Feature set: 13 baseline vibration features, speed-stratified centering offsets ($\mu_{900}$ vs $\mu_{1500}$) computed on healthy training bearings `K001`–`K003`, followed by global Ledoit-Wolf covariance.
- Calibrated 95th percentile thresholds:
  - **900 rpm Regime** (`N09_M07_F10`, $N = 300$ windows):
    $$\tau_{900} = 20.9034$$
  - **1500 rpm Regime** (Pooled across `N15`, $N = 900$ windows):
    $$\tau_{1500} = 14.5390$$

---

## 3. Pre-Registered Selection & Verification Protocol
- Model v3 evaluation on test bearings is deferred until formally registered and scheduled.
- Any future evaluation of v3 will preserve the primary full-length definition ($\ge 50\%$ of windows over all 80 recordings flagged) and must satisfy the healthy test false-alarm constraint ($\text{FAR}_{\text{K005}} \le 0.0016$, $\text{FAR}_{\text{K006}} \le 0.0050$).
