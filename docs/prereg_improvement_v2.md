# Pre-Registration: Edge Anomaly Detection Model v2 Candidates and Selection Rule

> **Formal Pre-Registration Notice:**  
> This pre-registration document commits all model candidates, allowed-data selection rules, and test-set success criteria **BEFORE** any candidate model is evaluated on the 16 P2 test bearings.  
> Following the strict protocol, this file is committed to git prior to executing Step 3 and Step 4.

---

## 1. Candidate List (Maximum 4 Candidates)

### Candidate C1: Condition-Aware Thresholds
- **Architecture:** Identical to v1 baseline: 13 vibration features (`rms`, `peak_to_peak`, `crest_factor`, `skewness`, `kurtosis`, $\log_{10}(\text{band\_0} \dots \text{band\_7}) + 10^{-12}$), global StandardScaler, and global Ledoit-Wolf covariance fitted on healthy training bearings `K001`–`K003`.
- **Condition Adaptation:** Replaces the single global threshold ($\tau = 18.9500$) with four operating-condition-specific thresholds $\tau_c$:
  $$\tau_c = \text{Quantile}_{0.95}(\{ \text{Score}(w) \mid w \in \text{K004}, \text{Condition}(w) = c \})$$
  Measured values on `K004` validation windows:
  - `N09_M07_F10`: $\tau = 19.5558$
  - `N15_M07_F10`: $\tau = 14.4910$
  - `N15_M01_F10`: $\tau = 14.2770$
  - `N15_M07_F04`: $\tau = 14.2041$
- **Drive Context Delivery:** In production industrial variable-frequency drives (VFDs), the drive controller inherently knows its target speed (rpm) and load torque. The edge engine receives the condition code via Modbus register or configuration parameter. In offline and streaming emulation, the condition is read from the stream manifest or file metadata.

### Candidate C2: Condition-Aware Normalisation and Mahalanobis
- **Architecture:** For each operating condition $c$, separate StandardScaler and Ledoit-Wolf covariance matrices are fitted on healthy training bearings `K001`–`K003` restricted to condition $c$.
- **Condition Adaptation:** Scoring uses the condition's specific covariance and mean, with threshold $\tau_c$ set to the 95th percentile of `K004` under condition $c$.

### Candidate C3: Added Fault-Frequency Envelope Features
- **Architecture:** In addition to the 13 baseline vibration features, compute envelope-spectrum energy ratios near the characteristic fault frequencies of the 6203 deep-groove ball bearing ($n=8$, $d=6.75$ mm, $D=29.05$ mm, $\phi = 0^\circ$):
  $$\text{BPFO} = \frac{n}{2} f_r \left(1 - \frac{d}{D} \cos \phi\right) \approx 3.07057 \times f_r$$
  $$\text{BPFI} = \frac{n}{2} f_r \left(1 + \frac{d}{D} \cos \phi\right) \approx 4.92943 \times f_r$$
  where $f_r$ is the rotational frequency ($15.0$ Hz at 900 rpm; $25.0$ Hz at 1500 rpm).
- Energy is calculated in $\pm 2$ Hz bands around BPFO, BPFI, and their $2\times$ harmonics from the Hilbert envelope spectrum of bandpass-filtered vibration (2–10 kHz), normalized by total envelope spectral energy.
- Global StandardScaler, Ledoit-Wolf Mahalanobis on 15 features, with single global threshold from `K004`.

#### C3 status
C3 was NOT implemented or evaluated.


### Candidate C4: Condition-Aware Thresholds with Speed-Stratified Scaling
- **Architecture:** Combination of C1 condition-aware thresholding with speed-stratified centering: because the primary distribution shift is between 900 rpm (`N09`) and 1500 rpm (`N15`), features are centered using speed-specific healthy means ($N09$ vs $N15$) prior to global Ledoit-Wolf Mahalanobis scoring, paired with condition-specific thresholds $\tau_c$.

---

## 2. Allowed-Data Selection Rule (Validation & Leave-One-Out Only)

The primary candidate for test evaluation will be selected using **ONLY** allowed data:
- Healthy validation bearing `K004`.
- Artificial proxy validation bearings `KA03` and `KI08`.
- Cross-validation / leave-one-out among allowed bearings `K001`–`K004` and the 12 artificial proxy bearings.

### Decision Metric & Ranking Rule
1. **Constraint:** The model must maintain a false-alarm rate on healthy validation bearing `K004` of $\le 5.0\%$ overall and $\le 6.0\%$ in any individual condition.
2. **Primary Metric:** Number of validation artificial damage bearings detected ($\ge 50\%$ flagged windows) out of the 2 validation bearings (`KA03`, `KI08`).
3. **Tie-Breaker:** Higher mean flagged window fraction across `KA03` and `KI08`, followed by higher AUROC against healthy holdout data.

---

## 3. Success Criterion on the Test Set (Fixed Before Evaluation)

The selected primary candidate will be evaluated on the 16 untouched P2 test bearings (`K005`, `K006`, and 14 real-damage bearings).

**Criterion for Declaring Genuine Improvement:**
1. **Healthy False-Alarm Constraint:** Must not exceed $2\times$ the baseline false-alarm fraction on healthy test bearings:
   - `K005`: Baseline = $0.0008$ ($0.08\%$) $\to$ Maximum allowed = $0.0016$ ($0.16\%$)
   - `K006`: Baseline = $0.0000$ ($0.00\%$) $\to$ Maximum allowed = $0.0050$ ($0.50\%$)
2. **Real-Damage Detection Rate:** Must detect **strictly more than 7 out of 14** real-damage test bearings ($\ge 8$ / 14) under the primary definition ($\ge 50\%$ of full-length windows over all 80 recordings flagged).

> **Stopping Rule:** If the primary candidate fails either condition, we will plainly report **"No improvement over baseline v1"** without further post-hoc tuning or parameter search.

---

## 4. Edge Constraints
- **Inference Runtime:** Pure Python standard library and NumPy only (`numpy`, `json`, `math`). Zero dependencies on `scipy`, `sklearn`, or native C extensions.
- **Model Artifact Size:** Total artifact size (`.npz` + `.json`) must remain $< 100\text{ KB}$ (baseline v1 is $4.31\text{ KB}$).
- **Latency Reporting:** Reported strictly as *"Windows desktop emulation"*, not physical edge validation.

